"""Install hash-pinned dependencies into a new private runtime. No system pip or driver changes."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "sources.json").read_bytes())
TOOLS = {"onnx", "tflite", "ml-dtypes", "typing-extensions"}
UV_URL = "https://github.com/astral-sh/uv/releases/download/0.13.13/uv-x86_64-pc-windows-msvc.zip"
UV_ZIP = "b656d0fee47bfac6d2656743c74131b248aaadcfa7359fa0b0c05b07d8ed576a"
UV_EXE = "4a12fcdd93f9502ee58f5919c4492c70ceeff9380990f5a8eb296837afa2defd"
HOSTS = {
    "github.com",
    "release-assets.githubusercontent.com",
    "media.githubusercontent.com",
    "objects.githubusercontent.com",
    "storage.googleapis.com",
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "cas-bridge.xethub.hf.co",
    "us.aws.cdn.hf.co",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_url(url):
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" or u.hostname not in HOSTS or u.username or u.port not in (None, 443):
        raise ValueError("Unexpected download origin. No file installed.")


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, sha, target, size, cached=None):
    validate_url(url)
    if cached and cached.is_file():
        if digest(cached) != sha:
            raise ValueError("Cached file failed verification: " + target.name)
        shutil.copyfile(cached, target)
    else:
        if os.environ.get("DSP_SETUP_OFFLINE") == "1":
            raise OSError("Missing verified offline file: " + target.name)
        with urllib.request.build_opener(Redirect()).open(url, timeout=60) as response:
            with target.open("xb") as output:
                while block := response.read(1024**2):
                    if output.tell() + len(block) > size:
                        raise ValueError("Unexpected size for " + target.name)
                    output.write(block)
    if target.stat().st_size != size or digest(target) != sha:
        raise ValueError("SHA-256 verification failed for " + target.name)


def installer(tmp):
    existing = shutil.which("uv.exe")
    if existing and digest(Path(existing)) == UV_EXE:
        return existing
    print("Downloading verified uv 0.13.13 from Astral", flush=True)
    bundle = tmp / "uv.zip"
    fetch(UV_URL, UV_ZIP, bundle, 15732878)
    path = tmp / "uv.exe"
    with zipfile.ZipFile(bundle) as z:
        (name,) = [n for n in z.namelist() if Path(n).name == "uv.exe"]
        path.write_bytes(z.read(name))
    if digest(path) != UV_EXE:
        raise ValueError("Unexpected uv executable")
    return str(path)


def wheels(uv, tmp, folder, packages):
    req = tmp / "requirements.txt"
    offline = os.environ.get("DSP_SETUP_OFFLINE") == "1"
    # Development caches are indexed by version. Online installs use the exact pinned wheel URL.
    rows = []
    for name, item in packages.items():
        spec = f"{name}=={item['version']}" if offline else f"{name} @ {item['url']}"
        rows.append(f"{spec} --hash=sha256:{item['sha256']}\n")
    req.write_text(
        "".join(rows),
        encoding="ascii",
    )
    cache = Path(os.environ["DSP_SETUP_UV_CACHE"]) if offline else tmp / "wheel-cache"
    env = {
        k: v for k, v in os.environ.items() if not k.upper().startswith(("UV_", "PIP_", "PYTHON"))
    }
    env.update(TEMP=str(tmp), TMP=str(tmp), UV_PYTHON_DOWNLOADS="never")
    cmd = [uv, "--no-config", "--cache-dir", str(cache)]
    if offline:
        cmd += ["--offline"]
    cmd += [
        "pip",
        "install",
        "--python",
        sys.executable,
        "--target",
        str(folder),
        "--no-deps",
        "--require-hashes",
        "--only-binary",
        ":all:",
        "--link-mode",
        "hardlink",
        "--default-index",
        "https://pypi.org/simple",
        "-r",
        str(req),
    ]
    if not offline:
        cmd.append("--no-index")
    if subprocess.run(cmd, cwd=tmp, env=env, timeout=3600).returncode:
        raise RuntimeError(
            "Dependency installation failed. Check the connection and disk space, then retry."
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    if sys.version_info[:3] != (3, 11, 9) or Path(sys.executable).parent != ROOT / "runtime":
        raise RuntimeError("Setup requires its isolated Python runtime.")
    selected = {
        k: v
        for k, v in LOCK["wheels"].items()
        if k not in TOOLS
        and (
            k != "onnxruntime"
            if args.gpu
            else k != "onnxruntime-gpu" and not k.startswith("nvidia-")
        )
    }
    site = ROOT / "runtime/Lib/site-packages"
    models = ROOT / "models"
    models.mkdir()
    with tempfile.TemporaryDirectory(dir=ROOT, prefix="work-") as folder:
        tmp = Path(folder)
        uv = installer(tmp)
        print(
            "Installing verified " + ("CUDA" if args.gpu else "CPU") + " wheels from PyPI",
            flush=True,
        )
        wheels(uv, tmp, site, selected)
        print("Preparing temporary model conversion tools", flush=True)
        tools = tmp / "convert"
        wheels(uv, tmp, tools, {k: LOCK["wheels"][k] for k in TOOLS})
        sys.path.extend([str(site), str(tools), str(ROOT / "src"), str(ROOT)])
        for name, item in LOCK["models"].items():
            print("Verifying model: " + name, flush=True)
            local = os.environ.get("DSP_SETUP_MODEL_CACHE")
            target = (tmp if name.endswith(".tflite") else models) / name
            fetch(
                item["url"],
                item["sha256"],
                target,
                item["size"],
                Path(local) / name if local else None,
            )
        print("Converting Google HairSegmenter and checking the final graph", flush=True)
        # Run in a child so Windows releases the temporary extension DLLs before cleanup.
        code = (
            "import sys;sys.path.extend(sys.argv[1:3]);"
            "from convert_hair_segmenter import convert;from pathlib import Path;"
            "convert(Path(sys.argv[3]),Path(sys.argv[4]))"
        )
        hair = models / LOCK["hair"]["filename"]
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                code,
                str(tools),
                str(ROOT),
                str(tmp / "hair_segmenter_512.tflite"),
                str(hair),
            ],
            check=True,
            timeout=140,
        )
        if digest(hair) != LOCK["hair"]["sha256"]:
            raise ValueError("Converted hair model does not match the approved hash.")
        print("Recording installation integrity", flush=True)
        paths = [p for p in ROOT.rglob("*") if p.is_file() and not p.is_relative_to(tmp)]
        hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
        manifest = dict(
            version="0.1.0",
            python="3.11.9",
            packages={k: v["version"] for k, v in selected.items()},
            sha256=hashes,
        )
        (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
