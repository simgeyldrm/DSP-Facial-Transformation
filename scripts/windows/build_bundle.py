"""Build a private, relocatable Windows installation from a verified local profile."""

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
from importlib.metadata import distributions
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
APP = Path("src/dsp_facial_studio")
DEV = {"pytest", "ruff", "iniconfig", "pluggy", "pygments"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)


def artwork(folder):
    # Original signal trace, BGRA with transparent corners, multiple shell sizes.
    icon = np.zeros((512, 512, 4), np.uint8)
    for i in (111, 401):
        for j in (111, 401):
            cv2.circle(icon, (i, j), 105, (51, 32, 18, 255), -1)
    cv2.rectangle(icon, (6, 111), (506, 401), (51, 32, 18, 255), -1)
    cv2.rectangle(icon, (111, 6), (401, 506), (51, 32, 18, 255), -1)
    trace = np.array(
        [(67, 264), (135, 264), (199, 109), (280, 392), (347, 204), (377, 264), (442, 264)]
    )
    cv2.polylines(icon, [trace], False, (201, 227, 80, 255), 33, cv2.LINE_AA)
    cv2.circle(icon, (406, 114), 32, (125, 172, 255, 255), -1, cv2.LINE_AA)
    sizes = (16, 24, 32, 48, 64, 128, 256)
    data = bytearray()
    header = bytearray(struct.pack("<HHH", 0, 1, len(sizes)))
    for size in sizes:
        png = cv2.imencode(".png", cv2.resize(icon, (size, size), interpolation=cv2.INTER_AREA))[1]
        header += struct.pack(
            "<BBBBHHII",
            size % 256,
            size % 256,
            0,
            0,
            1,
            32,
            len(png),
            6 + 16 * len(sizes) + len(data),
        )
        data += png.tobytes()
    (folder / "studio.ico").write_bytes(header + data)
    # Non-photographic sample for the laboratory and package health checks.
    y, x = np.mgrid[0:512, 0:800]
    chart = np.full((512, 800, 3), (51, 32, 18), np.uint8)
    chart[92:304, 32:768] = np.rint(128 + 118 * np.sin((x[92:304, 32:768] - 32) ** 2 * 0.0015))[
        ..., None
    ]
    for i, color in enumerate(
        [
            (210, 235, 240),
            (0, 195, 224),
            (176, 190, 24),
            (110, 188, 66),
            (183, 84, 205),
            (72, 81, 235),
            (169, 73, 32),
            (24, 24, 24),
        ]
    ):
        chart[325:428, 32 + 92 * i : 124 + 92 * i] = color
    cv2.putText(
        chart,
        "DSP   /   FREQUENCY SWEEP",
        (32, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (201, 227, 80),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        chart,
        "Open a local portrait to try facial effects.",
        (32, 480),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (239, 235, 225),
        1,
        cv2.LINE_AA,
    )
    (folder / "signal-chart.png").write_bytes(cv2.imencode(".png", chart)[1].tobytes())


def runtime(folder, site):
    base = Path(sys.base_prefix)
    if sys.version_info[:3] != (3, 11, 9) or sys.platform != "win32" or sys.maxsize < 2**32:
        raise RuntimeError("Use the validated 64-bit Windows Python 3.11.9 build environment.")
    pins = {
        re.sub("[-_.]+", "-", k).lower(): v
        for k, v in (
            row.split("==")
            for row in (ROOT / "gpu-requirements.txt").read_text().splitlines()
            if row.strip()
        )
        if k not in DEV
    }
    packages = {
        re.sub("[-_.]+", "-", dist.name).lower(): dist for dist in distributions(path=[str(site)])
    }
    for k, v in pins.items():
        if k not in packages or packages[k].version != v:
            raise ValueError(f"Build input must contain {k}=={v}")
    for name in (
        "python.exe",
        "pythonw.exe",
        "python311.dll",
        "python3.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "LICENSE.txt",
    ):
        copy(base / name, folder / name)
    for name in ("Lib", "DLLs"):
        shutil.copytree(
            base / name,
            folder / name,
            ignore=shutil.ignore_patterns(
                "site-packages",
                "__pycache__",
                "test",
                "tests",
                "*.pyc",
                "*.pth",
                "ensurepip",
                "idlelib",
                "tkinter",
                "turtledemo",
                "_test*",
                "_tkinter*",
                "tk86t.dll",
                "tcl86t.dll",
            ),
        )
    # A ._pth file isolates the application from PYTHONPATH, user sites and registry paths.
    (folder / "python311._pth").write_text(
        ".\nLib\nDLLs\nLib/site-packages\n../src\n", encoding="ascii"
    )
    for name in pins:
        dist = packages[name]
        for rel in dist.files or ():
            if (
                ".." in rel.parts
                or rel.is_absolute()
                or rel.suffix.lower() in (".pyc", ".jpg", ".jpeg", ".exe", ".onnx", ".whl")
            ):
                continue
            if any(part in {"__pycache__", "tests", "examples", "test"} for part in rel.parts):
                continue
            if rel.name.startswith("haarcascade_") and rel.name not in {
                "haarcascade_eye.xml",
                "haarcascade_eye_tree_eyeglasses.xml",
                "haarcascade_frontalface_default.xml",
                "haarcascade_frontalface_alt2.xml",
            }:
                continue
            if rel.parts[:2] in {
                ("PySide6", "qml"),
                ("PySide6", "scripts"),
                ("PySide6", "resources"),
            }:
                continue
            if rel.name in {
                "Qt6WebEngineCore.dll",
                "Qt6WebEngineWidgets.dll",
                "Qt6WebEngineQuick.dll",
                "direct_url.json",
            }:
                continue
            src = site / rel
            dst = folder / "Lib/site-packages" / rel
            if not src.resolve().is_relative_to(site):
                raise ValueError(str(src))
            copy(src, dst)
            if rel.hash and rel.hash.mode == "sha256":
                actual = base64.urlsafe_b64encode(bytes.fromhex(digest(dst))).decode().rstrip("=")
                if actual != rel.hash.value:
                    raise ValueError(f"Wheel RECORD mismatch for {rel}")
    return pins


def launcher(dest, version):
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        source = Path(tmp) / "Launcher.cs"
        source.write_text((HERE / "Launcher.cs").read_text().replace("@VERSION@", version))
        subprocess.run(
            [
                str(compiler),
                "/nologo",
                "/target:winexe",
                "/platform:x64",
                "/optimize+",
                "/reference:System.Windows.Forms.dll",
                "/win32icon:" + str(dest / "studio.ico"),
                "/out:" + str(dest / "DSP Facial Studio.exe"),
                str(source),
            ],
            check=True,
        )


def build(dest, site, *, local_portrait=False):
    from dsp_facial_studio.vision.hair_segmenter import HAIR_EXPORT
    from dsp_facial_studio.vision.model_registry import MODEL_REGISTRY, verify_model_file
    from dsp_facial_studio.vision.selfie_segmentation import EXPORT

    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    portrait_hash = (HERE / "portrait.sha256").read_text(encoding="ascii").split()[0]
    if digest(HERE / "portrait.jpg") != portrait_hash:
        raise ValueError("Portrait differs from the licensed original")
    dest.mkdir(parents=True, exist_ok=False)
    artwork(dest)
    launcher(dest, version)
    for name in (
        "desktop.py",
        "Create Desktop Shortcut.vbs",
        "Check Installation.cmd",
        "Start CPU.cmd",
        "README.txt",
        "NOTICES.txt",
        "portrait.jpg",
    ):
        copy(HERE / name, dest / name)
    if local_portrait:
        pin = (HERE / "local-portrait.sha256").read_text(encoding="ascii").split()[0]
        if digest(ROOT / "sample.jpg") != pin:
            raise ValueError("Unexpected local development portrait")
        copy(ROOT / "sample.jpg", dest / "sample.jpg")
    for path in (ROOT / APP).rglob("*.py"):
        copy(path, dest / path.relative_to(ROOT))
    for filename in ("face_depth.npz", "face_depth.LICENSE.txt", "eyewear.npz"):
        path = APP / "effects/assets" / filename
        copy(ROOT / path, dest / path)
    for spec in (*MODEL_REGISTRY.values(), EXPORT, HAIR_EXPORT):
        model = Path("models") / spec.filename
        verify_model_file(ROOT / model, spec)
        copy(ROOT / model, dest / model)
        verify_model_file(dest / model, spec)
    for doc in ("model_licenses.md", "phase4f6_eyewear.md", "phase4f6_hair_quality.md"):
        copy(ROOT / "docs" / doc, dest / "notices" / doc)
    mit = (site / "onnxruntime/LICENSE").read_text()
    if "Copyright (c) Microsoft Corporation" not in mit:
        raise RuntimeError("Review MIT template before building")
    (dest / "notices/YuNet-MIT.txt").write_text(
        mit.replace(
            "Copyright (c) Microsoft Corporation",
            "Copyright (c) 2020 Shiqi Yu <shiqi.yu@gmail.com>",
        )
    )
    pins = runtime(dest / "runtime", site)
    print("Verifying local installation", flush=True)
    hashes = {
        p.relative_to(dest).as_posix(): digest(p) for p in sorted(dest.rglob("*")) if p.is_file()
    }
    manifest = dict(version=version, python="3.11.9", packages=pins, sha256=hashes)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(dest, len(hashes), digest(dest / "manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--profile", type=Path, required=True, help="Pinned build input, never required to launch"
    )
    parser.add_argument("--local-portrait", action="store_true", help="Private owner build only")
    args = parser.parse_args()
    build(
        args.dest.resolve(),
        args.profile.resolve() / "Lib/site-packages",
        local_portrait=args.local_portrait,
    )
