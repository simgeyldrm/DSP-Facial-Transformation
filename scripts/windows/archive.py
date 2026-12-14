"""Archive exactly the manifest of a private local installation."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def archive(root, target, *, local_portrait=False):
    manifest = (root / "manifest.json").read_bytes()
    files = json.loads(manifest)["sha256"]
    pin = Path(__file__).with_name("portrait.sha256").read_text(encoding="ascii").split()[0]
    if files.get("portrait.jpg") != pin:
        raise ValueError("Expected the approved CC0 portrait")
    photos = {"portrait.jpg"}
    if local_portrait:
        local_pin = Path(__file__).with_name("local-portrait.sha256").read_text(encoding="ascii")
        if files.get("sample.jpg") != local_pin.split()[0]:
            raise ValueError("Expected the original local-only portrait")
        photos.add("sample.jpg")
    elif "sample.jpg" in files:
        raise ValueError("Portrait 2 requires an explicit private --local-portrait archive")
    files["manifest.json"] = hashlib.sha256(manifest).hexdigest()
    total = 0
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=1) as bundle:
        for rel, expected in files.items():
            path = (root / rel).resolve()
            photo = path.suffix.lower() in (".jpg", ".jpeg", ".webp")
            if not path.is_relative_to(root) or (photo and rel not in photos):
                raise ValueError(rel)
            name = "DSP Facial Studio/" + rel
            with path.open("rb") as source, bundle.open(name, "w") as output:
                sha = hashlib.sha256()
                while block := source.read(1024 * 1024):
                    sha.update(block)
                    total += len(block)
                    output.write(block)
                if sha.hexdigest() != expected:
                    raise ValueError(f"Changed build component {rel}")
    with ZipFile(target) as bundle:
        bad = bundle.testzip()
        if bad:
            raise ValueError(bad)
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print(
        json.dumps(
            {
                "archive": str(target),
                "files": len(files),
                "installed_bytes": total,
                "archive_bytes": target.stat().st_size,
                "sha256": digest,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--local-portrait", action="store_true", help="Private owner archive only")
    args = parser.parse_args()
    archive(args.root.resolve(), args.archive.resolve(), local_portrait=args.local_portrait)
