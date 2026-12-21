"""Compile a Windows installer from the reviewed application inventory."""

import hashlib
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE / "app"
CSC = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
SETUP = HERE / "dist" / "DSP-Facial-Studio-Setup-0.1.0.exe"
FORBIDDEN = "3b07f7f175c5f6b53e7ed5690cab6cb25efe90274781db4b5db9c50ac37e7deb"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compile_program(cs, exe, *extra):
    subprocess.run(
        [
            CSC,
            "/nologo",
            "/target:winexe",
            "/platform:x64",
            "/optimize+",
            "/r:System.Windows.Forms.dll",
            "/r:System.Drawing.dll",
            "/win32icon:" + str(APP / "studio.ico"),
            "/out:" + str(exe),
            *extra,
            cs,
        ],
        check=True,
    )


def build():
    files = sorted(p for p in APP.rglob("*") if p.is_file()) + [HERE / n for n in ("Setup.cs", "Launcher.cs", "build.py", "LICENSE", "AUTHORS.md", "THIRD_PARTY_NOTICES")]
    inventory = HERE / "inventory.json"
    expected = json.loads(inventory.read_bytes())
    actual = {p.relative_to(HERE).as_posix(): sha(p) for p in files if p != inventory}
    if actual != expected or FORBIDDEN in actual.values():
        raise ValueError("Snapshot contents differ from the approved local inventory.")
    SETUP.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        tmp = Path(folder)
        launcher = tmp / "DSP Facial Studio.exe"
        compile_program(HERE / "Launcher.cs", launcher)
        with zipfile.ZipFile(tmp / "payload.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                if p.is_relative_to(APP):
                    z.write(p, p.relative_to(APP))
            z.write(launcher, launcher.name)
        compile_program(
            HERE / "Setup.cs",
            tmp / SETUP.name,
            "/r:System.IO.Compression.dll",
            "/r:System.IO.Compression.FileSystem.dll",
            "/r:Microsoft.CSharp.dll",
            "/resource:" + str(tmp / "payload.zip") + ",Payload",
            "/resource:" + str(APP / "Terms.txt") + ",Details",
        )
        (tmp / SETUP.name).replace(SETUP)
    (SETUP.parent / "SHA256SUMS.txt").write_text(
        f"{sha(SETUP)}  {SETUP.name}\n", encoding="ascii"
    )


if __name__ == "__main__":
    build()
