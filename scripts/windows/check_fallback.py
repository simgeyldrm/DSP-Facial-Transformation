"""Isolated packaging checks that do not edit installed models or use devices."""

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch


def check(root):
    spec = importlib.util.spec_from_file_location("studio_boot", root / "desktop.py")
    boot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(boot)
    manifest = json.loads((root / "manifest.json").read_bytes())
    with patch.object(boot, "cuda_device", return_value=None):
        mode, hybrid, reasons = boot.plan(manifest)
        assert mode == "cpu" and hybrid and any("NVIDIA" in s for s in reasons)
        print("Absent CUDA device", reasons)
    for key in ("face_landmarker", "hair_segmenter", "selfie_multiclass", "face_detection_yunet"):
        filename = next(p for p in manifest["sha256"] if p.startswith("models/" + key))
        bad = dict(manifest, sha256={**manifest["sha256"], filename: "0" * 64})
        mode, hybrid, reasons = boot.plan(bad)
        assert hybrid == (not key.startswith("face_"))
        assert any(filename in s for s in reasons)
        print("Simulated integrity failure", filename, mode, reasons[-1])
    for bad in (
        dict(manifest, packages={"numpy": "0"}),
        dict(manifest, sha256={"studio.ico": "0" * 64}),
    ):
        try:
            boot.plan(bad)
        except RuntimeError as e:
            assert "Restore" in str(e)
            print("Rejected simulated damage", e)
        else:
            raise AssertionError("Expected critical integrity failure")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
