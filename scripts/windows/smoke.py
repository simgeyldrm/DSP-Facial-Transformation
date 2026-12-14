"""Exercise the actual launcher with isolated paths and a hidden camera-free Qt window."""

import argparse
import json
import os
import subprocess
from pathlib import Path


def smoke(root, output, flags, *, local_portrait=False):
    output.mkdir(parents=True, exist_ok=False)
    # Poison external search paths to catch any dependency on a development install.
    env = dict(
        os.environ,
        DSP_SMOKE_DIR=str(output),
        PYTHONPATH=str(output / "absent"),
        PYTHONHOME=str(output / "absent"),
        PATH=os.environ["SystemRoot"] + "\\System32",
    )
    process = subprocess.run(
        [str(root / "DSP Facial Studio.exe"), "--smoke", *flags],
        cwd=output,
        env=env,
        timeout=150,
        check=False,
    )
    if process.returncode:
        raise RuntimeError(
            f"Launcher exited with {process.returncode}. See {output / 'startup.log'}"
        )
    data = json.loads((output / "smoke.json").read_text())
    assert data["icon"] and data["tabs"] == 4, data
    assert all(
        Path(path).resolve().is_relative_to(root)
        for path in [*data["paths"], data["interpreter"], data["chart"]]
    ), data
    assert Path(data["chart"]).name == "signal-chart.png"
    expected = {"Portrait 1": ["portrait.jpg", [3336, 5340]]}
    if local_portrait:
        expected["Portrait 2"] = ["sample.jpg", [1295, 1214]]
    expected["Signal Chart"] = ["signal-chart.png", [512, 800]]
    assert (root / "sample.jpg").exists() == local_portrait
    assert list(data["samples"].items()) == list(expected.items()), data
    if "--cpu" in flags:
        assert data["mode"] == "cpu" and all("CPU" in s for s in data["report"] if ".onnx" in s)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--local-portrait", action="store_true")
    args = parser.parse_args()
    smoke(
        args.root.resolve(),
        args.output.resolve(),
        ["--cpu"] if args.cpu else ["--check"],
        local_portrait=args.local_portrait,
    )
