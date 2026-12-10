"""Extract verified logo-free geometry for the desktop eyewear renderer."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

SOURCES = {
    "acetate.glb": "d31285108a295bbbe381cdaff60d0b9aa318c4d052f6a7fd6e06ad8ec102d16a",
    "round_spectacles_1k.gltf": "1e3121eafce63f14d5ab4c562d1c6336c4273ff6473b3ad6d9cc295086340cb7",
    "round_spectacles.bin": "211ccd70fa6e46269c865921051cf77cfd19b5accf76e85e4c024b91c3347540",
}


def prepare(root: Path, output: Path) -> None:
    raw = {}
    for name, expected in SOURCES.items():
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Eyewear asset hash mismatch for {name}.")
        raw[name] = data
    data = raw["acetate.glb"]
    (json_length,) = struct.unpack_from("<I", data, 12)
    sources = (
        ("acetate", json.loads(data[20 : 20 + json_length]), data[28 + json_length :]),
        ("metal", json.loads(raw["round_spectacles_1k.gltf"]), raw["round_spectacles.bin"]),
    )
    arrays = {}
    axes = np.array([1, -1, -1], np.float32)
    for style, doc, buffer in sources:

        def read(i, doc=doc, buffer=buffer):
            accessor = doc["accessors"][i]
            view = doc["bufferViews"][accessor["bufferView"]]
            kind = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[accessor["componentType"]]
            count = accessor["count"]
            stride = {"SCALAR": 1, "VEC3": 3}[accessor["type"]]
            assert view.get("byteStride", np.dtype(kind).itemsize * stride) == (
                np.dtype(kind).itemsize * stride
            )
            offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            return np.frombuffer(buffer, kind, count * stride, offset).reshape(count, stride)

        components = []
        faces = []
        for mesh in doc["meshes"]:
            for part in mesh["primitives"]:
                index = read(part["indices"]).reshape(-1)
                pos = read(part["attributes"]["POSITION"]) * axes
                normal = read(part["attributes"]["NORMAL"]) * axes
                material = doc["materials"][part["material"]]["name"].lower()
                lens = "lens" in material or "glass" in material
                slot = 2 if lens else int("metal" in material or style == "metal")
                if "silicone" in material:
                    slot = 3
                rows = np.column_stack((pos, normal, np.full(len(pos), slot, np.float32)))
                offset = sum(len(component) for component in components)
                faces.append((lens, index.astype(np.uint32) + offset))
                components.append(rows)
        rows = np.concatenate(components)
        lenses = np.concatenate([ix for lens, ix in faces if lens])
        solid = np.concatenate([ix for lens, ix in faces if not lens])
        points = rows[np.unique(lenses), :3]
        centers = []
        for side in (-1, 1):
            subset = points[points[:, 0] * side > 0]
            centers.append((subset.max(axis=0) + subset.min(axis=0)) / 2)
        span = centers[1][0] - centers[0][0]
        rows[:, :3] = (rows[:, :3] - np.mean(centers, axis=0)) * (6.302291 / span)
        # Camera-space convention: x right, y down, z away. The asset front
        # sits ahead of the canonical nose and eyes.
        rows[:, :3] += [0, 0.20, -2.78]
        arrays[f"{style}_vertices"] = rows
        arrays[f"{style}_solid"] = solid
        arrays[f"{style}_lens"] = lenses
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
