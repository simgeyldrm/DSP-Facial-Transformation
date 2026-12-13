"""Original logo-free saddle-bridge frame, no external mesh or textures.

CAD dimensions in millimetres. Emit contiguous float32 triangle lists in
canonical centimetres, x right, y down, z away. Closed rims use periodic
Catmull-Rom splines, arms use clamped endpoints and tapered oval sections.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrameDimensions:
    bridge_mm: float = 16
    lens_width_mm: float = 49
    lens_height_mm: float = 37
    frame_width_mm: float = 139
    temple_length_mm: float = 143
    temple_spread_mm: float = 0
    tilt_deg: float = 6
    vertex_mm: float = 13
    # Optional viewer-left/right offsets from estimated attachment depth.
    ear_depth_offsets_mm: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        for value, (lo, hi) in zip(
            (
                self.bridge_mm,
                self.lens_width_mm,
                self.lens_height_mm,
                self.frame_width_mm,
                self.temple_length_mm,
                self.temple_spread_mm,
                self.tilt_deg,
                self.vertex_mm,
            ),
            [(12, 22), (43, 55), (30, 45), (125, 155), (130, 155), (-6, 12), (0, 12), (10, 17)],
            strict=True,
        ):
            if not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError("Frame calibration outside supported physical range.")
        if (
            not isinstance(self.ear_depth_offsets_mm, tuple)
            or len(self.ear_depth_offsets_mm) != 2
            or not all(-10 <= mm <= 10 for mm in self.ear_depth_offsets_mm)
        ):
            raise ValueError("Expected two ear depth offsets within +/-10 mm.")
        if self.bridge_mm + 2 * self.lens_width_mm + 14 > self.frame_width_mm:
            raise ValueError("Insufficient space for rims and hinges.")


def _curve(points, loop=False):
    path = np.asarray(points, float)
    pad = np.pad(path, ((1, 2 if loop else 1), (0, 0)), mode="wrap" if loop else "edge")
    a, b, c, d = [pad[i : i + len(pad) - 3, None] for i in range(4)]
    t = np.arange(8)[None, :, None] / 8
    result = (
        b + 0.5 * t * ((c - a) + t * ((2 * a - 5 * b + 4 * c - d) + t * (3 * (b - c) + d - a)))
    ).reshape(-1, path.shape[1])
    return result if loop else np.vstack((result, path[-1]))


def _unit(v):
    return v / np.maximum(1.0e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def _sweep(path, axis, material=0, loop=False):
    # Last two columns are transverse and depth radii.
    p = path[:, :3]
    tangent = _unit(
        np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0) if loop else np.gradient(p, axis=0)
    )
    u = _unit(np.cross(tangent, axis))
    v = np.cross(u, tangent)
    angle = np.arange(16) * np.pi / 8
    c, s = (np.sign(t) * np.abs(t) ** 0.62 for t in (np.cos(angle), np.sin(angle)))
    a = path[:, 3, None, None] * u[:, None]
    b = path[:, 4, None, None] * v[:, None]
    verts = p[:, None] + c[:, None] * a + s[:, None] * b
    normals = _unit(
        np.sign(c[:, None]) * np.abs(c[:, None]) ** 2.22 * u[:, None] / path[:, 3, None, None]
        + np.sign(s[:, None]) * np.abs(s[:, None]) ** 2.22 * v[:, None] / path[:, 4, None, None]
    )
    grid = np.concatenate((verts, normals, np.full((*verts.shape[:2], 1), material)), axis=2)
    if loop:
        grid = np.concatenate((grid, grid[:1]))
    side = np.roll(grid, -1, axis=1)
    skin = np.stack(
        (grid[:-1], grid[1:], side[1:], grid[:-1], side[1:], side[:-1]), axis=2
    ).reshape(-1, 7)
    if loop:
        return skin
    caps = []
    for i, sign in ((0, -1), (-1, 1)):
        center = np.broadcast_to(p[i], verts[i].shape)
        cap = np.stack((center, verts[i], np.roll(verts[i], -1, axis=0)), axis=1).reshape(-1, 3)
        caps.append(
            np.column_stack(
                (cap, np.broadcast_to(sign * tangent[i], cap.shape), np.full(len(cap), material))
            )
        )
    return np.vstack([skin, *caps])


def acetate_mesh(d):
    # Right aperture. A flattened brow and rounded, narrower lower rim.
    rim = _curve(
        [
            (1, -0.20),
            (0.89, 0.52),
            (0.53, 0.91),
            (-0.12, 1),
            (-0.70, 0.83),
            (-0.94, 0.41),
            (-1, -0.25),
            (-0.89, -0.76),
            (-0.49, -0.96),
            (0.20, -1),
            (0.88, -0.87),
        ],
        True,
    )
    x = d.bridge_mm / 20 + (1 + rim[:, 0]) * d.lens_width_mm / 20
    y = 0.23 + rim[:, 1] * d.lens_height_mm / 20
    # 12 mm from the canonical eye centre to cornea, plus back vertex distance.
    slope = math.tan(math.radians(d.tilt_deg))

    def depth(x, y):
        return -1.2 - d.vertex_mm / 10 + slope * y + 0.012 * (x - 2) ** 2

    z = depth(x, y)
    lens = np.column_stack((x, y, z))
    outward = _unit(np.roll(rim, -1, axis=0) - np.roll(rim, 1, axis=0))[:, [1, 0]] * [1, -1]
    radius = 0.156 - 0.045 * rim[:, 1]
    center = lens.copy()
    center[:, :2] += outward * (radius - 0.024)[:, None]
    solid = [
        _sweep(np.column_stack((center, radius, np.full_like(x, 0.185))), (0, 0, 1), loop=True)
    ]
    # Shallow lens bowl with smooth, analytically oriented highlights.
    center = lens.mean(0)
    center[2] -= 0.095
    panel = np.stack(
        (np.broadcast_to(center, lens.shape), lens, np.roll(lens, -1, axis=0)), axis=1
    ).reshape(-1, 3)
    n = _unit(
        np.column_stack(
            (
                0.055 * (panel[:, 0] - center[0]),
                slope + 0.052 * (panel[:, 1] - 0.23),
                -np.ones(len(panel)),
            )
        )
    )
    glass = np.column_stack((panel, n, np.full(len(panel), 2)))
    half = d.bridge_mm / 20
    end = d.frame_width_mm / 20 - 0.16
    for line, axis, material in [
        (
            [
                (0, -0.88, 0.20, 0.19),
                (0.53 * half, -0.81, 0.19, 0.18),
                (0.96 * half, -0.59, 0.22, 0.18),
            ],
            (0, 0, 1),
            0,
        ),
        (
            [
                (x.max() - 0.09, -0.88, 0.27, 0.18),
                (end - 0.37, -0.94, 0.34, 0.21),
                (end, -0.94, 0.30, 0.18),
            ],
            (0, 0, 1),
            0,
        ),
    ]:
        a = _curve(line)
        solid.append(_sweep(np.insert(a, 2, depth(a[:, 0], a[:, 1]), axis=1), axis, material))
    # Integrated nose rest and twin polished hinge pins.
    pad = _curve(
        [
            (half - 0.11, -0.38, -2.28, 0.04, 0.04),
            (half - 0.085, 0.06, -2.18, 0.13, 0.135),
            (half + 0.03, 0.46, -2.06, 0.12, 0.13),
            (half + 0.17, 0.68, -2.03, 0.005, 0.005),
        ]
    )
    pad[:, 2] -= (d.vertex_mm - 13) / 10
    solid.append(_sweep(pad, (0, 0, 1), 3))
    for q in (end - 0.39, end - 0.18):
        z = depth(q, -0.94)
        solid.append(
            _sweep(
                _curve(
                    [
                        (q, -0.94, z - 0.253, 0.001, 0.001),
                        (q, -0.94, z - 0.236, 0.061, 0.061),
                        (q, -0.94, z - 0.10, 0.055, 0.055),
                    ]
                ),
                (1, 0, 0),
                1,
            )
        )
    # Estimated superior ear at z~7 cm. Turn down and inward behind the pinna.
    # Length is the nominal unfolded centreline from hinge to tip.
    arm = _curve(
        [
            (end - 0.08, -0.94, depth(end, -0.94), 0.285, 0.158),
            (end + 0.06, -0.94, -1.6, 0.29, 0.154),
            (end + 0.36, -0.92, 0.1, 0.245, 0.126),
            (7.84, -0.83, 4.8, 0.18, 0.115),
            (7.91, -0.79, 6.9, 0.18, 0.122),
            (7.83, -0.62, 7.85, 0.215, 0.14),
            (7.57, 0.56, 9.62, 0.29, 0.15),
            (7.22, 1.86, 11.15, 0.25, 0.126),
            (7.17, 1.96, 11.27, 0.01, 0.01),
        ]
    )
    delta = np.diff(arm[:, :3], axis=0)
    low, high = 0.6, 1.4
    for _ in range(20):
        scale = (low + high) / 2
        if np.linalg.norm(delta * [1, 1, scale], axis=1).sum() < d.temple_length_mm / 10:
            low = scale
        else:
            high = scale
    arm[:, 2] = arm[0, 2] + (arm[:, 2] - arm[0, 2]) * scale
    solid.append(_sweep(arm, (1, 0, 0)))

    def pair(v):
        return np.ascontiguousarray(np.vstack((v, v * [-1, 1, 1, -1, 1, 1, 1])), np.float32)

    return pair(np.concatenate(solid)), pair(glass)
