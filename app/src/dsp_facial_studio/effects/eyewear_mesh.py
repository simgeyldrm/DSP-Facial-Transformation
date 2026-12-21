"""Small procedural eyewear solids in canonical face coordinates (centimeters)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from dsp_facial_studio.vision.head_pose import BRIDGE_ID, reference_point

from .catalog import GlassesPreset
from .color import srgb_to_linear

REFERENCE_IOD = 4.445859 + 1.856432
NOSE_CONTACTS = np.array([reference_point(i) for i in (122, 351)])
_THETA = np.linspace(0, 2 * np.pi, 28, endpoint=False)
_PROFILE = np.array(
    [(-0.62, -1), (0.62, -1), (1, -0.52), (1, 0.52), (0.62, 1), (-0.62, 1), (-1, 0.52), (-1, -0.52)]
)
_ROUND = np.column_stack(
    (
        np.cos(np.arange(6) * np.pi / 3 + np.pi / 6),
        np.sin(np.arange(6) * np.pi / 3 + np.pi / 6),
    )
)


@dataclass(frozen=True, eq=False)
class EyewearMesh:
    faces: np.ndarray
    normals: np.ndarray
    rear_arm: np.ndarray
    material: np.ndarray
    # Each pane contains a convex boundary followed by its optical center.
    lenses: np.ndarray
    centers: np.ndarray
    metallic: bool


def _unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def _quads(rings: np.ndarray, *, close: bool) -> tuple[np.ndarray, np.ndarray]:
    """Join neighboring cross sections and orient facet normals out of the solid."""
    if close:
        rings = np.concatenate((rings, rings[:1]))
    next_side = np.roll(rings, -1, axis=1)
    quads = np.stack((rings[:-1], rings[1:], next_side[1:], next_side[:-1]), axis=2)
    normals = _unit(np.cross(quads[:, :, 1] - quads[:, :, 0], quads[:, :, 3] - quads[:, :, 0]))
    centers = (rings[:-1].mean(axis=1) + rings[1:].mean(axis=1)) * 0.5
    outward = quads.mean(axis=2) - centers[:, None, :]
    normals *= np.where(np.sum(outward * normals, axis=2, keepdims=True) < 0, -1.0, 1.0)
    return quads.reshape(-1, 4, 3), normals.reshape(-1, 3)


def _shaft(path, width, depth, profile):
    tangent = _unit(np.gradient(path, axis=0))
    across = _unit(np.cross(tangent, (0.0, 1.0, 0.0)))
    up = _unit(np.cross(across, tangent))
    rings = (
        path[:, None, :]
        + up[:, None, :] * (np.asarray(width)[:, None, None] * profile[None, :, 0, None])
        + across[:, None, :] * (np.asarray(depth)[:, None, None] * profile[None, :, 1, None])
    )
    faces, normals = _quads(rings, close=False)
    # Close the hinge and ear tip volumes with a small triangle fan. The
    # raster interface takes quads, so the last vertex repeats for a triangle.
    caps = rings[[0, -1]]
    centers = np.broadcast_to(path[[0, -1], None, :], caps.shape)
    neighbor = np.roll(caps, -1, axis=1)
    fan = np.stack((centers, caps, neighbor, neighbor), axis=2).reshape(-1, 4, 3)
    outward = np.array((-tangent[0], tangent[-1])).repeat(len(profile), axis=0)
    return np.concatenate((faces, fan)), np.concatenate((normals, outward))


@lru_cache(maxsize=8)
def eyewear_mesh(preset: GlassesPreset, scale: float) -> EyewearMesh:
    """Build beveled rims and tapered bridge and temple volumes."""
    metallic = preset.identifier == "glasses.gold-frame"
    profile = _ROUND if metallic else _PROFILE
    iod = REFERENCE_IOD * scale
    radii = np.array(preset.lens_radii) * iod
    half_width = preset.rim * iod * (0.46 if metallic else 0.95)
    half_depth = 0.105 if metallic else 0.245
    vertex_depth = -1.42 if metallic else -1.45
    wrap = 0.16
    exponent = 0.95 if metallic else 0.76  # rounded acetate silhouette
    circle = np.column_stack((np.cos(_THETA), np.sin(_THETA)))
    outline = np.sign(circle) * np.abs(circle) ** exponent
    faces, normals, rear, material = [], [], [], []
    lenses, centers, bridge_ends = [], [], []
    base = srgb_to_linear((0.72, 0.53, 0.31) if metallic else (0.21, 0.135, 0.105))

    def append(mesh, tint=1.0, arm=0.0, color=base):
        quads, directions = mesh
        faces.append(quads)
        normals.append(directions)
        rear.append(np.broadcast_to(arm, (len(quads),)))
        colors = color * np.broadcast_to(tint, (len(quads),))[:, None]
        material.append(colors)

    for side in (-1, 1):
        cx, cy = side * 0.51 * iod, 0.30

        def plane(xy, side=side, cx=cx, cy=cy):
            z = vertex_depth + wrap * side * xy[..., 0] + 0.04 * xy[..., 1]
            return np.stack((xy[..., 0] + cx, xy[..., 1] + cy, z), axis=-1)

        # Follow the contour in the inclined lens plane. A separate normal
        # extrusion gives the front bevel, inner wall and rear wall real depth.
        mid = plane(outline * (radii + half_width * 0.82))
        center = plane(np.zeros(2))
        radial = _unit(mid - center)
        normal = _unit(np.array([-wrap * side, -0.04, 1.0]))
        rings = (
            mid[:, None, :]
            + half_width * radial[:, None, :] * profile[None, :, 0, None]
            + half_depth * normal * profile[None, :, 1, None]
        )
        grain = np.ones_like(_THETA)
        if not metallic:
            grain += 0.23 * np.sin(3 * _THETA + side) + 0.12 * np.cos(7 * _THETA)
        append(_quads(rings, close=True), tint=np.repeat(grain, len(profile)))
        pane = plane(outline * (radii + half_width * 0.35)) + 0.02 * normal
        lenses.append(np.vstack((pane, center + 0.02 * normal)))
        centers.append(center)

        inner = plane(np.array([-side * 0.94 * (radii[0] + half_width), -0.28 * radii[1]]))
        bridge_ends.append(inner)
        hinge = plane(np.array([side * 0.94 * (radii[0] + half_width), -0.36 * radii[1]]))
        joint = hinge + np.array([side * 0.52, -0.02, 0.54])
        power = 0.73 if metallic else 1.20
        append(
            _shaft(
                np.array([hinge, joint]),
                [0.18 * power, 0.17 * power],
                [0.15 * power, 0.14 * power],
                profile,
            ),
            1.18,
        )
        if not metallic:
            rivet = hinge + np.array([side * 0.09, 0, -0.30])
            append(
                _shaft(
                    np.array([rivet, rivet + np.array([0.0, 0.0, -0.055])]),
                    [0.082, 0.074],
                    [0.076, 0.069],
                    _ROUND,
                ),
                color=srgb_to_linear((0.68, 0.58, 0.42)),
            )
        mid_arm = np.array([side * max(abs(joint[0]) + 0.43, 6.91), hinge[1] + 0.13, 2.6])
        rear_arm = np.array([side * max(abs(mid_arm[0]) + 0.24, 7.55), hinge[1] + 0.46, 6.78])
        tip = rear_arm + np.array([-side * 0.31, 0.92, 0.84])
        append(
            _shaft(
                np.array([joint, mid_arm, rear_arm, tip]),
                np.array([0.17, 0.16, 0.13, 0.088]) * power,
                np.array([0.14, 0.11, 0.10, 0.07]) * power,
                profile,
            ),
            tint=0.85,
            arm=np.repeat((0.24, 0.93, 1.0, 0.24, 1.0), len(profile)),
        )

    bridge_left, bridge_right = bridge_ends
    saddle = reference_point(BRIDGE_ID) + np.array([0, 0.045, -0.35])
    joints = [0.52 * endpoint + 0.48 * saddle for endpoint in bridge_ends]
    for joint in joints:
        joint[1] -= 0.10
    r = 0.087 if metallic else 0.148
    append(
        _shaft(
            np.array([bridge_left, joints[0], saddle, joints[1], bridge_right]),
            [r, r, 0.91 * r, r, r],
            [0.80 * r] * 5,
            profile,
        ),
        tint=1.12,
    )
    if metallic:
        # Small transparent pad mounts stay next to the bridge, clear of the eyes.
        for side, contact in zip((-1, 1), NOSE_CONTACTS, strict=True):
            top = contact + np.array([side * 0.12, -0.05, -0.29])
            lower = contact + np.array([side * 0.13, 0.36, -0.23])
            append(_shaft(np.array([top, lower]), [0.11, 0.09], [0.075, 0.054], _ROUND), 1.48)
    items = (
        np.concatenate(faces),
        np.concatenate(normals),
        np.concatenate(rear),
        np.concatenate(material),
        np.stack(lenses),
        np.stack(centers),
    )
    for array in items:
        array.setflags(write=False)
    return EyewearMesh(*items, metallic)
