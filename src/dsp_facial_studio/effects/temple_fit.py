"""Local upper-ear rests in canonical head cm, x right, y down, z away.

Side names refer to the unmirrored frontal image. Only head-space positions
persist. Clicks use the same working pixel centers as the pinhole solver.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsp_facial_studio.vision.head_pose import HeadPose

Point = tuple[float, float, float]


@dataclass(frozen=True)
class EarFit:
    left: Point | None = None
    right: Point | None = None
    # Optional adjustment to a stock hook at nominal frame size, in mm.
    # Positive values move the tip inward, down, and back, respectively.
    left_hook: Point = (0.0, 0.0, 0.0)
    right_hook: Point = (0.0, 0.0, 0.0)

    def __post_init__(self):
        if self.left is None and self.right is None:
            raise ValueError("Select at least one ear.")
        for side, p, hook in ((-1, self.left, self.left_hook), (1, self.right, self.right_hook)):
            if (
                not isinstance(hook, tuple)
                or len(hook) != 3
                or not all(type(x) in (int, float) and -5 <= x <= 5 for x in hook)
                or (p is None and any(hook))
            ):
                raise ValueError(
                    "Hook corrections require a marked ear and three offsets within +/-5 mm."
                )
            if p is None:
                continue
            if (
                not isinstance(p, tuple)
                or len(p) != 3
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in p)
                or not (5.5 <= side * p[0] <= 10.5 and -3 <= p[1] <= 2.5 and 5.5 <= p[2] <= 11)
            ):
                raise ValueError("Invalid ear position. Check side, pose and input points.")

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8") as stream:
            json.dump(
                dict(
                    version=1,
                    left=self.left,
                    right=self.right,
                    left_hook=self.left_hook,
                    right_hook=self.right_hook,
                ),
                stream,
                allow_nan=False,
            )

    @classmethod
    def load(cls, path: Path):
        raw = json.loads(path.read_text(encoding="utf8"))
        keys = ("left", "right", "left_hook", "right_hook")
        if (
            not isinstance(raw, dict)
            or set(raw) != {"version", *keys}
            or raw["version"] != 1
            or any(raw[k] is not None and not isinstance(raw[k], list) for k in keys)
        ):
            raise ValueError("Invalid ear fit file.")
        return cls(*(tuple(raw[s]) if raw[s] is not None else None for s in keys))


def locate_rest(observations: list[tuple[HeadPose, tuple[float, float]]]) -> Point:
    """Intersect two marked rays or retain the old depth prior for a single view."""
    if len(observations) not in (1, 2):
        raise ValueError("Mark the same ear in one or two views.")
    origins, rays = [], []
    for pose, (u, v) in observations:
        h, w = pose.shape
        if not (0 <= u < w and 0 <= v < h):
            raise ValueError("Ear mark outside the working image.")
        direction = pose.rotation.T @ np.linalg.solve(pose.camera, [u, v, 1.0])
        origins.append(-pose.rotation.T @ pose.translation)
        rays.append(direction / np.linalg.norm(direction))
    if len(rays) == 1:
        depth = 8.25 + 0.45 * observations[0][0].eyewear_fit[1]
        if rays[0][2] <= 1.0e-6:
            raise ValueError("Use a less oblique view.")
        point = origins[0] + rays[0] * ((depth - origins[0][2]) / rays[0][2])
    else:
        # Closest point to both rays. Reject nearly parallel observations.
        if np.linalg.norm(np.cross(*rays)) < math.sin(math.radians(12)):
            raise ValueError("Use views with greater yaw separation.")
        planes = np.eye(3) - np.einsum("ni,nj->nij", rays, rays)
        point = np.linalg.solve(planes.sum(0), np.einsum("nij,nj->i", planes, origins))
    for pose, click in observations:
        xy, z = pose.project(point[None])
        if z[0] <= 1 or np.linalg.norm(xy[0] - click) > max(2.0, 0.008 * max(pose.shape)):
            raise ValueError("Inconsistent ear marks or poses. Retake both views.")
    return tuple(map(float, point))


def arm_contacts(solid):
    """Bottom of the stock cross section at full shader displacement (z=7).

    Intersect actual triangle edges in float64. Use the lower surface that
    rests on the ear, rather than the nominal centreline of either model.
    """
    faces = solid[:, :3].reshape(-1, 3, 3).astype(float)
    edges = np.roll(faces, -1, axis=1)
    crosses = (faces[:, :, 2] < 7) & (edges[:, :, 2] >= 7)
    a, b = faces[crosses], edges[crosses]
    points = a + (b - a) * ((7 - a[:, 2:3]) / (b[:, 2:3] - a[:, 2:3]))
    rests = []
    for sign in (-1, 1):
        section = points[sign * points[:, 0] > 0]
        if len(section) < 3:
            raise ValueError("Missing temple cross section.")
        rests.append(section[section[:, 1].argmax()])
    return np.array(rests)


def fit_offsets(offsets, contacts, fit, tuning, scale):
    """Target independent fixed head-space rests. Keep the native curved hooks."""
    width, clearance, _, _ = tuning
    adjusted = offsets.copy()
    for i, target in enumerate((fit.left, fit.right)):
        if target is None:
            continue
        p = contacts[i] * scale
        p[0] = width * p[0] + np.sign(p[0]) * clearance
        adjusted[i] = target - p
    return adjusted


def fit_hooks(solid, fit):
    """Adjust only the posterior curve once before upload, preserving stock data.

    A cubic displacement with zero derivative at both ends fixes the tangent
    at the seat. Normals follow the inverse transpose of its Jacobian.
    """
    if not any((*fit.left_hook, *fit.right_hook)):
        return solid
    result = solid.copy()
    for side, hook in ((-1, fit.left_hook), (1, fit.right_hook)):
        if not any(hook):
            continue
        # Keep all triangles crossing the z=7 contact section unchanged.
        faces = result.reshape(-1, 3, 7)
        local = faces[faces[:, :, 0].mean(axis=1) * side > 0, :, 2]
        start = local[local.min(axis=1) <= 7].max()
        mask = (solid[:, 0] * side > 0) & (solid[:, 2] > start)
        tail = solid[mask].astype(float)
        span = tail[:, 2].max() - start
        delta = np.array([-side, 1, 1]) * hook / 10
        t = (tail[:, 2:3] - start) / span
        slope = 6 * t * (1 - t) / span
        if np.any(1 + slope * delta[2] <= 0):
            raise ValueError("Hook adjustment reverses depth.")
        tail[:, :3] += t * t * (3 - 2 * t) * delta
        normals = tail[:, 3:6]
        normals[:, 2] -= slope[:, 0] * (normals @ delta) / (1 + slope[:, 0] * delta[2])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        result[mask] = tail
    return result


def split_contacts(solid, fit):
    """Give the vertex shader an exact z=7 ring even on long imported facets.

    Without a ring, interpolation between two displaced endpoints misses
    the calibrated rest. Split only straddling triangles on marked sides.
    """
    faces = solid.reshape(-1, 3, 7)
    z = faces[:, :, 2]
    side = faces[:, :, 0].mean(axis=1)
    marked = np.where(side < 0, fit.left is not None, fit.right is not None)
    split = marked & (z.min(1) < 7) & (z.max(1) > 7)
    pieces = []
    for triangle in faces[split].astype(float):
        for sign in (-1, 1):
            polygon = []
            for i, b in enumerate(triangle):
                a = triangle[i - 1]
                if (a[2] - 7) * (b[2] - 7) < 0:
                    p = a + (b - a) * ((7 - a[2]) / (b[2] - a[2]))
                    p[2] = 7
                    polygon.append(p)
                if sign * (b[2] - 7) >= 0:
                    polygon.append(b)
            for j in range(2, len(polygon)):
                pieces.append([polygon[0], polygon[j - 1], polygon[j]])
    if not pieces:
        return solid
    return np.concatenate((faces[~split], np.asarray(pieces, np.float32))).reshape(-1, 7)


def ear_surface(side):
    """Approximate the pinna relative to its upper attachment, in head cm.

    Horizontal elliptical sections sweep from superior helix to lobule.
    The anterior edge is tangent to z=0 at the rest. No surface extends
    toward the hinge. These nominal dimensions are a shape prior, not
    measurements of the wearer. Mirror only the lateral component.
    """
    # Down, lateral centre, lateral radius, posterior centre, depth radius.
    sections = np.array(
        [
            (-0.55, 0.3, 0.0, 1.6, 0.0),
            (-0.28, 0.2, 0.65, 1.65, 1.25),
            (0.0, 0.0, 0.9, 1.8, 1.8),
            (1.0, -0.1, 1.2, 2.0, 2.0),
            (2.3, -0.2, 1.3, 2.0, 2.0),
            (3.5, -0.2, 1.15, 1.8, 1.7),
            (4.5, -0.1, 0.7, 1.45, 1.1),
            (5.0, 0.0, 0.0, 1.3, 0.0),
        ]
    )
    angle = np.arange(24) * (np.pi / 12)
    y, x, rx, z, rz = sections.T[:, :, None]
    lateral = side * (x + rx * np.sin(angle))
    rings = np.stack((lateral, np.broadcast_to(y, lateral.shape), z - rz * np.cos(angle)), axis=-1)
    nxt = np.roll(rings, -1, axis=1)
    top = np.stack((rings[:-1], rings[1:], nxt[1:]), axis=2)[:-1]
    bottom = np.stack((rings[:-1], nxt[1:], nxt[:-1]), axis=2)[1:]
    return np.concatenate((top, bottom)).reshape(-1, 3, 3).astype(np.float32)


def rear_depth(fit=None):
    """Fixed depth surfaces only for explicitly calibrated sides."""
    faces = []
    if fit is not None:
        for side, rest in ((-1, fit.left), (1, fit.right)):
            if rest is not None:
                faces.extend(ear_surface(side) + rest)
    return np.asarray(faces, np.float32).reshape(-1, 3, 3)
