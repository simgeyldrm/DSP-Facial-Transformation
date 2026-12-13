"""Local two-layer hair matting, linear-light RGB in [0,1], source pixels."""

import cv2
import numpy as np


def _rise(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def _layers(rgb, prior, radius):
    """Soft trimap. Reflected windows need samples from both confident classes."""

    def mean(x):
        return cv2.boxFilter(x, -1, (2 * radius + 1,) * 2, borderType=cv2.BORDER_REFLECT_101)

    def estimate(weight):
        mass = mean(weight)
        color = mean(rgb * weight[..., None]) / np.maximum(mass[..., None], 1e-6)
        return color, _rise(mass, 0.01, 0.12)

    foreground, f = estimate(_rise(prior, 0.72, 0.94))
    background, b = estimate(1 - _rise(prior, 0.06, 0.23))
    return foreground, background, f * b


def color_matte(linear, prior):
    """Project unknown RGB onto the local background-to-hair segment.

    Reject unrelated colours, weak separation and one-sided windows. The
    confidence weights express local evidence, not a semantic probability.
    """
    radius = int(np.clip(round(max(prior.shape) / 30), 6, 32))
    fg, bg, support = _layers(linear, prior, radius)
    # A detached lock can be farther than one window from opaque hair.
    # Borrow more distant seeds only where the near pair is poorly supported.
    far_fg, far_bg, far_support = _layers(linear, prior, 2 * radius)
    fill = (1 - support) * far_support
    weight = (fill / np.maximum(support + fill, 1e-6))[..., None]
    fg += weight * (far_fg - fg)
    bg += weight * (far_bg - bg)
    support += fill
    axis = fg - bg
    energy = np.sum(axis * axis, axis=2)
    offset = linear - bg
    projection = np.maximum(np.sum(offset * axis, axis=2) / np.maximum(energy, 1e-6), 0)
    # A sunlit curl can be brighter than the neighbourhood foreground.
    # Test direction before bounding its coverage.
    alpha = np.minimum(projection, 1)
    error = np.sum((offset - projection[..., None] * axis) ** 2, axis=2)
    confidence = (
        support * _rise(energy, 0.001, 0.018) * (1 - _rise(error / (energy + 0.002), 0.02, 0.22))
    )
    return alpha, confidence


def continue_strands(rgb, alpha, limit):
    """Propagate support along short paths of similar sRGB colour.

    Each step attenuates confidence with distance and colour change. A
    pixel cannot receive more than its own semantic and optical evidence
    allows. Read only the preceding step, including at diagonal joins.
    """
    y, x = np.nonzero((alpha > 0) & (limit > alpha))
    if not y.size:
        return alpha
    steps = int(np.clip(round(max(alpha.shape) / 40), 4, 16))
    width = alpha.shape[1] + 2
    indices = (y + 1) * width + x + 1
    offsets = np.array([-width - 1, -width, -width + 1, -1, 1, width - 1, width, width + 1])
    neighbors = indices[:, None] + offsets
    colors = np.pad(rgb, ((1, 1), (1, 1), (0, 0))).reshape(-1, 3)
    change = np.max(np.abs(colors[neighbors] - colors[indices, None]), axis=2)
    # Allow small texture fluctuations, stop at distinct material edges.
    affinity = (1 - _rise(change, 0.03, 0.14)) * (1 - 0.25 / steps)
    coverage = np.pad(alpha, 1)
    flat = coverage.ravel()
    ceiling = limit[y, x]
    for _ in range(steps):
        proposal = np.max(affinity * flat[neighbors], axis=1)
        flat[indices] = np.maximum(flat[indices], np.minimum(ceiling, proposal))
    return coverage[1:-1, 1:-1].copy()


def estimate_foreground(linear, alpha, radius):
    """Regularized unmixing using I = a F + (1-a) B in linear light.

    Solve least squares with a local foreground prior at low alpha.
    Enforce feasible RGB for both layers. No inferred colour is written
    outside the transition, including windows without reliable seeds.
    """
    edge = (alpha > 0) & (alpha < 1)
    if not edge.any():
        return linear
    fg, bg, confidence = _layers(linear, alpha, radius)
    a = alpha[edge, None]
    image = linear[edge]
    regularizer = (0.2 * (1 - a)) ** 2
    estimate = (a * (image - (1 - a) * bg[edge]) + regularizer * fg[edge]) / (a * a + regularizer)
    safe = np.maximum(a, 1e-8)
    estimate = np.clip(estimate, np.maximum(0, 1 - (1 - image) / safe), np.minimum(1, image / safe))
    result = linear.copy()
    result[edge] = image + confidence[edge, None] * (estimate - image)
    return result
