"""Geometry-constrained classical facial and hair segmentation engine.

All output masks adhere to the canonical contract:
- Shape: ``(H, W)``
- Dtype: ``numpy.float32``
- Value range: ``[0.0, 1.0]``, soft-feathered via separable Gaussian blur.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.core.spatial_dsp import gaussian_blur, gaussian_kernel_1d
from dsp_facial_studio.vision.contracts import (
    FaceGeometry,
    SegmentationMasks,
    SegmentationProvider,
    mask_support_slices,
)


def _feather_mask(mask: np.ndarray, sigma: float) -> np.ndarray:
    """Filter a finite float32 mask with the reference Gaussian and reflect boundary.

    A full kernel-radius halo keeps reflected samples at artificial crop edges in the
    zero region. A crop edge coinciding with an image edge keeps the original reflection.
    """
    if sigma == 0:
        return gaussian_blur(mask, sigma)
    radius = gaussian_kernel_1d(sigma).size // 2
    bounds = mask_support_slices(mask, pad=radius)
    if bounds is None:
        return np.zeros(mask.shape, dtype=np.float32)
    roi = mask[bounds]
    if roi.shape == mask.shape:
        return gaussian_blur(mask, sigma)
    result = np.zeros(mask.shape, dtype=np.float32)
    result[bounds] = gaussian_blur(roi, sigma)
    return result


def _rasterize_polygon(
    shape: tuple[int, int],
    contour: np.ndarray,
    *,
    line_thickness: int = 0,
) -> np.ndarray:
    """Rasterize a closed polygon (or thick polyline when line_thickness > 0) to float32 [0, 1]."""
    height, width = shape
    canvas = np.zeros((height, width), dtype=np.uint8)
    pts = np.rint(contour).astype(np.int32)
    if line_thickness > 0:
        cv2.polylines(canvas, [pts], isClosed=False, color=255, thickness=line_thickness)
    else:
        cv2.fillPoly(canvas, [pts], color=255)
    return (canvas.astype(np.float32)) / np.float32(255.0)


def _roi_from_points(
    points: np.ndarray,
    height: int,
    width: int,
    *,
    pad_x: float = 0.0,
    pad_y: float = 0.0,
) -> tuple[int, int, int, int]:
    x1 = max(0, int(math.floor(float(points[:, 0].min()) - pad_x)))
    y1 = max(0, int(math.floor(float(points[:, 1].min()) - pad_y)))
    x2 = min(width, int(math.ceil(float(points[:, 0].max()) + pad_x)) + 1)
    y2 = min(height, int(math.ceil(float(points[:, 1].max()) + pad_y)) + 1)
    return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)


def _otsu_threshold_01(values: np.ndarray) -> float:
    """Compute Otsu threshold on 1D float values normalized in [0, 1]."""
    if values.size < 16:
        return 0.5
    u8 = np.clip(values * 255.0, 0.0, 255.0).astype(np.uint8)
    thr, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(thr) / 255.0


class ClassicalSegmentationProvider(SegmentationProvider):
    """ROI-bounded classical DSP + color/morphology/GrabCut facial segmentation."""

    name = "classical_dsp"
    is_ml = False

    def segment(self, img_rgb: np.ndarray, geometry: FaceGeometry) -> SegmentationMasks:
        return self._segment(img_rgb, geometry)

    def _segment(
        self,
        img_rgb: np.ndarray,
        geometry: FaceGeometry,
        *,
        hair_override: tuple[np.ndarray, float] | None = None,
    ) -> SegmentationMasks:
        validate_image(img_rgb, allow_gray=True, allow_rgb=True)
        height, width = img_rgb.shape[:2]
        if (height, width) != geometry.image_shape:
            raise ValueError(
                f"Image shape {(height, width)} does not match geometry {geometry.image_shape}."
            )

        if img_rgb.ndim == 2:
            rgb_f32 = np.repeat(img_rgb[:, :, np.newaxis], 3, axis=2).astype(np.float32)
        else:
            rgb_f32 = np.clip(img_rgb, 0.0, 1.0).astype(np.float32, copy=False)
        rgb_u8 = np.clip(rgb_f32 * 255.0, 0.0, 255.0).astype(np.uint8)

        iod = max(12.0, geometry.interocular_distance)
        warnings: list[str] = list(geometry.warnings)

        # 1. Face oval
        oval_raw = _rasterize_polygon((height, width), geometry.contours["face_oval"])
        oval_sigma = max(1.5, 0.035 * iod)
        face_oval = np.clip(_feather_mask(oval_raw, oval_sigma), 0.0, 1.0).astype(np.float32)

        # 2. Eyes
        eyes_raw = np.maximum(
            _rasterize_polygon((height, width), geometry.contours["left_eye"]),
            _rasterize_polygon((height, width), geometry.contours["right_eye"]),
        )
        eyes = np.clip(_feather_mask(eyes_raw, max(0.8, 0.015 * iod)), 0.0, 1.0).astype(np.float32)

        # 3. Eyebrows (thickened arch ribbon refined inside brow ROI)
        brow_thickness = max(3, int(round(0.08 * iod)))
        brows_raw = np.maximum(
            _rasterize_polygon(
                (height, width), geometry.contours["left_eyebrow"], line_thickness=brow_thickness
            ),
            _rasterize_polygon(
                (height, width), geometry.contours["right_eyebrow"], line_thickness=brow_thickness
            ),
        )
        eyebrows = np.clip(_feather_mask(brows_raw, max(1.0, 0.018 * iod)), 0.0, 1.0).astype(
            np.float32
        )

        # 4. Eyelids (upper eye crescents excluding eyes and eyebrows)
        eyelids = self._segment_eyelids((height, width), geometry, eyes, eyebrows, iod)

        # 5. Outer lips & inner mouth exclusion (strictly constrained inside mouth ROI)
        outer_lips, inner_mouth_excl = self._segment_lips_and_mouth(rgb_f32, geometry, iod)

        # 6. Adaptive skin mask inside face_oval, excluding eyes/brows/lips/mouth cavity
        skin = self._segment_skin(
            rgb_u8, geometry, face_oval, eyes, eyebrows, outer_lips, inner_mouth_excl, iod
        )

        # 7. Oriented cheek blush/contour masks restricted to skin & face_oval
        cheeks = self._segment_cheeks((height, width), geometry, skin, face_oval, iod)

        if hair_override is None:
            hair, hair_conf, hair_cov = self._segment_hair(rgb_u8, geometry, face_oval, skin, iod)
            if hair_conf < 0.25:
                warnings.append(
                    f"Low classical hair segmentation confidence ({hair_conf:.2f}); "
                    "hair color may blend with background or face is close to frame border."
                )
        else:
            hair, hair_conf = hair_override
            hair_cov = np.mean(hair > 0.5)

        metadata = {
            "provider_name": self.name,
            "hair_confidence": float(hair_conf),
            "hair_coverage_ratio": float(hair_cov),
            "skin_coverage_ratio": float(np.mean(skin > 0.5)),
            "lip_coverage_ratio": float(np.mean(outer_lips > 0.5)),
            "warnings": tuple(warnings),
        }

        return SegmentationMasks(
            image_shape=(height, width),
            face_oval=face_oval,
            skin=skin,
            outer_lips=outer_lips,
            inner_mouth_exclusion=inner_mouth_excl,
            eyes=eyes,
            eyelids=eyelids,
            eyebrows=eyebrows,
            cheeks=cheeks,
            hair=hair,
            metadata=metadata,
        )

    @staticmethod
    def _segment_eyelids(
        shape: tuple[int, int],
        geometry: FaceGeometry,
        eyes: np.ndarray,
        eyebrows: np.ndarray,
        iod: float,
    ) -> np.ndarray:
        height, width = shape
        raw = np.zeros((height, width), dtype=np.float32)
        rad = math.radians(geometry.roll_angle_deg)
        # Upward vector in image coordinates (perpendicular to eye line)
        up_x = math.sin(rad)
        up_y = -math.cos(rad)
        shift = 0.09 * iod

        for eye_key in ("left_eye", "right_eye"):
            pts = geometry.contours[eye_key].copy()
            # Expand slightly and shift upward toward crease
            center = pts.mean(axis=0)
            expanded = center + (pts - center) * np.array([1.22, 1.55], dtype=np.float32)
            expanded[:, 0] += shift * up_x
            expanded[:, 1] += shift * up_y
            poly = _rasterize_polygon((height, width), expanded)
            raw = np.maximum(raw, poly)

        # Exclude eyeball opening and eyebrow arch (re-applied after feathering to prevent bleed)
        exclusion = np.clip(np.maximum(eyes, eyebrows), 0.0, 1.0)
        crescent = np.clip(raw * (1.0 - exclusion), 0.0, 1.0)
        feathered = np.clip(_feather_mask(crescent, max(1.0, 0.02 * iod)), 0.0, 1.0)
        return np.clip(feathered * (1.0 - exclusion), 0.0, 1.0).astype(np.float32)

    def segment_lips(
        self, img_rgb: np.ndarray, geometry: FaceGeometry
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run the accepted lip and mouth branch without computing other regions."""
        validate_image(img_rgb, allow_gray=False, require_unit_range=True)
        if img_rgb.dtype != np.float32 or img_rgb.shape[:2] != geometry.image_shape:
            raise ValueError("Lip analysis requires RGB float32 matching the geometry.")
        return self._segment_lips_and_mouth(
            img_rgb, geometry, max(12.0, geometry.interocular_distance)
        )

    @staticmethod
    def _segment_lips_and_mouth(
        rgb_f32: np.ndarray,
        geometry: FaceGeometry,
        iod: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        height, width = rgb_f32.shape[:2]
        outer_pts = geometry.contours["outer_lips"]
        inner_pts = geometry.contours["inner_lips"]

        pad = max(6.0, 0.14 * iod)
        x1, y1, x2, y2 = _roi_from_points(outer_pts, height, width, pad_x=pad, pad_y=pad)
        roi_w, roi_h = x2 - x1, y2 - y1

        local_outer = outer_pts - np.array([x1, y1], dtype=np.float32)
        local_inner = inner_pts - np.array([x1, y1], dtype=np.float32)

        poly_outer = _rasterize_polygon((roi_h, roi_w), local_outer)
        poly_inner = _rasterize_polygon((roi_h, roi_w), local_inner)

        # Distance prior centered cleanly on outer_lips contour (blocks chin leakage)
        dist_in = cv2.distanceTransform((poly_outer > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
        dist_out = cv2.distanceTransform((poly_outer <= 0.5).astype(np.uint8), cv2.DIST_L2, 3)
        signed_dist = dist_in - dist_out
        prior_scale = max(2.0, 0.06 * iod)
        lip_prior = 1.0 / (1.0 + np.exp(-signed_dist / prior_scale))

        roi_f = rgb_f32[y1:y2, x1:x2]
        roi_u8 = np.clip(roi_f * 255.0, 0.0, 255.0).astype(np.uint8)
        lab = cv2.cvtColor(roi_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        hsv = cv2.cvtColor(roi_u8, cv2.COLOR_RGB2HSV).astype(np.float32)

        l_star = lab[:, :, 0] / 255.0
        a_star = lab[:, :, 1] / 255.0  # > 0.5 indicates redness
        sat = hsv[:, :, 1] / 255.0
        r_ch, g_ch = roi_f[:, :, 0], roi_f[:, :, 1]
        red_ratio = (r_ch - g_ch) / (r_ch + g_ch + 1e-4)

        # Estimate local perioral skin baseline from outer rim of mouth ROI
        rim_mask = (poly_outer < 0.1) & (lip_prior < 0.35)
        if int(np.sum(rim_mask)) >= 12:
            base_a = float(np.median(a_star[rim_mask]))
            base_r = float(np.median(red_ratio[rim_mask]))
        else:
            base_a = 0.52
            base_r = 0.05

        chroma_lift = np.clip((a_star - base_a) * 4.0, 0.0, 1.0)
        red_lift = np.clip((red_ratio - base_r) * 3.5, 0.0, 1.0)
        sat_lift = np.clip(sat * 1.2, 0.0, 1.0)
        color_score = 0.50 * chroma_lift + 0.35 * red_lift + 0.15 * sat_lift

        # Combine geometric polygon prior with color evidence so dense contours stay crisp
        # while classical fallback boxes refine tightly to true lip boundaries
        if not geometry.is_estimated:
            combined = 0.72 * poly_outer + 0.28 * (color_score * (lip_prior > 0.20))
            lip_bin = combined > 0.48
        else:
            weighted = lip_prior * (0.45 + 0.55 * color_score)
            inside = weighted[lip_prior > 0.25]
            thr = max(0.32, min(0.68, _otsu_threshold_01(inside))) if inside.size > 0 else 0.45
            lip_bin = (weighted > thr) & (lip_prior > 0.22)

            # Fallback to soft geometric contour if adaptive color failed completely
            if float(np.sum(lip_bin)) < 0.25 * float(np.sum(poly_outer > 0.5)):
                lip_bin = poly_outer > 0.5

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        lip_u8 = cv2.morphologyEx(lip_bin.astype(np.uint8), cv2.MORPH_OPEN, k_open)
        lip_u8 = cv2.morphologyEx(lip_u8, cv2.MORPH_CLOSE, k_open)

        # Keep components overlapping core lip region (avoid isolated stray speckles)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(lip_u8)
        if num_labels > 1:
            core = poly_outer > 0.5
            overlapping = set(np.unique(labels[core & (labels > 0)]).tolist())
            max_area = max(stats[1:, cv2.CC_STAT_AREA])
            keep = np.zeros_like(lip_u8, dtype=bool)
            for lbl in overlapping:
                if stats[lbl, cv2.CC_STAT_AREA] >= 0.15 * max_area:
                    keep |= labels == lbl
            lip_u8 = keep.astype(np.uint8)

        # Inner mouth exclusion: dark oral cavity or bright low-saturation teeth inside inner_lips
        inner_region = poly_inner > 0.5
        if np.any(inner_region):
            # Dark cavity or low-saturation teeth relative to lip brightness
            med_lip_l = float(np.median(l_star[lip_u8 > 0])) if np.any(lip_u8 > 0) else 0.45
            med_lip_a = float(np.median(a_star[lip_u8 > 0])) if np.any(lip_u8 > 0) else 0.56
            is_cavity = l_star < max(0.18, 0.58 * med_lip_l)
            is_teeth = (l_star > min(0.88, med_lip_l + 0.12)) & (a_star < med_lip_a - 0.03)
            excl_bin = inner_region & (is_cavity | is_teeth)
            if not geometry.is_estimated:
                # For dense detected inner_lips, exclude interior mouth opening cleanly
                excl_bin = inner_region
            excl_roi = np.clip(
                gaussian_blur(excl_bin.astype(np.float32), max(0.8, 0.015 * iod)), 0.0, 1.0
            )
        else:
            excl_roi = np.zeros((roi_h, roi_w), dtype=np.float32)

        lip_soft = np.clip(
            gaussian_blur(lip_u8.astype(np.float32), max(0.9, 0.018 * iod)), 0.0, 1.0
        )
        lip_soft = np.clip(lip_soft * (1.0 - excl_roi), 0.0, 1.0)

        outer_lips_full = np.zeros((height, width), dtype=np.float32)
        inner_excl_full = np.zeros((height, width), dtype=np.float32)
        outer_lips_full[y1:y2, x1:x2] = lip_soft
        inner_excl_full[y1:y2, x1:x2] = excl_roi
        return outer_lips_full, inner_excl_full

    @staticmethod
    def _segment_skin(
        rgb_u8: np.ndarray,
        geometry: FaceGeometry,
        face_oval: np.ndarray,
        eyes: np.ndarray,
        eyebrows: np.ndarray,
        outer_lips: np.ndarray,
        inner_mouth_excl: np.ndarray,
        iod: float,
    ) -> np.ndarray:
        height, width = rgb_u8.shape[:2]
        x1, y1, x2, y2 = _roi_from_points(
            geometry.contours["face_oval"], height, width, pad_x=4.0, pad_y=4.0
        )
        roi_u8 = rgb_u8[y1:y2, x1:x2]
        oval_roi = face_oval[y1:y2, x1:x2]
        exclusions_roi = np.clip(
            np.maximum.reduce(
                [
                    eyes[y1:y2, x1:x2],
                    eyebrows[y1:y2, x1:x2],
                    outer_lips[y1:y2, x1:x2],
                    inner_mouth_excl[y1:y2, x1:x2],
                ]
            ),
            0.0,
            1.0,
        )

        # Sample reliable skin pixels from inner cheek + nose bridge regions
        seed_mask = np.zeros((y2 - y1, x2 - x1), dtype=bool)
        for region_key in ("left_cheek_region", "right_cheek_region"):
            local_pts = geometry.contours[region_key] - np.array([x1, y1], dtype=np.float32)
            seed_mask |= _rasterize_polygon((y2 - y1, x2 - x1), local_pts) > 0.5
        seed_mask &= (oval_roi > 0.5) & (exclusions_roi < 0.25)

        lab = cv2.cvtColor(roi_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        ycc = cv2.cvtColor(roi_u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
        # Features: a*, b* in Lab, Cr, Cb in YCrCb
        feat = np.stack([lab[:, :, 1], lab[:, :, 2], ycc[:, :, 1], ycc[:, :, 2]], axis=-1)

        if int(np.sum(seed_mask)) >= 20:
            samples = feat[seed_mask]
            med = np.median(samples, axis=0)
            mad = np.median(np.abs(samples - med), axis=0) * 1.4826
            scale = np.maximum(mad, np.array([7.0, 7.0, 8.0, 8.0], dtype=np.float32))
            z_dist = np.sqrt(np.mean(((feat - med) / scale) ** 2, axis=-1))
            adaptive_score = np.exp(-0.5 * (z_dist / 2.6) ** 2).astype(np.float32)
        else:
            adaptive_score = np.ones((y2 - y1, x2 - x1), dtype=np.float32)

        # Broad inclusive physical YCbCr skin support (handles diverse skin tones)
        cr = ycc[:, :, 1]
        cb = ycc[:, :, 2]
        broad_skin = ((cb >= 72.0) & (cb <= 135.0) & (cr >= 128.0) & (cr <= 182.0)).astype(
            np.float32
        )
        skin_roi = oval_roi * np.clip(0.70 * adaptive_score + 0.30 * broad_skin, 0.0, 1.0)
        skin_roi = np.clip(gaussian_blur(skin_roi, max(1.0, 0.02 * iod)), 0.0, 1.0) * (
            1.0 - exclusions_roi
        )

        skin_full = np.zeros((height, width), dtype=np.float32)
        skin_full[y1:y2, x1:x2] = np.clip(skin_roi, 0.0, 1.0)
        return skin_full

    @staticmethod
    def _segment_cheeks(
        shape: tuple[int, int],
        geometry: FaceGeometry,
        skin: np.ndarray,
        face_oval: np.ndarray,
        iod: float,
    ) -> np.ndarray:
        height, width = shape
        cheeks = np.zeros((height, width), dtype=np.float32)
        rad = math.radians(geometry.roll_angle_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        sig_x = max(4.0, 0.25 * iod)
        sig_y = max(3.5, 0.19 * iod)

        for key in ("left_cheek", "right_cheek"):
            cx, cy = geometry.landmarks[key]
            x1 = max(0, int(math.floor(cx - 2.8 * sig_x)))
            x2 = min(width, int(math.ceil(cx + 2.8 * sig_x)) + 1)
            y1 = max(0, int(math.floor(cy - 2.8 * sig_x)))
            y2 = min(height, int(math.ceil(cy + 2.8 * sig_x)) + 1)
            if x2 <= x1 or y2 <= y1:
                continue
            yy, xx = np.mgrid[y1:y2, x1:x2].astype(np.float32)
            dx = xx - np.float32(cx)
            dy = yy - np.float32(cy)
            rx = dx * cos_a + dy * sin_a
            ry = -dx * sin_a + dy * cos_a
            gauss = np.exp(-0.5 * ((rx / sig_x) ** 2 + (ry / sig_y) ** 2)).astype(np.float32)
            cheeks[y1:y2, x1:x2] = np.maximum(cheeks[y1:y2, x1:x2], gauss)

        return np.clip(cheeks * skin * face_oval, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _segment_hair(
        rgb_u8: np.ndarray,
        geometry: FaceGeometry,
        face_oval: np.ndarray,
        skin: np.ndarray,
        iod: float,
    ) -> tuple[np.ndarray, float, float]:
        height, width = rgb_u8.shape[:2]
        fx, fy, fw, fh = geometry.bbox

        # Head-expanded ROI encompassing crown, left/right temples, and shoulder-length hair
        rx1 = max(0, int(math.floor(fx - 0.65 * fw)))
        rx2 = min(width, int(math.ceil(fx + 1.65 * fw)))
        ry1 = max(0, int(math.floor(fy - 0.60 * fh)))
        ry2 = min(height, int(math.ceil(fy + 1.55 * fh)))
        roi_w, roi_h = rx2 - rx1, ry2 - ry1
        if roi_w < 16 or roi_h < 16:
            return np.zeros((height, width), dtype=np.float32), 0.0, 0.0

        roi_u8 = rgb_u8[ry1:ry2, rx1:rx2]
        oval_roi = face_oval[ry1:ry2, rx1:rx2]
        skin_roi = skin[ry1:ry2, rx1:rx2]

        # Corner background color estimation from outer image top corners
        corner_sz = max(8, int(round(0.06 * min(height, width))))
        tl = rgb_u8[:corner_sz, :corner_sz].reshape(-1, 3)
        tr = rgb_u8[:corner_sz, width - corner_sz :].reshape(-1, 3)
        bg_samples_rgb = np.vstack([tl, tr])
        bg_lab_samples = (
            cv2.cvtColor(bg_samples_rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB)
            .reshape(-1, 3)
            .astype(np.float32)
        )
        bg_med = np.median(bg_lab_samples, axis=0)
        bg_scale = np.maximum(np.std(bg_lab_samples, axis=0), np.array([10.0, 5.0, 5.0]))

        roi_lab = cv2.cvtColor(roi_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        bg_dist = np.sqrt(np.mean(((roi_lab - bg_med) / bg_scale) ** 2, axis=-1))
        bg_like = bg_dist < 1.6

        # Multi-seed geometric sampling: crown + left temple + right temple (avoiding oval & bg)
        fh_x, fh_y = geometry.landmarks["forehead"]
        le_x, le_y = geometry.landmarks["left_eye_center"]
        re_x, re_y = geometry.landmarks["right_eye_center"]

        seed_boxes = [
            # Crown above forehead
            (fh_x - 0.35 * iod, fh_y - 0.55 * iod, fh_x + 0.35 * iod, fh_y - 0.12 * iod),
            # Left temple beside head
            (le_x - 0.95 * iod, le_y - 0.55 * iod, le_x - 0.55 * iod, le_y + 0.35 * iod),
            # Right temple beside head
            (re_x + 0.55 * iod, re_y - 0.55 * iod, re_x + 0.95 * iod, re_y + 0.35 * iod),
        ]

        seed_mask = np.zeros((roi_h, roi_w), dtype=bool)
        for sx1, sy1, sx2, sy2 in seed_boxes:
            lx1 = max(0, int(round(sx1)) - rx1)
            ly1 = max(0, int(round(sy1)) - ry1)
            lx2 = min(roi_w, int(round(sx2)) - rx1)
            ly2 = min(roi_h, int(round(sy2)) - ry1)
            if lx2 > lx1 and ly2 > ly1:
                seed_mask[ly1:ly2, lx1:lx2] = True

        # Exclude face interior and clear background from candidate seeds
        seed_mask &= (oval_roi < 0.25) & (~bg_like)
        if int(np.sum(seed_mask)) < 25:
            return np.zeros((height, width), dtype=np.float32), 0.05, 0.0

        seed_lab = roi_lab[seed_mask]
        hair_med = np.median(seed_lab, axis=0)
        hair_scale = np.maximum(np.std(seed_lab, axis=0), np.array([14.0, 6.0, 6.0]))

        # Confidence measures color separability between hair seeds and background/face skin
        bg_sep = float(np.linalg.norm((hair_med - bg_med) / bg_scale))
        face_pixels = roi_lab[oval_roi > 0.6]
        skin_sep = (
            float(np.linalg.norm((hair_med - np.median(face_pixels, axis=0)) / hair_scale))
            if len(face_pixels) > 20
            else 1.5
        )
        hair_dist = np.sqrt(np.mean(((roi_lab - hair_med) / hair_scale) ** 2, axis=-1))

        # Run GrabCut at compact resolution (224 px longest side).
        gc_scale = min(1.0, 224.0 / float(max(roi_w, roi_h)))
        gc_w = max(32, int(round(roi_w * gc_scale)))
        gc_h = max(32, int(round(roi_h * gc_scale)))
        gc_bgr = cv2.resize(roi_u8[:, :, ::-1], (gc_w, gc_h), interpolation=cv2.INTER_AREA)

        oval_gc = cv2.resize(oval_roi, (gc_w, gc_h), interpolation=cv2.INTER_LINEAR)
        seed_gc = (
            cv2.resize(seed_mask.astype(np.uint8), (gc_w, gc_h), interpolation=cv2.INTER_NEAREST)
            > 0
        )
        bg_gc = (
            cv2.resize(bg_like.astype(np.uint8), (gc_w, gc_h), interpolation=cv2.INTER_NEAREST) > 0
        )
        hdist_gc = cv2.resize(hair_dist, (gc_w, gc_h), interpolation=cv2.INTER_LINEAR)

        gc_mask = np.full((gc_h, gc_w), cv2.GC_PR_BGD, dtype=np.uint8)
        # Probable foreground where color matches multi-seed hair model & outside face oval
        gc_mask[(hdist_gc < 1.85) & (oval_gc < 0.5) & (~bg_gc)] = cv2.GC_PR_FGD
        # Definite background: face interior + outer background corners
        gc_mask[oval_gc > 0.65] = cv2.GC_BGD
        gc_mask[bg_gc & (hdist_gc > 1.2)] = cv2.GC_BGD
        # Definite foreground: strongest seed points
        gc_mask[seed_gc & (hdist_gc < 1.2)] = cv2.GC_FGD

        has_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
        has_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))
        if has_fg and has_bg:
            bgd_model = np.zeros((1, 65), dtype=np.float64)
            fgd_model = np.zeros((1, 65), dtype=np.float64)
            try:
                cv2.grabCut(gc_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
                fg_bin = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.float32)
            except cv2.error:
                fg_bin = (hdist_gc < 1.65).astype(np.float32)
        else:
            fg_bin = (hdist_gc < 1.65).astype(np.float32)

        fg_roi = cv2.resize(fg_bin, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
        fg_roi = np.clip(gaussian_blur(fg_roi, max(1.2, 0.02 * iod)), 0.0, 1.0)
        fg_roi *= 1.0 - 0.90 * np.maximum(skin_roi, oval_roi * 0.85)

        hair_full = np.zeros((height, width), dtype=np.float32)
        hair_full[ry1:ry2, rx1:rx2] = np.clip(fg_roi, 0.0, 1.0)

        cov_ratio = float(np.mean(hair_full > 0.5))
        # Separability-based confidence in [0, 1] (independent of bilateral symmetry)
        conf = float(
            min(
                1.0,
                0.35 * min(bg_sep / 2.5, 1.0)
                + 0.35 * min(skin_sep / 2.0, 1.0)
                + (0.30 if cov_ratio > 0.01 else 0.0),
            )
        )
        return hair_full, conf, cov_ratio
