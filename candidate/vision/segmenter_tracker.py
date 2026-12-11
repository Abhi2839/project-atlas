"""
Level 3 — High-FPS Local OpenCV Segmentation, Mask Cleaning & Spatial Geometry Engine.

Uses classic, explainable OpenCV primitives:
- Working-resolution scaling for sustained >= 15 FPS on CPU
- Foreground vs. background-ring HSV histogram backprojection (`cv2.calcBackProject`)
  combined with CIE Lab color-distance likelihood (handles both colored and neutral objects)
- Velocity-predicted search ROI propagation across frames without blocking on VLM calls
- Morphological denoising (`MORPH_OPEN` + `MORPH_CLOSE`) and connected-component
  selection (`cv2.connectedComponentsWithStats`)
- Exact spatial geometry computed directly from the binary mask (`cv2.moments`,
  `cv2.boundingRect`, `cv2.minAreaRect`, central-moment principal-axis angle)
- Temporal teleport rejection and clean `TRACKING -> REACQUIRING -> LOST` handling
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from grounder import GroundingResult


def extract_mask_geometry(binary_mask: np.ndarray) -> Dict[str, Any]:
    """
    Compute exact spatial geometry directly from a single-channel binary mask (0 / 255).
    Returns centroid (px & normalized), tight AABB [x, y, w, h], oriented box points,
    principal-axis orientation (deg in [-90, 90]), area_px, and area_pct.
    """
    h, w = binary_mask.shape[:2]
    mask_u8 = (binary_mask > 0).astype(np.uint8) * 255
    m = cv2.moments(mask_u8, binaryImage=True)
    area_px = int(round(m["m00"]))

    if area_px <= 0:
        return {
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "obb_points": None,
            "orientation_deg": None,
        }

    cx = float(m["m10"] / m["m00"])
    cy = float(m["m01"] / m["m00"])
    bx, by, bw, bh = cv2.boundingRect(mask_u8)

    # Central 2nd-order moments -> principal-axis orientation angle
    mu20 = float(m["mu20"])
    mu02 = float(m["mu02"])
    mu11 = float(m["mu11"])
    angle_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    orientation_deg = math.degrees(angle_rad)

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obb_points: Optional[List[List[float]]] = None
    if contours:
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        box = cv2.boxPoints(rect)
        obb_points = [[float(pt[0]), float(pt[1])] for pt in box]

    return {
        "area_px": area_px,
        "area_pct": round(100.0 * area_px / float(h * w), 4),
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / float(w), 5), round(cy / float(h), 5)],
        "bbox": [int(bx), int(by), int(bw), int(bh)],
        "obb_points": obb_points,
        "orientation_deg": round(orientation_deg, 2),
    }


@dataclass
class AppearanceModel:
    """Foreground & local-background appearance signature learned from a VLM ROI."""

    hsv_hist: np.ndarray
    use_hue_sat: bool
    fg_lab_mean: np.ndarray
    fg_lab_std: np.ndarray
    bg_lab_mean: np.ndarray
    bg_lab_std: np.ndarray
    expected_area_px: float
    last_bbox_work: Tuple[int, int, int, int]  # (x, y, w, h) in working resolution


class SegmenterTracker:
    """
    Fast per-frame OpenCV segmenter and tracker driven by asynchronous VLM updates.
    """

    def __init__(
        self,
        work_max_dim: int = 640,
        min_area_frac: float = 0.0008,
        max_misses_before_lost: int = 3,
        max_jump_frac: float = 0.25,
    ) -> None:
        self.work_max_dim = int(work_max_dim)
        self.min_area_frac = float(min_area_frac)
        self.max_misses_before_lost = int(max_misses_before_lost)
        self.max_jump_frac = float(max_jump_frac)

        self.status: str = "REACQUIRING"  # TRACKING | REACQUIRING | LOST
        self._model: Optional[AppearanceModel] = None
        self._last_centroid_work: Optional[Tuple[float, float]] = None
        self._velocity_work: Tuple[float, float] = (0.0, 0.0)
        self._last_area_work: float = 0.0
        self._last_bbox_work: Optional[Tuple[int, int, int, int]] = None
        self._last_timestamp_ms: Optional[float] = None
        self._miss_streak: int = 0
        self._last_vlm_ts_ms: Optional[float] = None
        self._just_grounded: bool = False

        self._morph_open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._morph_close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def _to_work_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, float(self.work_max_dim) / float(max(h, w)))
        if scale >= 0.999:
            return frame_bgr, 1.0
        nw = max(32, int(round(w * scale)))
        nh = max(32, int(round(h * scale)))
        return cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR), scale

    def update_grounding(self, frame_bgr: np.ndarray, grounding: GroundingResult) -> None:
        """Consume a completed VLM grounding result to initialize or refresh appearance."""
        self._last_vlm_ts_ms = grounding.timestamp_ms
        if not grounding.found or grounding.bbox_norm is None:
            self._miss_streak += 1
            if self._miss_streak >= 2:
                self.status = "LOST"
                self._last_centroid_work = None
                self._velocity_work = (0.0, 0.0)
                self._last_bbox_work = None
            return

        work_bgr, _ = self._to_work_frame(frame_bgr)
        wh, ww = work_bgr.shape[:2]
        x1 = max(0, min(ww - 2, int(round(grounding.bbox_norm[0] * ww))))
        y1 = max(0, min(wh - 2, int(round(grounding.bbox_norm[1] * wh))))
        x2 = max(x1 + 2, min(ww, int(round(grounding.bbox_norm[2] * ww))))
        y2 = max(y1 + 2, min(wh, int(round(grounding.bbox_norm[3] * wh))))
        bw, bh = x2 - x1, y2 - y1

        # Inner core (60% central box) estimates foreground color/histogram cleanly
        ix1 = x1 + int(0.20 * bw)
        iy1 = y1 + int(0.20 * bh)
        ix2 = max(ix1 + 2, x2 - int(0.20 * bw))
        iy2 = max(iy1 + 2, y2 - int(0.20 * bh))

        # Outer border ring estimates local background contrast
        pad_x = max(8, int(0.45 * bw))
        pad_y = max(8, int(0.45 * bh))
        ox1, oy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        ox2, oy2 = min(ww, x2 + pad_x), min(wh, y2 + pad_y)

        # Crop padded outer ring first so HSV/Lab conversion runs only on the local patch
        patch_bgr = work_bgr[oy1:oy2, ox1:ox2]
        hsv_patch = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        lab_patch = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)

        ly1, ly2 = iy1 - oy1, iy2 - oy1
        lx1, lx2 = ix1 - ox1, ix2 - ox1
        core_hsv = hsv_patch[ly1:ly2, lx1:lx2]
        core_lab = lab_patch[ly1:ly2, lx1:lx2].reshape(-1, 3)

        ring_mask = np.full((oy2 - oy1, ox2 - ox1), 255, dtype=np.uint8)
        ring_mask[(y1 - oy1) : (y2 - oy1), (x1 - ox1) : (x2 - ox1)] = 0
        bg_pixels = lab_patch[ring_mask > 0]
        if len(bg_pixels) < 16:
            bg_pixels = lab_patch.reshape(-1, 3)

        # 2D Hue-Saturation histogram (only reliable if foreground has color saturation)
        fg_hist = cv2.calcHist([core_hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        bg_hist = cv2.calcHist([hsv_patch], [0, 1], ring_mask, [24, 16], [0, 180, 0, 256])
        fg_norm = fg_hist / max(1.0, float(fg_hist.sum()))
        bg_norm = bg_hist / max(1.0, float(bg_hist.sum()))
        ratio_hist = np.clip(fg_norm - 0.65 * bg_norm, 0.0, None)
        cv2.normalize(ratio_hist, ratio_hist, 0, 255, cv2.NORM_MINMAX)

        mean_sat = float(np.mean(core_hsv[:, :, 1]))
        use_hue_sat = mean_sat > 35.0 and float(ratio_hist.max()) > 1e-3

        self._model = AppearanceModel(
            hsv_hist=ratio_hist.astype(np.float32),
            use_hue_sat=use_hue_sat,
            fg_lab_mean=np.mean(core_lab, axis=0),
            fg_lab_std=np.maximum(np.std(core_lab, axis=0), 10.0),
            bg_lab_mean=np.mean(bg_pixels, axis=0),
            bg_lab_std=np.maximum(np.std(bg_pixels, axis=0), 12.0),
            expected_area_px=max(float(bw * bh) * 0.55, 60.0),
            last_bbox_work=(x1, y1, bw, bh),
        )
        self._last_bbox_work = (x1, y1, bw, bh)
        self._last_centroid_work = (x1 + bw * 0.5, y1 + bh * 0.5)
        if self._last_area_work <= 0:
            self._last_area_work = self._model.expected_area_px
        self._miss_streak = 0
        self._just_grounded = True
        if self.status == "LOST":
            self.status = "REACQUIRING"

    def _compute_search_roi(self, wh: int, ww: int, dt_s: float) -> Tuple[int, int, int, int]:
        if self._last_bbox_work is None:
            return (0, 0, ww, wh)
        bx, by, bw, bh = self._last_bbox_work
        cx = (self._last_centroid_work[0] if self._last_centroid_work else bx + bw * 0.5)
        cy = (self._last_centroid_work[1] if self._last_centroid_work else by + bh * 0.5)

        if self.status == "TRACKING" and 0.0 < dt_s < 0.25:
            cx += self._velocity_work[0] * dt_s * 0.6
            cy += self._velocity_work[1] * dt_s * 0.6

        # Expand ROI around predicted object size for fast local segmentation
        expand = 2.1 if self.status == "TRACKING" else 3.2
        half_w = max(48, int(round(bw * expand * 0.5)))
        half_h = max(48, int(round(bh * expand * 0.5)))
        rx1 = max(0, int(round(cx)) - half_w)
        ry1 = max(0, int(round(cy)) - half_h)
        rx2 = min(ww, int(round(cx)) + half_w)
        ry2 = min(wh, int(round(cy)) + half_h)
        if rx2 - rx1 < 16 or ry2 - ry1 < 16:
            return (0, 0, ww, wh)
        return (rx1, ry1, rx2, ry2)

    def _segment_roi(self, roi_bgr: np.ndarray, model: AppearanceModel) -> np.ndarray:
        """Compute cleaned binary mask inside ROI via Lab FG/BG likelihood + HSV backprojection."""
        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)

        # Normalized squared Euclidean distance in CIE Lab space to FG vs BG signatures
        fg_diff = (roi_lab - model.fg_lab_mean) / model.fg_lab_std
        bg_diff = (roi_lab - model.bg_lab_mean) / model.bg_lab_std
        fg_dist2 = np.sum(fg_diff * fg_diff, axis=2)
        bg_dist2 = np.sum(bg_diff * bg_diff, axis=2)

        # Foreground pixels must be reasonably close to FG signature AND closer to FG than BG
        lab_fg = (fg_dist2 < 11.5) & (fg_dist2 < bg_dist2 * 0.92)
        prob_map = np.clip(1.0 - fg_dist2 / 14.0, 0.0, 1.0) * lab_fg.astype(np.float32)

        if model.use_hue_sat:
            roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
            bp = cv2.calcBackProject([roi_hsv], [0, 1], model.hsv_hist, [0, 180, 0, 256], 1.0)
            bp_blur = cv2.GaussianBlur(bp.astype(np.float32) / 255.0, (5, 5), 0)
            combined = 0.55 * bp_blur + 0.45 * prob_map
            raw_mask = ((combined >= 0.28) & (fg_dist2 < 14.0)).astype(np.uint8) * 255
        else:
            raw_mask = ((prob_map >= 0.22) & lab_fg).astype(np.uint8) * 255

        cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, self._morph_open_k)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, self._morph_close_k)
        return cleaned

    def _select_best_component(
        self,
        roi_mask: np.ndarray,
        rx1: int,
        ry1: int,
        wh: int,
        ww: int,
        min_area_px: int,
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[float, float]], int, Optional[Tuple[int, int, int, int]]]:
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(roi_mask, connectivity=8)
        if num_labels <= 1:
            return None, None, 0, None

        diag = math.hypot(ww, wh)
        best_idx = -1
        best_score = -1.0
        prev_c = self._last_centroid_work

        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area_px:
                continue

            cx = float(centroids[idx][0]) + rx1
            cy = float(centroids[idx][1]) + ry1

            # Reject abrupt area explosions/collapses unless just re-grounded
            if not self._just_grounded and self.status == "TRACKING" and self._last_area_work > 0:
                ratio = float(area) / self._last_area_work
                if ratio > 3.5 or ratio < 0.22:
                    continue

            # Reject impossible single-frame mask teleports
            if not self._just_grounded and self.status == "TRACKING" and prev_c is not None:
                dist = math.hypot(cx - prev_c[0], cy - prev_c[1])
                if dist > self.max_jump_frac * diag:
                    continue
                prox_score = max(0.1, 1.0 - dist / (0.35 * diag))
            else:
                prox_score = 1.0

            area_ref = self._last_area_work if self._last_area_work > 0 else (
                self._model.expected_area_px if self._model else float(area)
            )
            area_match = min(float(area), area_ref) / max(float(area), area_ref, 1.0)
            score = float(area) * (0.4 + 0.6 * prox_score) * (0.3 + 0.7 * area_match)
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx < 0:
            return None, None, 0, None

        comp_roi = (labels == best_idx).astype(np.uint8) * 255
        full_mask = np.zeros((wh, ww), dtype=np.uint8)
        full_mask[ry1 : ry1 + roi_mask.shape[0], rx1 : rx1 + roi_mask.shape[1]] = comp_roi

        bx = int(stats[best_idx, cv2.CC_STAT_LEFT]) + rx1
        by = int(stats[best_idx, cv2.CC_STAT_TOP]) + ry1
        bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[best_idx, cv2.CC_STAT_AREA])
        cx = float(centroids[best_idx][0]) + rx1
        cy = float(centroids[best_idx][1]) + ry1
        return full_mask, (cx, cy), area, (bx, by, bw, bh)

    def step(self, frame_bgr: np.ndarray, timestamp_ms: float) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Process one frame in working resolution, propagate & clean the binary mask,
        update tracking state, and return (full_res_binary_mask, metrics_dict).
        """
        orig_h, orig_w = frame_bgr.shape[:2]
        work_bgr, scale = self._to_work_frame(frame_bgr)
        wh, ww = work_bgr.shape[:2]
        min_area_px = max(36, int(self.min_area_frac * wh * ww))

        dt_s = 0.0
        if self._last_timestamp_ms is not None and timestamp_ms > self._last_timestamp_ms:
            dt_s = (timestamp_ms - self._last_timestamp_ms) / 1000.0
        self._last_timestamp_ms = float(timestamp_ms)

        vlm_age_ms = (
            round(float(timestamp_ms - self._last_vlm_ts_ms), 2)
            if self._last_vlm_ts_ms is not None
            else None
        )

        if self._model is None:
            empty = np.zeros((orig_h, orig_w), dtype=np.uint8)
            geom = extract_mask_geometry(empty)
            geom.update({"status": self.status, "velocity_px_s": [0.0, 0.0], "vlm_sync_age_ms": vlm_age_ms})
            return empty, geom

        # Search locally around predicted ROI (or fresh VLM bbox when just grounded)
        if self.status == "TRACKING" or self._just_grounded:
            if self._just_grounded and self._last_bbox_work is not None:
                bx, by, bw, bh = self._last_bbox_work
                pad_x = max(16, int(round(bw * 0.25)))
                pad_y = max(16, int(round(bh * 0.25)))
                rx1, ry1 = max(0, bx - pad_x), max(0, by - pad_y)
                rx2, ry2 = min(ww, bx + bw + pad_x), min(wh, by + bh + pad_y)
            else:
                rx1, ry1, rx2, ry2 = self._compute_search_roi(wh, ww, dt_s)
            roi_mask = self._segment_roi(work_bgr[ry1:ry2, rx1:rx2], self._model)
            work_mask, centroid_w, area_w, bbox_w = self._select_best_component(
                roi_mask, rx1, ry1, wh, ww, min_area_px
            )
        else:
            work_mask = None
            centroid_w = None
            area_w = 0
            bbox_w = None

        # Coarse 0.5x full-frame scan when LOST/REACQUIRING or local ROI missed
        if work_mask is None:
            cw, ch = max(32, ww // 2), max(32, wh // 2)
            coarse_bgr = cv2.resize(work_bgr, (cw, ch), interpolation=cv2.INTER_AREA)
            coarse_mask = self._segment_roi(coarse_bgr, self._model)
            _, c_cent, c_area, c_bbox = self._select_best_component(
                coarse_mask, 0, 0, ch, cw, max(12, min_area_px // 4)
            )
            if c_bbox is not None:
                cx1 = max(0, (c_bbox[0] * 2) - 24)
                cy1 = max(0, (c_bbox[1] * 2) - 24)
                cx2 = min(ww, (c_bbox[0] + c_bbox[2]) * 2 + 24)
                cy2 = min(wh, (c_bbox[1] + c_bbox[3]) * 2 + 24)
                roi_mask = self._segment_roi(work_bgr[cy1:cy2, cx1:cx2], self._model)
                work_mask, centroid_w, area_w, bbox_w = self._select_best_component(
                    roi_mask, cx1, cy1, wh, ww, min_area_px
                )

        self._just_grounded = False

        if work_mask is None or centroid_w is None or bbox_w is None:
            self._miss_streak += 1
            if self._miss_streak >= self.max_misses_before_lost:
                self.status = "LOST"
                self._velocity_work = (0.0, 0.0)
                self._last_centroid_work = None
                self._last_bbox_work = None
            elif self.status == "TRACKING":
                self.status = "REACQUIRING"

            empty = np.zeros((orig_h, orig_w), dtype=np.uint8)
            geom = extract_mask_geometry(empty)
            geom.update({"status": self.status, "velocity_px_s": [0.0, 0.0], "vlm_sync_age_ms": vlm_age_ms})
            return empty, geom

        # Valid target mask found -> update velocity and state
        vx_orig, vy_orig = 0.0, 0.0
        if self._last_centroid_work is not None and dt_s > 1e-4:
            vx_w = (centroid_w[0] - self._last_centroid_work[0]) / dt_s
            vy_w = (centroid_w[1] - self._last_centroid_work[1]) / dt_s
            self._velocity_work = (0.5 * vx_w + 0.5 * self._velocity_work[0], 0.5 * vy_w + 0.5 * self._velocity_work[1])
            inv_scale = 1.0 / scale
            vx_orig = self._velocity_work[0] * inv_scale
            vy_orig = self._velocity_work[1] * inv_scale

        self._last_centroid_work = centroid_w
        self._last_area_work = float(area_w)
        self._last_bbox_work = bbox_w
        self._miss_streak = 0
        self.status = "TRACKING"

        if scale >= 0.999:
            full_mask = work_mask
        else:
            full_mask = cv2.resize(work_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        geom = extract_mask_geometry(full_mask)
        geom.update(
            {
                "status": self.status,
                "velocity_px_s": [round(vx_orig, 2), round(vy_orig, 2)],
                "vlm_sync_age_ms": vlm_age_ms,
            }
        )
        return full_mask, geom
