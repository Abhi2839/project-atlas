"""
Level 3 — Automated Verification & CPU FPS Benchmark (`test_and_benchmark.py`).

Verifies:
1. Mask-geometry unit test on a synthetic rotated shape against exact ground truth.
2. End-to-end video + live-frame-directory run including absence (`TRACKING -> REACQUIRING -> LOST`
   with `area_px = 0`) and clean re-acquisition (`LOST -> TRACKING`).
3. Non-blocking async VLM test (simulated slow 350 ms VLM call does not block the frame loop).
4. Sustained CPU FPS benchmark at 640x480 proving >= 15 FPS.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from grounder import GroundingResult, VisionGrounder
from runner import DEFAULT_OUT_DIR, LiveVisionPipeline, run_pipeline
from segmenter_tracker import extract_mask_geometry

VISION_DIR = Path(__file__).resolve().parent


def angle_diff_deg(a: float, b: float) -> float:
    """Smallest angular difference modulo 180 deg for principal axes."""
    d = (a - b) % 180.0
    if d > 90.0:
        d -= 180.0
    return abs(d)


def test_mask_geometry_unit() -> dict:
    """Exact ground-truth verification of centroid, area, and principal-axis orientation."""
    w, h = 640, 480
    mask = np.zeros((h, w), dtype=np.uint8)
    true_cx, true_cy = 318.0, 224.0
    true_w, true_h = 150.0, 48.0
    true_angle = 27.5  # degrees

    rect = ((true_cx, true_cy), (true_w, true_h), true_angle)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(mask, [box], 255)

    geom = extract_mask_geometry(mask)
    assert geom["centroid_px"] is not None
    cx, cy = geom["centroid_px"]
    area_err = abs(geom["area_px"] - (true_w * true_h)) / (true_w * true_h)
    cen_err = math.hypot(cx - true_cx, cy - true_cy)
    ang_err = angle_diff_deg(geom["orientation_deg"], true_angle)

    assert cen_err <= 1.2, f"Centroid error too high: {cen_err:.2f} px"
    assert area_err <= 0.03, f"Area error too high: {area_err:.4f}"
    assert ang_err <= 1.5, f"Orientation error too high: {ang_err:.2f} deg"

    return {
        "test": "mask_geometry_unit",
        "passed": True,
        "centroid_err_px": round(cen_err, 3),
        "area_rel_err": round(area_err, 4),
        "orientation_err_deg": round(ang_err, 3),
        "computed": geom,
    }


def generate_synthetic_scene_frame(
    frame_idx: int, width: int = 640, height: int = 480
) -> Tuple[np.ndarray, bool, Tuple[float, float]]:
    """
    Create a 640x480 test frame with textured background, a green distractor on the right,
    and a moving + rotating red mug target:
      - Frames 0..34: visible, moving left->center & rotating
      - Frames 35..54: completely absent (tests LOST / area_px == 0)
      - Frames 55..89: re-enters and moves toward right-center (tests re-acquisition)
    """
    rng = np.random.default_rng(1000 + frame_idx)
    bg = np.full((height, width, 3), (48, 52, 58), dtype=np.uint8)
    # Subtle table grid & noise so it is not flat synthetic zeros
    for gx in range(0, width, 64):
        cv2.line(bg, (gx, 0), (gx, height), (60, 64, 70), 1)
    for gy in range(0, height, 64):
        cv2.line(bg, (0, gy), (width, height), (60, 64, 70), 1)
    noise = rng.integers(-6, 7, size=(height, width, 3), dtype=np.int16)
    frame = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Green distractor object on the right side
    cv2.rectangle(frame, (470, 310), (565, 395), (45, 195, 55), -1)

    target_present = not (35 <= frame_idx <= 54)
    if not target_present:
        return frame, False, (-1.0, -1.0)

    if frame_idx < 35:
        t = frame_idx / 34.0
        cx = 125.0 + 185.0 * t
        cy = 240.0 - 45.0 * math.sin(math.pi * t)
        angle = -15.0 + 50.0 * t
    else:
        t = (frame_idx - 55) / 34.0
        cx = 160.0 + 210.0 * t
        cy = 265.0 + 30.0 * math.cos(math.pi * t)
        angle = 35.0 - 40.0 * t

    # Draw rotated red coffee mug body + handle
    rot_box = cv2.boxPoints(((cx, cy), (78.0, 56.0), angle)).astype(np.int32)
    cv2.fillPoly(frame, [rot_box], (32, 34, 215))  # vivid red in BGR
    # Handle highlight in slightly darker red
    rad = math.radians(angle)
    hx = int(round(cx + 42.0 * math.cos(rad)))
    hy = int(round(cy + 42.0 * math.sin(rad)))
    cv2.circle(frame, (hx, hy), 13, (28, 30, 190), 6)

    return frame, True, (cx, cy)


def test_non_blocking_slow_vlm() -> dict:
    """Ensure a slow 350 ms background VLM call never stalls `process_frame`."""

    class SlowMockGrounder(VisionGrounder):
        def ground(self, frame_bgr, description, frame_idx=0, timestamp_ms=0.0):
            time.sleep(0.35)
            return super().ground(frame_bgr, description, frame_idx=frame_idx, timestamp_ms=timestamp_ms)

    pipeline = LiveVisionPipeline(offline=True, ground_interval_ms=500.0)
    pipeline.async_grounder.close()
    from grounder import AsyncGrounder
    pipeline.async_grounder = AsyncGrounder(SlowMockGrounder(offline=True), interval_ms=500.0)

    latencies = []
    try:
        for i in range(12):
            frame, _, _ = generate_synthetic_scene_frame(i)
            t0 = time.perf_counter()
            pipeline.process_frame(frame, i * 33.3, "the red coffee mug near the left edge")
            latencies.append((time.perf_counter() - t0) * 1000.0)
            time.sleep(0.04)
    finally:
        pipeline.close()

    max_call_ms = max(latencies)
    assert max_call_ms < 120.0, f"process_frame blocked on slow VLM: {max_call_ms:.1f} ms"
    return {
        "test": "non_blocking_slow_vlm",
        "passed": True,
        "max_frame_call_ms": round(max_call_ms, 2),
    }


def test_end_to_end_video_and_live() -> dict:
    """Generate sample video & frame dir, run full pipeline, and check TRACKING/LOST/re-acquire."""
    video_path = VISION_DIR / "sample_clip.mp4"
    frames_dir = VISION_DIR / "sample_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 480))
    gt_centers = {}
    for idx in range(90):
        frame, present, center = generate_synthetic_scene_frame(idx)
        writer.write(frame)
        cv2.imwrite(str(frames_dir / f"frame_{idx:04d}.png"), frame)
        gt_centers[idx] = (present, center)
    writer.release()

    prompt = "the red coffee mug near the left edge"
    summary = run_pipeline(
        prompt=prompt,
        video=str(video_path),
        out_dir=DEFAULT_OUT_DIR,
        offline=True,
        ground_interval_ms=450.0,
    )

    records = [
        json.loads(line)
        for line in (DEFAULT_OUT_DIR / "tracks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 90, f"Expected 90 track records, got {len(records)}"

    # Allow ~2 frames at start for initial async grounder completion
    phase1_tracking = [r for r in records[4:35] if r["status"] == "TRACKING"]
    phase2_absent = records[40:55]
    phase3_reacq = [r for r in records[65:90] if r["status"] == "TRACKING"]

    assert len(phase1_tracking) >= 26, f"Expected robust Phase 1 tracking, got {len(phase1_tracking)}/31"
    assert any(r["status"] == "LOST" and r["area_px"] == 0 for r in phase2_absent), (
        "Expected LOST state with area_px == 0 during target absence"
    )
    assert all(r["area_px"] == 0 for r in phase2_absent if r["status"] == "LOST")
    assert len(phase3_reacq) >= 18, f"Expected clean Phase 3 re-acquisition, got {len(phase3_reacq)}/25"

    # Check tracking centroid accuracy against ground truth
    errs = []
    for r in phase1_tracking + phase3_reacq:
        present, (gx, gy) = gt_centers[r["frame_idx"]]
        if present and r["centroid_px"] is not None:
            errs.append(math.hypot(r["centroid_px"][0] - gx, r["centroid_px"][1] - gy))
    mean_err = float(np.mean(errs))
    assert mean_err <= 15.0, f"Tracking centroid mean error too high: {mean_err:.2f} px"

    # Also test live frame-directory mode cleanly in a temporary output folder
    with tempfile.TemporaryDirectory() as tmp_dir:
        live_summary = run_pipeline(
            prompt=prompt,
            live=str(frames_dir),
            out_dir=Path(tmp_dir),
            offline=True,
            max_frames=30,
        )
    assert live_summary["frames_processed"] == 30
    assert (DEFAULT_OUT_DIR / "annotated.mp4").is_file()
    assert (DEFAULT_OUT_DIR / "tracks.jsonl").is_file()

    return {
        "test": "end_to_end_video_and_live",
        "passed": True,
        "video_frames": len(records),
        "phase1_tracking_frames": len(phase1_tracking),
        "phase2_lost_frames": sum(1 for r in phase2_absent if r["status"] == "LOST"),
        "phase3_reacquired_frames": len(phase3_reacq),
        "mean_centroid_err_px": round(mean_err, 2),
        "video_summary": summary,
        "live_frames_tested": live_summary["frames_processed"],
    }


def benchmark_cpu_fps(num_frames: int = 150) -> dict:
    """Measure sustained CPU sampling rate and p95 per-frame latency at 640x480."""
    pipeline = LiveVisionPipeline(offline=True, ground_interval_ms=1500.0)
    frames = [generate_synthetic_scene_frame(i % 34)[0] for i in range(num_frames)]

    # Warm-up initial async grounding so tracking loop is active
    pipeline.process_frame(frames[0], 0.0, "the red coffee mug near the left edge")
    time.sleep(0.05)

    latencies_ms = []
    t_all_0 = time.perf_counter()
    try:
        for i, frame in enumerate(frames):
            t0 = time.perf_counter()
            pipeline.process_frame(frame, (i + 1) * 33.33, "the red coffee mug near the left edge")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        pipeline.close()
    total_s = time.perf_counter() - t_all_0

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    sustained_fps = num_frames / total_s
    assert sustained_fps >= 15.0, f"Sustained CPU FPS below 15 FPS target: {sustained_fps:.2f}"

    return {
        "test": "cpu_fps_benchmark_640x480",
        "passed": True,
        "frames": num_frames,
        "avg_ms": round(avg_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "sustained_fps": round(sustained_fps, 2),
    }


def main() -> None:
    results = [
        test_mask_geometry_unit(),
        test_non_blocking_slow_vlm(),
        test_end_to_end_video_and_live(),
        benchmark_cpu_fps(150),
    ]
    print(json.dumps({"all_passed": True, "results": results}, indent=2))


if __name__ == "__main__":
    main()
