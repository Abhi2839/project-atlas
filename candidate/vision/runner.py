"""
Level 3 — Unified CLI & Frame-Processing Runner (`runner.py`).

Exposes the exact same core API `process_frame(frame, timestamp_ms, description) -> result`
for both:
  - Complete video files (`--video path/to/video.mp4`)
  - Live frame-by-frame streams (`--live 0`, `--live path/to/frame_dir`, `--live http://...`)

Outputs:
  - `candidate/vision/out/tracks.jsonl` (one JSON record per frame)
  - `candidate/vision/out/annotated.mp4` (mask, contour, centroid, orientation arrow, status & FPS)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Generator, Optional, Tuple

import cv2
import numpy as np

from grounder import AsyncGrounder, VisionGrounder
from segmenter_tracker import SegmenterTracker

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "out"

STATUS_COLORS = {
    "TRACKING": (80, 220, 100),     # green (BGR)
    "REACQUIRING": (40, 190, 255),  # amber
    "LOST": (70, 70, 240),          # red
}


class LiveVisionPipeline:
    """
    Stateful non-blocking pipeline uniting `AsyncGrounder` and `SegmenterTracker`.
    """

    def __init__(
        self,
        offline: Optional[bool] = None,
        ground_interval_ms: Optional[float] = None,
        work_max_dim: int = 640,
        mock_json: Optional[str] = None,
    ) -> None:
        self.grounder = VisionGrounder(offline=offline, mock_json=mock_json)
        self.async_grounder = AsyncGrounder(self.grounder, interval_ms=ground_interval_ms)
        self.tracker = SegmenterTracker(work_max_dim=work_max_dim)
        self.frame_idx = 0
        self._last_wall_s: Optional[float] = None

    def process_frame(
        self, frame: np.ndarray, timestamp_ms: float, description: str
    ) -> Dict[str, Any]:
        """
        Core frame API shared across video files, live streams, and tests.
        Never blocks waiting on VLM HTTP calls.
        """
        t_start = time.perf_counter()

        # 1. Non-blocking poll for any completed VLM grounding result
        ground_res, ground_err = self.async_grounder.poll_latest()
        if ground_res is not None:
            ref_frame = ground_res.frame_bgr if ground_res.frame_bgr is not None else frame
            self.tracker.update_grounding(ref_frame, ground_res)

        # 2. Schedule background grounding if first frame, periodic keyframe, or lost/reacquiring
        force_ground = self.frame_idx == 0 or self.tracker.status != "TRACKING"
        self.async_grounder.maybe_submit(
            frame, self.frame_idx, timestamp_ms, description, force=force_ground
        )

        # 3. Fast local segmentation, mask cleaning, and geometry extraction
        mask, geom = self.tracker.step(frame, timestamp_ms)

        proc_ms = max(1e-3, (time.perf_counter() - t_start) * 1000.0)
        now_s = time.perf_counter()
        if self._last_wall_s is not None and now_s > self._last_wall_s:
            fps_instant = 1.0 / (now_s - self._last_wall_s)
        else:
            fps_instant = 1000.0 / proc_ms
        self._last_wall_s = now_s

        record = {
            "frame_idx": int(self.frame_idx),
            "timestamp_ms": round(float(timestamp_ms), 2),
            "status": geom["status"],
            "centroid_px": geom["centroid_px"],
            "centroid_norm": geom["centroid_norm"],
            "bbox": geom["bbox"],
            "orientation_deg": geom["orientation_deg"],
            "area_px": geom["area_px"],
            "area_pct": geom["area_pct"],
            "velocity_px_s": geom["velocity_px_s"],
            "fps_instant": round(float(fps_instant), 2),
            "proc_ms": round(float(proc_ms), 3),
            "vlm_sync_age_ms": geom["vlm_sync_age_ms"],
        }
        if ground_err:
            record["vlm_last_error"] = ground_err

        self.frame_idx += 1
        return {
            "record": record,
            "mask": mask,
            "obb_points": geom["obb_points"],
        }

    def close(self) -> None:
        self.async_grounder.close()


# Module-level singleton convenience for direct functional imports
_DEFAULT_PIPELINE: Optional[LiveVisionPipeline] = None


def process_frame(frame: np.ndarray, timestamp: float, description: str) -> Dict[str, Any]:
    """
    Functional entry point matching `process_frame(frame, timestamp, description) -> result`.
    """
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None:
        _DEFAULT_PIPELINE = LiveVisionPipeline()
    return _DEFAULT_PIPELINE.process_frame(frame, timestamp, description)


def draw_overlay(
    frame_bgr: np.ndarray,
    result: Dict[str, Any],
    description: str,
) -> np.ndarray:
    """Render semi-transparent mask, contour, centroid crosshair, principal-axis arrow, and HUD."""
    vis = frame_bgr.copy()
    rec = result["record"]
    mask = result["mask"]
    status = rec["status"]
    color = STATUS_COLORS.get(status, (200, 200, 200))

    if mask is not None and rec["area_px"] > 0:
        fg = mask > 0
        tint = np.zeros_like(vis)
        tint[:, :] = (255, 210, 40)  # cyan-teal mask tint
        vis[fg] = cv2.addWeighted(vis[fg], 0.58, tint[fg], 0.42, 0.0)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(vis, contours, -1, color, 2)

        if result.get("obb_points"):
            pts = np.array(result["obb_points"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=True, color=(255, 180, 90), thickness=1)

        if rec["bbox"] is not None:
            bx, by, bw, bh = rec["bbox"]
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (200, 200, 200), 1)

        if rec["centroid_px"] is not None:
            cx, cy = int(round(rec["centroid_px"][0])), int(round(rec["centroid_px"][1]))
            cv2.drawMarker(vis, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
            if rec["orientation_deg"] is not None:
                rad = math.radians(rec["orientation_deg"])
                arrow_len = max(32, int(0.35 * max(rec["bbox"][2], rec["bbox"][3]))) if rec["bbox"] else 40
                ex = int(round(cx + arrow_len * math.cos(rad)))
                ey = int(round(cy + arrow_len * math.sin(rad)))
                cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 255, 255), 2, tipLength=0.28)

    # Top HUD bar
    h, w = vis.shape[:2]
    cv2.rectangle(vis, (0, 0), (w, 54), (18, 22, 30), -1)
    cv2.rectangle(vis, (10, 10), (150, 42), color, -1)
    cv2.putText(vis, status, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (15, 18, 22), 2, cv2.LINE_AA)

    age_str = (
        f"{rec['vlm_sync_age_ms']:.0f}ms"
        if rec["vlm_sync_age_ms"] is not None
        else ("ERR" if rec.get("vlm_last_error") else "pending")
    )
    angle_str = f"{rec['orientation_deg']:.1f}deg" if rec["orientation_deg"] is not None else "-"
    hud_line1 = f"FPS: {rec['fps_instant']:.1f} | Area: {rec['area_px']}px ({rec['area_pct']:.1f}%) | Angle: {angle_str} | VLM age: {age_str}"
    cv2.putText(vis, hud_line1, (162, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 248), 1, cv2.LINE_AA)
    if rec.get("vlm_last_error"):
        cv2.putText(vis, f"VLM error: {rec['vlm_last_error'][:68]}", (162, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 110, 255), 1, cv2.LINE_AA)
    else:
        cv2.putText(vis, f"Prompt: {description[:75]}", (162, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 195, 225), 1, cv2.LINE_AA)
    return vis


def _iter_video_frames(video_path: str) -> Tuple[float, Generator[Tuple[np.ndarray, float], None, None]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0

    def gen() -> Generator[Tuple[np.ndarray, float], None, None]:
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ts_ms = (idx * 1000.0) / fps
                yield frame, ts_ms
                idx += 1
        finally:
            cap.release()

    return fps, gen()


def _iter_live_frames(live_source: str, max_frames: int = 0) -> Tuple[float, Generator[Tuple[np.ndarray, float], None, None]]:
    p = Path(live_source)
    if p.is_dir():
        files = sorted(
            f for f in p.iterdir() if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        )
        if not files:
            raise RuntimeError(f"No image frames found in directory: {live_source}")

        def dir_gen() -> Generator[Tuple[np.ndarray, float], None, None]:
            t0 = time.perf_counter()
            for idx, img_path in enumerate(files):
                if max_frames > 0 and idx >= max_frames:
                    break
                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue
                yield frame, (time.perf_counter() - t0) * 1000.0

        return 30.0, dir_gen()

    src: Any = int(live_source) if live_source.isdigit() else live_source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened() and isinstance(src, int) and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open live source: {live_source}")
    if isinstance(src, int):
        # Allow webcam auto-exposure to settle before grounding frame 0
        for _ in range(5):
            cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0

    def cap_gen() -> Generator[Tuple[np.ndarray, float], None, None]:
        t0 = time.perf_counter()
        idx = 0
        try:
            while True:
                if max_frames > 0 and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, (time.perf_counter() - t0) * 1000.0
                idx += 1
        finally:
            cap.release()

    return fps, cap_gen()


def run_pipeline(
    prompt: str,
    video: Optional[str] = None,
    live: Optional[str] = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    offline: Optional[bool] = None,
    show: bool = False,
    max_frames: int = 0,
    ground_interval_ms: Optional[float] = None,
    mock_json: Optional[str] = None,
) -> Dict[str, Any]:
    if not video and not live:
        raise ValueError("Provide either --video <file> or --live <camera|frame_dir|stream>.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "tracks.jsonl"
    annotated_path = out_dir / "annotated.mp4"

    fps, frame_iter = _iter_video_frames(video) if video else _iter_live_frames(str(live), max_frames=max_frames)
    pipeline = LiveVisionPipeline(
        offline=offline,
        ground_interval_ms=ground_interval_ms,
        mock_json=mock_json,
    )

    writer: Optional[cv2.VideoWriter] = None
    proc_times_ms = []
    status_counts: Dict[str, int] = {"TRACKING": 0, "REACQUIRING": 0, "LOST": 0}
    last_printed_err: Optional[str] = None

    try:
        with tracks_path.open("w", encoding="utf-8") as jf:
            for idx, (frame, ts_ms) in enumerate(frame_iter):
                if max_frames > 0 and idx >= max_frames:
                    break
                res = pipeline.process_frame(frame, ts_ms, prompt)
                rec = res["record"]
                if rec.get("vlm_last_error") and rec["vlm_last_error"] != last_printed_err:
                    last_printed_err = rec["vlm_last_error"]
                    print(f"[vision-vlm-error] {last_printed_err}", flush=True)
                jf.write(json.dumps(rec) + "\n")
                if live:
                    jf.flush()
                proc_times_ms.append(rec["proc_ms"])
                status_counts[rec["status"]] = status_counts.get(rec["status"], 0) + 1

                vis = draw_overlay(frame, res, prompt)
                if writer is None:
                    vh, vw = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(annotated_path), fourcc, float(fps), (vw, vh))
                writer.write(vis)

                if show:
                    win_name = "PROJECT ATLAS Level 3 - Live Vision (press q to quit)"
                    cv2.imshow(win_name, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:
                        break
                    if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
    finally:
        pipeline.close()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    avg_ms = float(np.mean(proc_times_ms)) if proc_times_ms else 0.0
    p95_ms = float(np.percentile(proc_times_ms, 95)) if proc_times_ms else 0.0
    avg_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0
    return {
        "frames_processed": len(proc_times_ms),
        "avg_proc_ms": round(avg_ms, 3),
        "p95_proc_ms": round(p95_ms, 3),
        "sustained_fps": round(avg_fps, 2),
        "status_counts": status_counts,
        "tracks_path": str(tracks_path),
        "annotated_path": str(annotated_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PROJECT ATLAS Level 3 — Live Prompt-Driven Vision Pipeline")
    parser.add_argument("--prompt", required=True, help="Plain-English description of target object")
    parser.add_argument("--video", default=None, help="Path to input video file")
    parser.add_argument("--live", default=None, help="Live source: webcam index (0), frame dir, or stream URL")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory for tracks.jsonl & annotated.mp4")
    parser.add_argument("--offline", action="store_true", help="Force offline OpenCV cue grounding (no API key)")
    parser.add_argument("--show", action="store_true", help="Display live OpenCV preview window")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional cap on processed frames (0 = all)")
    parser.add_argument("--ground-interval-ms", type=float, default=None, help="Async VLM refresh interval (ms)")
    args = parser.parse_args()

    summary = run_pipeline(
        prompt=args.prompt,
        video=args.video,
        live=args.live,
        out_dir=Path(args.out_dir),
        offline=True if args.offline else None,
        show=args.show,
        max_frames=args.max_frames,
        ground_interval_ms=args.ground_interval_ms,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
