# Level 3 — Live Prompt-Driven Object Segmentation & Localization (`candidate/vision/`)

Independent CPU-only computer vision pipeline that locates and segments any object described in plain English across **both complete video files** (`--video`) and **live frame streams** (`--live`), decoupling slow VLM/LLM grounding from a high-FPS OpenCV segmentation loop.

---

## Architecture Overview (Classic OpenCV Concepts)
1. **Async Semantic Grounder (`grounder.py`)**:
   - `VisionGrounder` + `AsyncGrounder` run in a daemon background thread with a single-slot latest-frame mailbox so slow HTTP calls never stall the frame loop.
   - Reads `VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`, and `VISION_API_FORMAT` (`auto` | `openai` | `gemini`) from environment variables or `candidate/vision/.env` (no code edits required at demo time).
   - Includes a deterministic `--offline` OpenCV HSV + spatial-cue mock mode when no API key is configured.
2. **High-FPS Local Segmenter & Tracker (`segmenter_tracker.py`)**:
   - Learns a foreground vs. local background-ring signature inside the VLM box using **2D Hue-Saturation histogram backprojection (`cv2.calcBackProject`)** and **CIE Lab color-distance likelihood** (handling both colored and neutral objects).
   - Propagates a velocity-predicted search ROI across frames (`TRACKING`), cleans the binary mask with **morphological Open/Close (`cv2.morphologyEx`)**, and selects the best target via **`cv2.connectedComponentsWithStats`** with jump/area outlier rejection.
   - Extracts geometry directly from the binary mask (`extract_mask_geometry`): area, centroid (`cv2.moments`), tight AABB (`cv2.boundingRect`), oriented box (`cv2.minAreaRect`), and principal-axis angle $\theta = \frac{1}{2}\operatorname{atan2}(2\mu_{11}, \mu_{20} - \mu_{02})$.
   - Handles absence (`LOST`, `area_px = 0`, zero hallucination) and automatic re-acquisition (`REACQUIRING -> TRACKING`).
3. **Unified Runner (`runner.py`)**:
   - Exposes `process_frame(frame, timestamp_ms, description)` for both `--video` and `--live` inputs, writing `out/tracks.jsonl` and `out/annotated.mp4`.

---

## Setup (< 2 Minutes)
From `project-atlas/candidate/vision/`:

```powershell
# Using the pre-created venv (or create a fresh venv and install requirements.txt)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Live Evaluator API Configuration
Copy `.env.example` to `.env` (never commit `.env`!) or export env vars directly:

```powershell
$env:VISION_API_URL="https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
$env:VISION_API_KEY="<evaluator-key>"
$env:VISION_MODEL="gemini-3.5-flash-lite"
$env:VISION_API_FORMAT="auto"   # or "openai" for OpenAI-compatible endpoints
```

---

## Run Commands
From `project-atlas/`:

```powershell
# 1. Run verification suite + CPU FPS benchmark (generates sample_clip.mp4, out/tracks.jsonl, out/annotated.mp4)
candidate\vision\.venv\Scripts\python.exe candidate\vision\test_and_benchmark.py

# 2. Run on any unseen video file (uses live API if VISION_API_KEY is set, or add --offline)
candidate\vision\.venv\Scripts\python.exe candidate\vision\runner.py --prompt "the silver wrench" --video path\to\video.mp4

# 3. Run on live webcam (0), image frame directory, or stream URL (add --show for live window)
candidate\vision\.venv\Scripts\python.exe candidate\vision\runner.py --prompt "the red coffee mug" --live 0 --show
candidate\vision\.venv\Scripts\python.exe candidate\vision\runner.py --prompt "the red coffee mug near the left edge" --live candidate\vision\sample_frames
```

---

## Verified Benchmark Results (`test_and_benchmark.py` & CLI)
- **Mask-Geometry Unit Test:** Centroid error `0.707 px`, area relative error `1.11%`, orientation error `0.11°`.
- **Non-Blocking Slow VLM Test (350 ms mock delay):** `max_frame_call_ms = 114.74 ms` (frame loop never blocks).
- **End-to-End 90-Frame Clip (`TRACKING -> LOST -> REACQUIRING -> TRACKING`):** `mean_centroid_err_px = 2.67 px`, `61.93 FPS` (`p95 = 33.474 ms`) in test suite; `65.83 FPS` (`avg = 15.191 ms`, `p95 = 26.009 ms`) in `--video` CLI and `72.94 FPS` (`p95 = 19.039 ms`) in `--live` frame-dir CLI; `area_px = 0` throughout `LOST` absence frames.
- **CPU Sampling Benchmark (`640×480`, 150 frames):** `avg = 10.733 ms`, `p95 = 21.032 ms`, **sustained `93.07 FPS`** (target `>= 15 FPS`).
