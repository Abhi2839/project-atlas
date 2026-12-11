"""
Level 3 — Pluggable Async Semantic Grounder (`VisionGrounder` + `AsyncGrounder`).

Decouples slow VLM/LLM plain-English grounding from the high-FPS local OpenCV loop:
- Reads credentials strictly from environment variables / `.env`:
    VISION_API_URL, VISION_API_KEY, VISION_MODEL, VISION_API_FORMAT (auto|openai|gemini)
- Supports OpenAI-compatible Chat Completions (vision) and Gemini REST `generateContent`.
- Includes a deterministic offline/mock OpenCV HSV+spatial cue grounder when no API key
  is configured or when `offline=True`, so the full async pipeline can be developed and
  benchmarked with zero paid API keys.
"""

from __future__ import annotations

import base64
import json
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


def _build_ssl_context() -> ssl.SSLContext:
    """Create SSL context including Windows OS Trusted Root/CA certs (handles corporate/TLS proxies)."""
    ctx = ssl.create_default_context()
    if hasattr(ssl, "enum_certificates"):
        for store_name in ("ROOT", "CA"):
            try:
                for cert_bytes, encoding, _trust in ssl.enum_certificates(store_name):
                    if encoding == "x509_asn":
                        try:
                            ctx.load_verify_locations(cadata=ssl.DER_cert_to_PEM_cert(cert_bytes))
                        except ssl.SSLError:
                            pass
            except OSError:
                pass
    return ctx


def load_dotenv_file(env_path: Optional[Path] = None) -> None:
    """Lightweight .env loader (does not override already-set environment variables)."""
    candidates = []
    if env_path is not None:
        candidates.append(Path(env_path))
    here = Path(__file__).resolve().parent
    candidates.extend([here / ".env", here.parents[1] / ".env"])
    for path in candidates:
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


@dataclass
class GroundingResult:
    found: bool
    bbox_norm: Optional[Tuple[float, float, float, float]]  # (x1, y1, x2, y2) in [0, 1]
    confidence: float
    color_hint: str
    label: str
    timestamp_ms: float
    frame_idx: int
    latency_ms: float
    source: str  # "api" | "offline-mock" | "injected-json"
    raw_text: str = ""
    frame_bgr: Optional[np.ndarray] = None


GROUNDING_PROMPT_TEMPLATE = (
    "Locate the object matching this description in the image: \"{description}\".\n"
    "Respond ONLY with valid JSON (no markdown fences) matching this schema:\n"
    "{{\n"
    "  \"found\": true or false,\n"
    "  \"bbox_norm\": [x_min, y_min, x_max, y_max],\n"
    "  \"color_hint\": \"dominant color word or neutral\",\n"
    "  \"confidence\": 0.0 to 1.0,\n"
    "  \"label\": \"short object label\"\n"
    "}}\n"
    "Coordinates must be [x_min, y_min, x_max, y_max] where x is horizontal (0=left, 1=right) "
    "and y is vertical (0=top, 1=bottom), normalized in [0.0, 1.0]. "
    "If the described object is NOT visible in the image, set \"found\": false and \"bbox_norm\": null."
)


# HSV cue ranges (OpenCV H in [0, 179], S in [0, 255], V in [0, 255]) for offline mode
_COLOR_HSV_RANGES = {
    "red": [((0, 90, 60), (10, 255, 255)), ((168, 90, 60), (179, 255, 255))],
    "orange": [((11, 100, 80), (24, 255, 255))],
    "yellow": [((22, 90, 80), (35, 255, 255))],
    "green": [((36, 65, 50), (85, 255, 255))],
    "cyan": [((86, 70, 60), (102, 255, 255))],
    "blue": [((98, 75, 50), (132, 255, 255))],
    "purple": [((130, 60, 50), (162, 255, 255))],
    "pink": [((148, 50, 110), (174, 255, 255))],
    "silver": [((0, 0, 150), (179, 55, 245))],
    "white": [((0, 0, 200), (179, 45, 255))],
    "gray": [((0, 0, 70), (179, 45, 190))],
    "black": [((0, 0, 0), (179, 80, 55))],
}


def _extract_json_object(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in VLM response: {text[:200]!r}")
    return json.loads(match.group(0))


def _clamp_bbox(bbox: Any) -> Optional[Tuple[float, float, float, float]]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = [float(v) for v in bbox]
    # Handle [0..1000] normalized convention if a Gemini-style model returns 0..1000
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
        x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))
    if x2 <= x1 + 1e-3 or y2 <= y1 + 1e-3:
        return None
    return (x1, y1, x2, y2)


class VisionGrounder:
    """
    Plain-English VLM/LLM grounding adapter with live API + offline OpenCV cue mode.
    """

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        api_format: Optional[str] = None,
        offline: Optional[bool] = None,
        mock_json: Optional[str] = None,
        timeout_s: float = 15.0,
    ) -> None:
        load_dotenv_file()
        self.api_key = (api_key if api_key is not None else os.environ.get("VISION_API_KEY", "")).strip()
        self.api_format = (
            api_format if api_format is not None else os.environ.get("VISION_API_FORMAT", "auto")
        ).strip().lower()
        raw_url = (api_url if api_url is not None else os.environ.get("VISION_API_URL", "")).strip()
        explicit_model = (model if model is not None else os.environ.get("VISION_MODEL", "")).strip()
        is_gemini = (
            self.api_format == "gemini"
            or "generativelanguage.googleapis.com" in raw_url.lower()
            or ":generatecontent" in raw_url.lower()
            or "gemini" in explicit_model.lower()
            or self.api_key.startswith("AIza")
        )
        self.model = explicit_model or ("gemini-3.5-flash-lite" if is_gemini else "gpt-4o-mini")
        if not raw_url:
            raw_url = (
                "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                if is_gemini
                else "https://api.openai.com/v1/chat/completions"
            )
        self.api_url = raw_url
        env_offline = os.environ.get("VISION_OFFLINE_MODE", "0").strip().lower() in ("1", "true", "yes")
        self.offline = offline if offline is not None else (env_offline or not bool(self.api_key))
        self.mock_json = mock_json or os.environ.get("VISION_MOCK_JSON", "").strip() or None
        self.timeout_s = timeout_s
        self._ssl_ctx = _build_ssl_context()

    def _detect_format(self) -> str:
        if self.api_format in ("openai", "gemini"):
            return self.api_format
        url_l = self.api_url.lower()
        if "generativelanguage.googleapis.com" in url_l or ":generatecontent" in url_l:
            return "gemini"
        return "openai"

    def _encode_frame_jpeg_b64(self, frame_bgr: np.ndarray, max_dim: int = 640) -> str:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, float(max_dim) / float(max(h, w)))
        resized = (
            cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else frame_bgr
        )
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode frame for VLM request.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _call_live_api(self, frame_bgr: np.ndarray, description: str) -> Tuple[Dict[str, Any], str]:
        if not self.api_url:
            raise RuntimeError("VISION_API_URL is empty.")
        if not self.api_key:
            raise RuntimeError("VISION_API_KEY is empty.")

        b64_img = self._encode_frame_jpeg_b64(frame_bgr)
        prompt_text = GROUNDING_PROMPT_TEMPLATE.format(description=description)
        fmt = self._detect_format()

        if fmt == "gemini":
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt_text},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.0, "response_mime_type": "application/json"},
            }
            headers = {"Content-Type": "application/json"}
            for attempt in range(2):
                url = self.api_url.replace("{model}", self.model)
                sep = "&" if "?" in url else "?"
                if "key=" not in url:
                    url = f"{url}{sep}key={self.api_key}"
                req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_s, context=self._ssl_ctx) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    return _extract_json_object(text), text
                except urllib.error.HTTPError as exc:
                    body = exc.read().decode("utf-8", errors="ignore")
                    if exc.code == 404 and attempt == 0:
                        m = re.search(r"use\s+models/([a-zA-Z0-9._-]+)", body)
                        if m and m.group(1) != self.model:
                            self.model = m.group(1)
                            continue
                    raise urllib.error.HTTPError(exc.url, exc.code, f"{exc.reason}: {body[:220]}", exc.headers, None)

        # OpenAI-compatible Chat Completions with vision content
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                    ],
                }
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        req = urllib.request.Request(self.api_url, data=json.dumps(payload).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout_s, context=self._ssl_ctx) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        return _extract_json_object(text), text

    def _offline_ground(self, frame_bgr: np.ndarray, description: str) -> Tuple[Dict[str, Any], str]:
        """
        Offline plain-English cue grounder using OpenCV HSV color ranges + spatial words
        (left/right/top/bottom/center) + connected components.
        """
        desc = description.lower()
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        matched_color = "neutral"
        color_mask = None
        for cname, ranges in _COLOR_HSV_RANGES.items():
            if re.search(rf"\b{re.escape(cname)}\b", desc):
                matched_color = cname
                acc = np.zeros((h, w), dtype=np.uint8)
                for lo, hi in ranges:
                    acc = cv2.bitwise_or(acc, cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8)))
                color_mask = acc
                break

        if color_mask is None:
            # Generic salient object fallback: high saturation OR bright contrast against median bg
            s_channel = hsv[:, :, 1]
            v_channel = hsv[:, :, 2]
            med_v = float(np.median(v_channel))
            diff_v = cv2.absdiff(v_channel, np.full_like(v_channel, int(med_v)))
            color_mask = cv2.bitwise_or(
                (s_channel > 70).astype(np.uint8) * 255,
                (diff_v > 45).astype(np.uint8) * 255,
            )

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(color_mask, connectivity=8)
        min_area = max(80, int(0.0015 * h * w))

        best_idx = -1
        best_score = -1.0
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            cx, cy = float(centroids[idx][0]) / w, float(centroids[idx][1]) / h
            spatial_weight = 1.0
            if "left" in desc:
                spatial_weight *= max(0.15, 1.3 - cx)
            if "right" in desc:
                spatial_weight *= max(0.15, 0.3 + cx)
            if "top" in desc or "upper" in desc:
                spatial_weight *= max(0.15, 1.3 - cy)
            if "bottom" in desc or "lower" in desc:
                spatial_weight *= max(0.15, 0.3 + cy)
            if "center" in desc or "middle" in desc:
                dist_c = ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5
                spatial_weight *= max(0.2, 1.2 - dist_c)
            score = float(area) * spatial_weight
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx < 0:
            res = {
                "found": False,
                "bbox_norm": None,
                "color_hint": matched_color,
                "confidence": 0.0,
                "label": description[:40],
            }
            return res, json.dumps(res)

        x = int(stats[best_idx, cv2.CC_STAT_LEFT])
        y = int(stats[best_idx, cv2.CC_STAT_TOP])
        bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
        pad_x = max(4, int(0.08 * bw))
        pad_y = max(4, int(0.08 * bh))
        x1 = max(0, x - pad_x) / float(w)
        y1 = max(0, y - pad_y) / float(h)
        x2 = min(w, x + bw + pad_x) / float(w)
        y2 = min(h, y + bh + pad_y) / float(h)
        res = {
            "found": True,
            "bbox_norm": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
            "color_hint": matched_color,
            "confidence": 0.88,
            "label": description[:40],
        }
        return res, json.dumps(res)

    def ground(
        self, frame_bgr: np.ndarray, description: str, frame_idx: int = 0, timestamp_ms: float = 0.0
    ) -> GroundingResult:
        t0 = time.perf_counter()
        if self.mock_json:
            parsed = _extract_json_object(self.mock_json)
            raw_text = self.mock_json
            source = "injected-json"
        elif self.offline:
            parsed, raw_text = self._offline_ground(frame_bgr, description)
            source = "offline-mock"
        else:
            parsed, raw_text = self._call_live_api(frame_bgr, description)
            source = "api"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        found = bool(parsed.get("found", False))
        bbox = _clamp_bbox(parsed.get("bbox_norm")) if found else None
        if bbox is None:
            found = False
        return GroundingResult(
            found=found,
            bbox_norm=bbox,
            confidence=float(parsed.get("confidence", 0.9 if found else 0.0)),
            color_hint=str(parsed.get("color_hint", "neutral")).lower(),
            label=str(parsed.get("label", description[:40])),
            timestamp_ms=float(timestamp_ms),
            frame_idx=int(frame_idx),
            latency_ms=float(latency_ms),
            source=source,
            raw_text=raw_text,
            frame_bgr=frame_bgr,
        )


class AsyncGrounder:
    """
    Non-blocking background thread wrapper around `VisionGrounder`.
    Uses a single-slot latest-frame mailbox so slow VLM HTTP calls never stall the
    high-FPS OpenCV loop.
    """

    def __init__(self, grounder: VisionGrounder, interval_ms: Optional[float] = None) -> None:
        self.grounder = grounder
        default_int = float(os.environ.get("VISION_GROUND_INTERVAL_MS", "1500"))
        self.interval_ms = float(interval_ms if interval_ms is not None else default_int)

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._busy = False
        self._pending: Optional[Tuple[np.ndarray, int, float, str]] = None
        self._latest_result: Optional[GroundingResult] = None
        self._last_submit_ms: float = -1e9
        self._last_error: Optional[str] = None

        self._thread = threading.Thread(target=self._worker_loop, name="AsyncVisionGrounder", daemon=True)
        self._thread.start()

    def _worker_loop(self) -> None:
        while not self._stop:
            self._event.wait(timeout=0.1)
            self._event.clear()
            while not self._stop:
                with self._lock:
                    job = self._pending
                    self._pending = None
                    if job is None:
                        self._busy = False
                        break
                    self._busy = True
                frame_bgr, frame_idx, ts_ms, desc = job
                try:
                    res = self.grounder.ground(frame_bgr, desc, frame_idx=frame_idx, timestamp_ms=ts_ms)
                    with self._lock:
                        self._latest_result = res
                        self._last_error = None
                except urllib.error.HTTPError as exc:
                    body = ""
                    try:
                        body = exc.read().decode("utf-8", errors="ignore").strip()[:220]
                    except Exception:
                        pass
                    with self._lock:
                        self._last_error = f"HTTP {exc.code}: {body or exc.reason}"
                except (urllib.error.URLError, TimeoutError, ValueError, KeyError, RuntimeError) as exc:
                    with self._lock:
                        self._last_error = str(exc)

    def maybe_submit(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp_ms: float,
        description: str,
        force: bool = False,
    ) -> bool:
        """Schedule background grounding without blocking; returns True if queued."""
        with self._lock:
            due = force or (timestamp_ms - self._last_submit_ms >= self.interval_ms)
            if not due:
                return False
            if self._busy and not force:
                return False
            self._pending = (frame_bgr.copy(), int(frame_idx), float(timestamp_ms), description)
            self._last_submit_ms = float(timestamp_ms)
            self._event.set()
            return True

    def poll_latest(self) -> Tuple[Optional[GroundingResult], Optional[str]]:
        """Non-blocking fetch and consume of the newest grounding result (if any)."""
        with self._lock:
            res = self._latest_result
            self._latest_result = None
            err = self._last_error
            return res, err

    def close(self) -> None:
        self._stop = True
        self._event.set()
        self._thread.join(timeout=1.0)
