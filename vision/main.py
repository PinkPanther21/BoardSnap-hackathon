"""
BoardSnap Vision Service  –  FastAPI
=====================================
Owner : Muavia   |   Event : Banana Hacks 2026
Stack : OpenCV  ·  Roboflow Inference API  ·  Microsoft TrOCR (HuggingFace)

Endpoints
---------
  GET  /health
  POST /vision/clean    – perspective rectification + glare suppression
  POST /vision/detect   – Roboflow Inference whiteboard region detector
  POST /vision/ocr      – TrOCR handwriting → typed text per region
  POST /vision/graph    – spatial arrow↔box graph → Mermaid diagram

Environment variables
---------------------
  ROBOFLOW_API_KEY          (shared by the detector and OCR workflows)
  ROBOFLOW_WORKFLOW_URL     (hosted region-detection workflow)
  ROBOFLOW_OCR_WORKFLOW_URL (Qwen-VL OCR workflow; configured by default)
  ROBOFLOW_MODEL_ID         (detector log label)

Run
---
  pip install -r requirements.txt
  uvicorn main:app --port 8000 --reload
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
import re
import textwrap
import time
import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("boardsnap.vision")

# Load Vision-local settings without overriding variables already set by the shell.
load_dotenv(Path(__file__).with_name(".env"), override=False)

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="BoardSnap Vision Service", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── env ───────────────────────────────────────────────────────────────────────
ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY", "")
ROBOFLOW_MODEL_ID = os.environ.get("ROBOFLOW_MODEL_ID", "whiteboard-ctvgi/1")
ROBOFLOW_WORKFLOW_URL = os.environ.get("ROBOFLOW_WORKFLOW_URL", "").strip()
ROBOFLOW_OCR_WORKFLOW_URL = os.environ.get(
    "ROBOFLOW_OCR_WORKFLOW_URL",
    "https://serverless.roboflow.com/moyeon-abrar/workflows/qwen-vl",
).strip()
ALLOW_DEMO_DETECTOR_FALLBACK = os.environ.get("ALLOW_DEMO_DETECTOR_FALLBACK", "").lower() == "true"
TROCR_MODEL_ID = os.environ.get("TROCR_MODEL_ID", "microsoft/trocr-base-handwritten")

# ── lazy TrOCR loader (loaded once on first call) ─────────────────────────────
_trocr_processor = None
_trocr_model = None

def _get_trocr():
    global _trocr_processor, _trocr_model
    if _trocr_processor is None:
        log.info("Loading TrOCR model (%s) …", TROCR_MODEL_ID)
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        _trocr_processor = TrOCRProcessor.from_pretrained(TROCR_MODEL_ID)
        _trocr_model = VisionEncoderDecoderModel.from_pretrained(TROCR_MODEL_ID)
        _trocr_model.eval()
        log.info("TrOCR loaded.")
    return _trocr_processor, _trocr_model


# ═════════════════════════════════════════════════════════════════════════════
#  PYDANTIC MODELS
# ═════════════════════════════════════════════════════════════════════════════

class RegionItem(BaseModel):
    id: str
    type: str          # text | box | circle | arrow | table
    box: List[float]   # [x%, y%, w%, h%] – normalised 0–100
    label: Optional[str] = None
    confidence: float


class CleanResponse(BaseModel):
    status: str
    quality: float
    isQualityPass: bool
    cleanImageB64: str          # base64 PNG of the cleaned board
    metrics: Dict[str, str]


class DetectResponse(BaseModel):
    regions: List[RegionItem]


class OCRResponse(BaseModel):
    regions: List[Dict[str, Any]]


class GraphResponse(BaseModel):
    nodes: List[Dict[str, str]]
    edges: List[Dict[str, str]]
    mermaid: str


# ═════════════════════════════════════════════════════════════════════════════
#  HELPERS – IMAGE CLEANING (OpenCV)
# ═════════════════════════════════════════════════════════════════════════════

def _pil_to_cv(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _cv_to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def _cv_to_b64(img: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf.tobytes()).decode()


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Warp perspective to a top-down rectangle view."""
    rect = _order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array(
        [[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]],
        dtype="float32",
    )
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))


def _is_valid_board_quad(pts: np.ndarray, img_w: int, img_h: int) -> bool:
    """Reject tiny, collapsed, or severely skewed quadrilaterals before warping."""
    rect = _order_points(pts)
    (tl, tr, br, bl) = rect

    # Ensure 4 distinct vertices (ties in sum/diff collapse a quad into a sliver).
    if len({(round(float(x), 1), round(float(y), 1)) for x, y in rect}) < 4:
        return False

    top_w = float(np.linalg.norm(tr - tl))
    bottom_w = float(np.linalg.norm(br - bl))
    left_h = float(np.linalg.norm(bl - tl))
    right_h = float(np.linalg.norm(br - tr))

    min_w = 0.35 * img_w
    min_h = 0.35 * img_h
    if min(top_w, bottom_w) < min_w or min(left_h, right_h) < min_h:
        return False

    # Require reasonable interior angles (45°–135°) at all four corners.
    edges = [
        (tr - tl, bl - tl),
        (tl - tr, br - tr),
        (tr - br, bl - br),
        (tl - bl, br - bl),
    ]
    for v1, v2 in edges:
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom == 0:
            return False
        cos_angle = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        angle = math.degrees(math.acos(cos_angle))
        if angle < 45.0 or angle > 135.0:
            return False

    return True


def _find_board_corners(img: np.ndarray) -> Optional[np.ndarray]:
    """
    Try to find a large, convex quadrilateral board contour.
    Returns 4 corner points or None if no valid board perimeter is found.
    """
    img_h, img_w = img.shape[:2]
    img_area = float(img_h * img_w)
    if img_area <= 0:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 75, 200)
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    for c in contours:
        if cv2.contourArea(c) < 0.25 * img_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        pts = approx.reshape(4, 2).astype("float32")
        if _is_valid_board_quad(pts, img_w, img_h):
            return pts
    return None


def _suppress_glare(img: np.ndarray) -> np.ndarray:
    """
    Suppress large blown-out specular glare spots without erasing nearby ink.
    Only inpaints contiguous hotspots >= 0.5% of the image area at brightness > 250,
    and masks out dark pixels so handwriting strokes are preserved.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_area = gray.size
    if img_area == 0:
        return img

    _, raw_mask = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask)
    min_glare_area = max(100, int(0.005 * img_area))

    glare_mask = np.zeros_like(raw_mask)
    for label_idx in range(1, num_labels):
        if stats[label_idx, cv2.CC_STAT_AREA] >= min_glare_area:
            glare_mask[labels == label_idx] = 255

    if not np.any(glare_mask):
        return img

    # Expand slightly to cover glare halos, but never overwrite dark handwriting ink.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    glare_mask = cv2.dilate(glare_mask, kernel, iterations=1)
    glare_mask[gray < 180] = 0
    if not np.any(glare_mask):
        return img

    return cv2.inpaint(img, glare_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)


def _enhance_contrast(img: np.ndarray) -> np.ndarray:
    """Gentle CLAHE local contrast enhancement preserving crisp whiteboard ink."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def _laplacian_sharpness(img: np.ndarray) -> float:
    """Return Laplacian variance as a sharpness score (higher = sharper)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def clean_whiteboard(raw_bytes: bytes) -> Tuple[np.ndarray, dict]:
    """
    Full cleaning pipeline:
      1. Perspective rectification (board corner detection + warp)
      2. Glare suppression (inpainting bright spots)
      3. Contrast enhancement (CLAHE)
      4. Quality scoring (Laplacian sharpness)
    Returns (cleaned_image_bgr, metrics_dict).
    """
    nparr = np.frombuffer(raw_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")

    h, w = img.shape[:2]
    metrics: dict = {}
    perspective_applied = False

    # 1. Perspective rectification
    corners = _find_board_corners(img)
    if corners is not None:
        try:
            img = _four_point_transform(img, corners)
            perspective_applied = True
            # Estimate skew angle (angle of top edge)
            tl, tr = corners[np.argmin(corners.sum(axis=1))], corners[np.argmin(np.diff(corners, axis=1))]
            angle_deg = math.degrees(math.atan2(tr[1] - tl[1], tr[0] - tl[0]))
            metrics["perspectiveCorrection"] = f"Rectified ({angle_deg:+.1f}° skew)"
        except Exception:
            metrics["perspectiveCorrection"] = "Skipped (warp failed)"
    else:
        metrics["perspectiveCorrection"] = "Not needed (board fills frame)"

    # 2. Glare suppression
    before_mean = float(cv2.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))[0])
    img = _suppress_glare(img)
    after_mean = float(cv2.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))[0])
    glare_delta = abs(before_mean - after_mean)
    metrics["glareSuppressed"] = (
        f"High (Δ{glare_delta:.1f} px brightness)" if glare_delta > 5 else "Low (minimal glare)"
    )

    # 3. Contrast boost
    before_std = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).std())
    img = _enhance_contrast(img)
    after_std = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).std())
    contrast_pct = ((after_std - before_std) / max(before_std, 1)) * 100
    metrics["contrastBoost"] = f"{contrast_pct:+.0f}% (CLAHE)"

    # 4. Quality score
    sharpness = _laplacian_sharpness(img)
    # Normalise: 100+ variance → quality 1.0, below 20 → fail
    quality = min(1.0, sharpness / 150.0)
    metrics["textConfidence"] = f"{quality * 100:.1f}%"

    return img, metrics, quality


# ═════════════════════════════════════════════════════════════════════════════
#  HELPERS – ROBOFLOW INFERENCE
# ═════════════════════════════════════════════════════════════════════════════


def _roboflow_detect(image_b64: str, model_id: str, api_key: str) -> List[RegionItem]:
    """Call the BoardSnap YOLO-World workflow on Roboflow."""
    import requests

    if not ROBOFLOW_WORKFLOW_URL:
        raise ValueError("ROBOFLOW_WORKFLOW_URL is missing from vision/.env")
    if not api_key:
        raise ValueError("ROBOFLOW_API_KEY is missing from vision/.env")

    # Remove an optional image data-URL prefix, if present.
    if image_b64.startswith("data:") and "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]

    payload = {
        "inputs": {
            "image": {
                "type": "base64",
                "value": image_b64,
            },
            "classes": "box, arrow, diamond, whiteboard, handwriting",
        }
    }

    resp = requests.post(
        ROBOFLOW_WORKFLOW_URL,
        json=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        timeout=60,
    )

    if not resp.ok:
        log.error(
            "YOLO-World workflow HTTP %s: %s",
            resp.status_code,
            resp.text[:1000],
        )

    resp.raise_for_status()
    data = resp.json()
    log.info("Roboflow workflow response received for %s", model_id)
    # Workflow results may nest predictions inside "predictions".
    outputs = data.get("outputs", [])

    if outputs and isinstance(outputs[0], dict):
        result = outputs[0].get("predictions", {})
    else:
        result = data.get("predictions", data)

    if isinstance(result, dict):
        img_info = result.get("image", {})
        predictions = result.get("predictions", [])
    else:
        img_info = data.get("image", {})
        predictions = result

    if not isinstance(predictions, list):
        raise ValueError("Roboflow workflow response is missing a predictions list")
    log.info("YOLO-World prediction count: %s", len(predictions))

    img_w = img_info.get("width", 1) or 1
    img_h = img_info.get("height", 1) or 1
    if img_w <= 0 or img_h <= 0:
        raise ValueError("Roboflow workflow returned invalid image dimensions")

    type_map = {
        "whiteboard": "box",
        "box": "box",
        "handwriting": "text",
        "text": "text",
        "arrow": "arrow",
        "diamond": "diamond",
    }

    regions: List[RegionItem] = []

    for i, pred in enumerate(predictions):
        confidence = float(pred.get("confidence", 0))
        if confidence < 0.15:
            continue
        class_name = pred.get("class", "text").lower()

        cx = float(pred["x"])
        cy = float(pred["y"])
        pw = float(pred["width"])
        ph = float(pred["height"])

        x1 = min(100.0, max(0.0, (cx - pw / 2) / img_w * 100))
        y1 = min(100.0, max(0.0, (cy - ph / 2) / img_h * 100))
        x2 = min(100.0, max(x1, (cx + pw / 2) / img_w * 100))
        y2 = min(100.0, max(y1, (cy + ph / 2) / img_h * 100))
        if x2 <= x1 or y2 <= y1:
            continue

        regions.append(
            RegionItem(
                id=f"r{i + 1}",
                type=type_map.get(class_name, "text"),
                box=[
                    round(x1, 2),
                    round(y1, 2),
                    round(x2 - x1, 2),
                    round(y2 - y1, 2),
                ],
                label=class_name.title(),
                confidence=round(confidence, 3),
            )
        )

    log.info("YOLO-World detected %s regions", len(regions))
    return regions


def _fallback_regions(reason: str) -> List[RegionItem]:
    """Return hardcoded demo regions when hosted detection is unavailable."""
    log.warning("%s – using fallback demo regions.", reason)
    return [
        RegionItem(id="r1", type="text",  box=[5,  5,  40, 10], label="Distributed Event Pipeline", confidence=0.96),
        RegionItem(id="r2", type="box",   box=[5,  25, 22, 14], label="API Gateway",                confidence=0.94),
        RegionItem(id="r3", type="arrow", box=[28, 30, 14,  5], label="Arrow",                      confidence=0.91),
        RegionItem(id="r4", type="box",   box=[43, 23, 22, 18], label="Kafka / Redis",              confidence=0.95),
        RegionItem(id="r5", type="arrow", box=[66, 30, 14,  5], label="Arrow",                      confidence=0.89),
        RegionItem(id="r6", type="box",   box=[81, 21, 18, 22], label="Worker Pool",                confidence=0.92),
        RegionItem(id="r7", type="arrow", box=[54, 42,  5, 18], label="Arrow",                      confidence=0.87),
        RegionItem(id="r8", type="box",   box=[43, 61, 22, 16], label="Dead Letter Queue",          confidence=0.93),
        RegionItem(id="r9", type="text",  box=[5,  52, 33, 36], label="Key Requirements",           confidence=0.95),
    ]


# ═════════════════════════════════════════════════════════════════════════════
#  HELPERS – TrOCR
# ═════════════════════════════════════════════════════════════════════════════

def _trocr_read(crop: Image.Image) -> str:
    """Run TrOCR on a cropped PIL image, return the transcribed text."""
    import torch

    processor, model = _get_trocr()
    pixel_values = processor(images=crop.convert("RGB"), return_tensors="pt").pixel_values
    with torch.inference_mode():
        generated_ids = model.generate(pixel_values, max_new_tokens=128)
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()


_easyocr_reader = None


def _get_easyocr_reader():
    """Load EasyOCR once and reuse it."""
    global _easyocr_reader

    if _easyocr_reader is None:
        import easyocr
        _easyocr_reader = easyocr.Reader(["en"], gpu=False)

    return _easyocr_reader


def _split_text_lines(crop: Image.Image) -> List[Image.Image]:
    """Split a text block into line crops for TrOCR's line-oriented recognizer."""
    gray = cv2.cvtColor(np.array(crop.convert("RGB")), cv2.COLOR_RGB2GRAY)
    if gray.size == 0:
        return [crop]

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ink = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )
    ink = cv2.morphologyEx(
        ink,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    )

    height, width = ink.shape
    row_counts = np.count_nonzero(ink, axis=1)
    active_rows = np.flatnonzero(row_counts >= max(2, round(width * 0.005)))
    if active_rows.size == 0:
        return [crop]

    max_row_gap = max(1, min(4, height // 100))
    groups: List[Tuple[int, int]] = []
    start = previous = int(active_rows[0])
    for row_value in active_rows[1:]:
        row = int(row_value)
        if row - previous > max_row_gap + 1:
            groups.append((start, previous))
            start = row
        previous = row
    groups.append((start, previous))

    min_line_height = max(3, round(height * 0.02))
    line_crops: List[Image.Image] = []
    pad_x = max(2, round(width * 0.01))
    pad_y = max(2, round(height * 0.01))
    for top, bottom in groups:
        if bottom - top + 1 < min_line_height:
            continue
        columns = np.flatnonzero(np.any(ink[top:bottom + 1], axis=0))
        if columns.size == 0:
            continue
        left = max(0, int(columns[0]) - pad_x)
        right = min(width, int(columns[-1]) + 1 + pad_x)
        line_top = max(0, top - pad_y)
        line_bottom = min(height, bottom + 1 + pad_y)
        line_crops.append(crop.crop((left, line_top, right, line_bottom)))

    return line_crops if len(line_crops) > 1 else [crop]



def _ocr_regions(
    regions: List[Dict[str, Any]],
    image_b64: str,
) -> List[Dict[str, Any]]:
    """Detect and read text directly from the original whiteboard image."""
    img_bytes = base64.b64decode(image_b64)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img_w, img_h = pil_img.size

    reader = _get_easyocr_reader()
    # Improve contrast and enlarge handwriting before OCR.
    img = np.array(pil_img)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    upscaled = cv2.resize(
        enhanced,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC,
    )
    results = reader.readtext(
        upscaled,
        detail=1,
        paragraph=False,
    )

    # Keep Roboflow's shapes, but replace its text detections.
    regions = [r for r in regions if r.get("type") != "text"]

    added = 0
    for bbox, text, confidence in results:
        text = text.strip()
        log.info("EasyOCR result: %r (confidence=%.3f)", text, confidence)
        # Ignore empty or very low-confidence OCR results.
        if not text or confidence < 0.15:
            continue

        xs = [point[0] for point in bbox]
        ys = [point[1] for point in bbox]

        x1 = max(0.0, min(100.0, min(xs) / img_w * 100))
        y1 = max(0.0, min(100.0, min(ys) / img_h * 100))
        x2 = max(x1, min(100.0, max(xs) / img_w * 100))
        y2 = max(y1, min(100.0, max(ys) / img_h * 100))

        if x2 <= x1 or y2 <= y1:
            continue

        added += 1
        regions.append({
            "id": f"ocr_{added}",
            "type": "text",
            "box": [
                round(x1, 2),
                round(y1, 2),
                round(x2 - x1, 2),
                round(y2 - y1, 2),
            ],
            "label": text,
            "text": text,
            "confidence": round(float(confidence), 3),
        })

    log.info("EasyOCR detected %s text regions", added)
    return regions


def _extract_workflow_text(value: Any) -> Optional[str]:
    """Extract recognized text from common Roboflow Workflow output shapes."""
    if isinstance(value, str):
        return value.strip()

    if isinstance(value, list):
        texts = [
            text
            for text in (_extract_workflow_text(item) for item in value)
            if text
        ]
        return "\n".join(texts)

    if isinstance(value, dict):
        for key in (
            "text",
            "output",
            "answer",
            "result",
            "response",
            "transcription",
            "recognized_text",
            "predictions",
            "qwen_vl_output",
        ):
            if key in value:
                text = _extract_workflow_text(value[key])
                if text is not None:
                    return text

    return None


def _roboflow_ocr_text(image_b64: str, api_key: str) -> str:
    """Send a complete board image to the configured Roboflow OCR workflow."""
    import requests

    if not ROBOFLOW_OCR_WORKFLOW_URL:
        raise ValueError("ROBOFLOW_OCR_WORKFLOW_URL is empty")
    if not api_key:
        raise ValueError("ROBOFLOW_API_KEY is missing")

    if image_b64.startswith("data:") and "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]

    authorization_header = "Bearer " + api_key
    response = requests.post(
        ROBOFLOW_OCR_WORKFLOW_URL,
        json={
            "inputs": {
                "image": {
                    "type": "base64",
                    "value": image_b64,
                },
            },
        },
        headers={
            "Authorization": authorization_header,
            "Content-Type": "application/json",
        },
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    text = _extract_workflow_text(data.get("outputs", data))
    if text is None:
        raise ValueError("Roboflow OCR workflow response did not contain text")
    return text


def _roboflow_ocr_regions(
    regions: List[Dict[str, Any]],
    image_b64: str,
    api_key: str,
) -> List[Dict[str, Any]]:
    """OCR the full board once and retain detector regions for diagram shapes."""
    updated_regions = [dict(region) for region in regions]
    text = _roboflow_ocr_text(image_b64, api_key)
    if text:
        updated_regions = [
            region for region in updated_regions
            if region.get("type") != "transcription"
        ]
        updated_regions.append({
            "id": "qwen-vl-transcription",
            "type": "transcription",
            "box": [0, 0, 100, 100],
            "label": "Full-board OCR",
            "text": text,
        })

    return updated_regions



# ═════════════════════════════════════════════════════════════════════════════
#  HELPERS – SPATIAL GRAPH BUILDER
# ═════════════════════════════════════════════════════════════════════════════

def _box_center(box: List[float]) -> Tuple[float, float]:
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def _distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _split_transcript_items(transcript: str) -> List[str]:
    """Split a transcript into readable steps while preserving explicit line breaks."""
    items: List[str] = []
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if len(line) > 100:
            parts = [part.strip() for part in re.split(r"(?=\s+\d+[).]\s+)", line) if part.strip()]
            items.extend(parts)
        else:
            items.append(line)
    return items


def _format_mermaid_label(text: str, wrap_width: int = 42) -> str:
    """Escape quotes and wrap long text lines so Mermaid nodes stay readable."""
    normalized = text.replace('"', "'").replace("\r\n", "\n").replace("\r", "\n")
    wrapped_lines: List[str] = []
    for raw_line in normalized.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if len(line) <= wrap_width:
            wrapped_lines.append(line)
        else:
            wrapped_lines.extend(
                textwrap.wrap(
                    line,
                    width=wrap_width,
                    break_long_words=False,
                    break_on_hyphens=False,
                )
            )
    return "<br/>".join(wrapped_lines)


def _build_graph(regions: List[Dict[str, Any]]) -> Tuple[list, list, str]:
    """
    Build a flowchart from Qwen's reading-order transcript when available;
    otherwise connect detected arrows to the nearest shapes.
    """
    transcriptions = [
        region.get("text", "")
        for region in regions
        if region.get("type") == "transcription"
    ]
    transcript = next((text for text in transcriptions if isinstance(text, str) and text.strip()), "")
    if transcript:
        lines = _split_transcript_items(transcript)
        nodes = [
            {"id": f"N{i}", "label": line, "shape": "box"}
            for i, line in enumerate(lines)
        ]
        edges = [
            {"from": nodes[i]["id"], "to": nodes[i + 1]["id"], "label": ""}
            for i in range(len(nodes) - 1)
        ]

        mermaid_lines = ["graph TD"]
        for node in nodes:
            label = _format_mermaid_label(node["label"])
            mermaid_lines.append(f'    {node["id"]}["{label}"]')
        for edge in edges:
            mermaid_lines.append(f'    {edge["from"]} --> {edge["to"]}')

        return nodes, edges, "\n".join(mermaid_lines)

    shapes = [r for r in regions if r["type"] in ("box", "text", "parallelogram", "diamond")]
    arrows = [r for r in regions if r["type"] == "arrow"]

    # Assign clean IDs to shapes
    node_id_map: Dict[str, str] = {}
    nodes = []
    for i, s in enumerate(shapes):
        nid = f"N{i}"
        node_id_map[s["id"]] = nid
        label = s.get("text") or s.get("label") or f"Node {i}"
        shape_type = s["type"]
        nodes.append({"id": nid, "label": label, "shape": shape_type})

    edges = []
    for arrow in arrows:
        acx, acy = _box_center(arrow["box"])

        if len(shapes) < 2:
            continue

        # Find the two closest shapes to the arrow
        dists = sorted(shapes, key=lambda s: _distance(_box_center(s["box"]), (acx, acy)))
        src = dists[0]
        dst = dists[1] if len(dists) > 1 else None

        if dst:
            edge_label = arrow.get("text") or arrow.get("label") or ""
            edges.append({
                "from": node_id_map[src["id"]],
                "to": node_id_map[dst["id"]],
                "label": edge_label,
            })

    # Build Mermaid
    mermaid_lines = ["graph LR"]
    for n in nodes:
        label = _format_mermaid_label(n["label"])
        shape = n["shape"]
        if shape == "diamond":
            mermaid_lines.append(f'    {n["id"]}{{"{label}"}}')
        elif shape == "parallelogram":
            mermaid_lines.append(f'    {n["id"]}[/"{label}"/]')
        else:
            mermaid_lines.append(f'    {n["id"]}["{label}"]')

    for e in edges:
        lbl = e["label"]
        if lbl:
            mermaid_lines.append(f'    {e["from"]} -->|"{lbl}"| {e["to"]}')
        else:
            mermaid_lines.append(f'    {e["from"]} --> {e["to"]}')

    mermaid = "\n".join(mermaid_lines)
    return nodes, edges, mermaid


# ═════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ═════════════════════════════════════════════════════════════════════════════

@app.get("/health")
def health():
    roboflow_ocr_configured = bool(ROBOFLOW_API_KEY and ROBOFLOW_OCR_WORKFLOW_URL)
    return {
        "status": "ok",
        "service": "BoardSnap Vision & ML Service",
        "detector": {
            "provider": "Roboflow Hosted Workflow (YOLO-World)",
            "configured": bool(ROBOFLOW_API_KEY and ROBOFLOW_WORKFLOW_URL),
            "fallback_enabled": ALLOW_DEMO_DETECTOR_FALLBACK,
        },
        "ocr": {
            "provider": "Roboflow Qwen-VL" if roboflow_ocr_configured else "EasyOCR fallback",
            "workflow_configured": roboflow_ocr_configured,
            "dependencies_installed": bool(
                importlib.util.find_spec("torch")
                and importlib.util.find_spec("transformers")
            ),
            "model_loaded": _trocr_model is not None,
        },
        "trocr_loaded": _trocr_processor is not None,
    }


# ── /vision/clean ─────────────────────────────────────────────────────────────
@app.post("/vision/clean")
async def clean_image(file: UploadFile = File(...)):
    """
    1. Detect whiteboard corners  →  perspective warp  →  glare inpainting
    2. CLAHE contrast enhancement
    3. Laplacian sharpness quality gate (threshold 0.40)
    Returns base64-encoded cleaned PNG + quality metrics.
    """
    t0 = time.time()
    raw = await file.read()

    try:
        cleaned_cv, metrics, quality = clean_whiteboard(raw)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Image processing failed: {exc}")

    is_pass = quality >= 0.40
    b64 = _cv_to_b64(cleaned_cv)

    metrics["processingMs"] = f"{(time.time() - t0)*1000:.0f} ms"

    return {
        "status": "success",
        "quality": round(quality, 4),
        "isQualityPass": is_pass,
        "cleanImageB64": b64,
        "metrics": metrics,
    }


# ── /vision/detect ────────────────────────────────────────────────────────────
@app.post("/vision/detect")
async def detect_regions(
    file: UploadFile = File(None),
    clean_image_b64: str = Form(None),
):
    """
    Accepts either:
      - multipart file upload  (raw or cleaned image)
      - clean_image_b64        (base64 string from /vision/clean response)

    Calls the configured Roboflow hosted workflow. Demo regions are only
    returned when ALLOW_DEMO_DETECTOR_FALLBACK=true is explicitly set.
    """
    if file is not None:
        raw = await file.read()
        image_b64 = base64.b64encode(raw).decode()
    elif clean_image_b64:
        image_b64 = clean_image_b64
    else:
        raise HTTPException(status_code=422, detail="Provide file or clean_image_b64")

    if not ROBOFLOW_API_KEY or not ROBOFLOW_WORKFLOW_URL:
        if ALLOW_DEMO_DETECTOR_FALLBACK:
            regions = _fallback_regions("Roboflow detector is not configured")
            return {"regions": [r.model_dump() for r in regions], "source": "demo-fallback"}
        raise HTTPException(
            status_code=503,
            detail="Detector is not configured. Set ROBOFLOW_API_KEY and ROBOFLOW_WORKFLOW_URL in vision/.env.",
        )

    try:
        regions = _roboflow_detect(image_b64, ROBOFLOW_MODEL_ID, ROBOFLOW_API_KEY)
    except Exception as exc:
        if ALLOW_DEMO_DETECTOR_FALLBACK:
            regions = _fallback_regions(f"Roboflow request failed ({type(exc).__name__})")
            return {"regions": [r.model_dump() for r in regions], "source": "demo-fallback"}
        log.exception("Roboflow workflow inference failed")
        raise HTTPException(status_code=502, detail="Roboflow detector inference failed.") from exc

    return {"regions": [r.model_dump() for r in regions], "source": "roboflow"}


# ── /vision/ocr ───────────────────────────────────────────────────────────────
@app.post("/vision/ocr")
async def read_text_regions(
    regions_json: str = Form(...),
    clean_image_b64: str = Form(...),
):
    """
    For every text/shape region, crop the cleaned image and run Roboflow OCR
    when configured; otherwise use the local OCR implementation.
    Returns updated regions with 'text' field populated.
    """
    try:
        regions: List[Dict[str, Any]] = json.loads(regions_json)
    except json.JSONDecodeError:
        raise HTTPException(status_code=422, detail="regions_json must be valid JSON")

    if not clean_image_b64:
        raise HTTPException(status_code=422, detail="clean_image_b64 is required for OCR")

    if ROBOFLOW_API_KEY and ROBOFLOW_OCR_WORKFLOW_URL:
        try:
            regions = _roboflow_ocr_regions(
                regions,
                clean_image_b64,
                ROBOFLOW_API_KEY,
            )
        except Exception as exc:
            log.exception("Roboflow Qwen-VL OCR failed to process the submitted regions")
            raise HTTPException(
                status_code=502,
                detail="Roboflow OCR inference failed.",
            ) from exc

        return {"regions": regions, "model": "Roboflow Qwen-VL"}

    if not importlib.util.find_spec("torch") or not importlib.util.find_spec("transformers"):
        raise HTTPException(
            status_code=503,
            detail="OCR dependencies are not installed. Install vision/requirements.txt.",
        )

    try:
        regions = _ocr_regions(regions, clean_image_b64)
    except Exception as exc:
        log.exception("TrOCR failed to process the submitted regions")
        raise HTTPException(
            status_code=503,
            detail="Handwriting OCR failed to load or process the image.",
        ) from exc

    return {"regions": regions, "model": TROCR_MODEL_ID}


# ── /vision/graph ─────────────────────────────────────────────────────────────
@app.post("/vision/graph")
async def build_diagram_graph(regions_json: str = Form(...)):
    """
    Spatial graph builder:
    - Assign node IDs to all box/text/shape regions
    - Connect each arrow to its two nearest shapes (source → target)
    - Generate valid Mermaid LR graph markdown
    """
    try:
        regions: List[Dict[str, Any]] = json.loads(regions_json)
    except json.JSONDecodeError:
        raise HTTPException(status_code=422, detail="regions_json must be valid JSON")

    nodes, edges, mermaid = _build_graph(regions)

    # If graph is empty (e.g. no shapes detected), return a sensible default
    if not nodes:
        mermaid = (
            'graph LR\n'
            '    A["Whiteboard content detected"]\n'
            '    A --> B["Review regions and re-run"]\n'
        )

    return {"nodes": nodes, "edges": edges, "mermaid": mermaid}


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
