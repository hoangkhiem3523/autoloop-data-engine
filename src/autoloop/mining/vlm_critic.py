"""VLM Critic prompt construction, response parsing, and cross-modal disagreement scoring."""

from __future__ import annotations

import json
import math
import re
from typing import Literal

from autoloop.core.schemas import Box2D
from autoloop.models.base import CriticFeedback, Detection2D

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

_CLASS_SYNONYMS: dict[str, str] = {
    "car": "car",
    "van": "car",
    "suv": "car",
    "sedan": "car",
    "vehicle": "car",
    "automobile": "car",
    "pedestrian": "pedestrian",
    "person": "pedestrian",
    "human": "pedestrian",
    "walker": "pedestrian",
    "cyclist": "cyclist",
    "bicycle": "cyclist",
    "bike": "cyclist",
    "rider": "cyclist",
    "bicyclist": "cyclist",
}


def build_vlm_critic_prompt(canonical_classes: list[str]) -> str:
    """Build a concise JSON-only detection prompt tailored for Qwen2.5-VL."""
    cls_list = ", ".join(canonical_classes)
    return (
        f"Detect all visible road objects belonging to: [{cls_list}]. "
        "Return ONLY a JSON array where each element has keys: "
        '"label" (string), "bbox_2d" ([x1, y1, x2, y2] in [0, 1000] normalized coordinates), '
        'and "confidence" (0.0-1.0). '
        "If none are visible, return []."
    )


def _extract_json_payload(raw_text: str) -> object:
    stripped = raw_text.strip()
    fence = _CODE_FENCE_RE.search(stripped)
    candidate = fence.group(1).strip() if fence else stripped
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # Robust scan via raw_decode so preamble footnotes (e.g. "Note [1]: [...]") do not shadow output
    decoder = json.JSONDecoder()
    fallback_obj: object | None = None
    for idx, ch in enumerate(candidate):
        if ch not in ("[", "{"):
            continue
        try:
            obj, _ = decoder.raw_decode(candidate, idx)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list) and (not obj or any(isinstance(el, dict) for el in obj)):
            return obj
        if isinstance(obj, dict) and ("detections" in obj or "objects" in obj):
            return obj
        if fallback_obj is None and isinstance(obj, (list, dict)):
            fallback_obj = obj
    if fallback_obj is not None:
        return fallback_obj
    raise json.JSONDecodeError("No valid JSON array or object found", candidate, 0)


def _map_label(raw_label: str, allowed: set[str]) -> str | None:
    norm = raw_label.strip().lower()
    if norm in allowed:
        return norm
    mapped = _CLASS_SYNONYMS.get(norm)
    if mapped and mapped in allowed:
        return mapped
    return None


def _safe_confidence(raw_value: object, default: float = 0.8) -> float:
    try:
        val = float(raw_value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return min(1.0, max(0.0, val))


def parse_vlm_response(
    raw_text: str,
    img_w: int,
    img_h: int,
    canonical_classes: list[str],
    coord_mode: Literal["auto", "qwen1000", "pixel"] = "auto",
) -> list[Detection2D]:
    """Parse VLM JSON detections into canonical pixel-space Detection2D objects."""
    payload = _extract_json_payload(raw_text)
    if isinstance(payload, dict):
        items = payload.get("detections") or payload.get("objects") or []
    elif isinstance(payload, list):
        items = payload
    else:
        return []

    allowed = {c.lower() for c in canonical_classes}
    raw_entries: list[tuple[str, float, list[float]]] = []
    max_coord = 0.0

    for item in items:
        if not isinstance(item, dict):
            continue
        label_raw = str(item.get("label") or item.get("class") or "")
        mapped = _map_label(label_raw, allowed)
        if mapped is None:
            continue
        coords = item.get("bbox_2d") or item.get("bbox")
        if not isinstance(coords, list) or len(coords) != 4:
            continue
        try:
            vals = [float(v) for v in coords]
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in vals):
            continue
        max_coord = max(max_coord, max(vals))
        conf = _safe_confidence(item.get("confidence", item.get("score", 0.8)))
        raw_entries.append((mapped, conf, vals))

    scale_from_1000 = coord_mode == "qwen1000" or (
        coord_mode == "auto" and max_coord <= 1000.0 and max(img_w, img_h) > 1000
    )

    detections: list[Detection2D] = []
    for mapped, conf, vals in raw_entries:
        x1, y1, x2, y2 = vals
        if scale_from_1000:
            x1 = x1 * img_w / 1000.0
            x2 = x2 * img_w / 1000.0
            y1 = y1 * img_h / 1000.0
            y2 = y2 * img_h / 1000.0

        x1 = max(0.0, min(float(img_w), x1))
        x2 = max(0.0, min(float(img_w), x2))
        y1 = max(0.0, min(float(img_h), y1))
        y2 = max(0.0, min(float(img_h), y2))
        box = Box2D(x1=x1, y1=y1, x2=x2, y2=y2)
        if not box.is_valid:
            continue
        detections.append(Detection2D(canonical_class=mapped, score=conf, box2d=box))
    return detections


def compute_cross_modal_disagreement(
    frame_id: int,
    student_dets: list[Detection2D],
    vlm_dets: list[Detection2D],
    iou_threshold: float = 0.45,
) -> CriticFeedback:
    """Compare student predictions vs VLM critic boxes with greedy 1-to-1 IoU matching."""
    if not student_dets and not vlm_dets:
        return CriticFeedback(
            frame_id=frame_id,
            proposed_boxes=[],
            disagreement_score=0.0,
            rationale="full agreement (no objects)",
            raw_response={
                "matched_same_class": 0,
                "class_mismatches": 0,
                "vlm_only_misses": 0,
                "student_only_ghosts": 0,
            },
        )

    pairs: list[tuple[float, int, int]] = []
    for si, sd in enumerate(student_dets):
        for vi, vd in enumerate(vlm_dets):
            iou = sd.box2d.iou(vd.box2d)
            if iou >= iou_threshold:
                pairs.append((iou, si, vi))
    pairs.sort(key=lambda x: -x[0])

    matched_s: set[int] = set()
    matched_v: set[int] = set()
    same_class = 0
    class_mismatch = 0

    for _, si, vi in pairs:
        if si in matched_s or vi in matched_v:
            continue
        matched_s.add(si)
        matched_v.add(vi)
        if student_dets[si].canonical_class == vlm_dets[vi].canonical_class:
            same_class += 1
        else:
            class_mismatch += 1

    vlm_only = len(vlm_dets) - len(matched_v)
    student_only = len(student_dets) - len(matched_s)
    denom = len(student_dets) + len(vlm_dets)
    f1_same = (2.0 * same_class / denom) if denom > 0 else 1.0
    disagreement = round(min(1.0, max(0.0, 1.0 - f1_same)), 4)

    parts: list[str] = []
    if vlm_only > 0:
        parts.append(f"{vlm_only} VLM-only miss(es)")
    if student_only > 0:
        parts.append(f"{student_only} student-only ghost(s)")
    if class_mismatch > 0:
        parts.append(f"{class_mismatch} class mismatch(es)")
    rationale = ", ".join(parts) if parts else "full agreement"

    return CriticFeedback(
        frame_id=frame_id,
        proposed_boxes=vlm_dets,
        disagreement_score=disagreement,
        rationale=rationale,
        raw_response={
            "matched_same_class": same_class,
            "class_mismatches": class_mismatch,
            "vlm_only_misses": vlm_only,
            "student_only_ghosts": student_only,
        },
    )
