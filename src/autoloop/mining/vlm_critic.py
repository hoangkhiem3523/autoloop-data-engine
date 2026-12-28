"""VLM Critic prompt construction, response parsing, and cross-modal disagreement scoring."""

from __future__ import annotations

import base64
import json
import math
import mimetypes
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal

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


def resolve_vlm_coord_mode(model_name: str) -> Literal["auto", "qwen1000", "pixel"]:
    """Choose default bbox coordinate mode based on known VLM family conventions (ADR-013)."""
    lower = model_name.lower()
    if "qwen2.5-vl" in lower or "qwen2_5_vl" in lower:
        return "pixel"
    if "qwen2-vl" in lower or "qwen2_vl" in lower:
        return "qwen1000"
    return "auto"


def build_vlm_critic_prompt(
    canonical_classes: list[str],
    include_qc_guideline: bool = True,
    coord_mode: Literal["auto", "qwen1000", "pixel"] = "auto",
) -> str:
    """Build a concise JSON-only detection prompt aligned with docs/qc_guideline.md."""
    cls_list = ", ".join(canonical_classes)
    coord_desc = (
        '"bbox_2d" ([x1, y1, x2, y2] in absolute image pixel coordinates)'
        if coord_mode == "pixel"
        else '"bbox_2d" ([x1, y1, x2, y2] in [0, 1000] normalized coordinates)'
    )
    base = (
        f"Detect all visible road objects belonging to: [{cls_list}]. "
        "Return ONLY a JSON array where each element has keys: "
        f'"label" (string), {coord_desc}, '
        'and "confidence" (0.0-1.0). '
        "If none are visible, return []."
    )
    if not include_qc_guideline:
        return base
    rules = (
        " QC taxonomy rules (v1.0): "
        "include vans/SUVs/pickups inside 'car'; "
        "label 'cyclist' ONLY when a rider is on the bike using one combined box for rider+bike; "
        "tightly box the visible part of occluded/truncated objects; "
        "IGNORE heavy trucks, trams, trailers, riderless parked bikes, "
        "and tiny distant horizon cars (<25 px tall)."
    )
    return base + rules


def call_openai_compat_vlm(
    image_path: Path,
    prompt: str,
    model: str,
    base_url: str,
    api_key: str,
    timeout: int = 60,
) -> str:
    """Call an OpenAI-compatible Vision Chat Completions endpoint (stdlib urllib only)."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not api_key:
        raise ValueError("API key is empty; set the configured environment variable.")
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    body = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"VLM API HTTP error {exc.code} calling {endpoint}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"VLM API request failed: {exc}") from exc

    choices = payload.get("choices") or []
    if not choices:
        return "[]"
    content = (choices[0].get("message") or {}).get("content", "")
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content)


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
    max_x = 0.0
    max_y = 0.0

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
        max_x = max(max_x, vals[0], vals[2])
        max_y = max(max_y, vals[1], vals[3])
        conf = _safe_confidence(item.get("confidence", item.get("score", 0.8)))
        raw_entries.append((mapped, conf, vals))

    # Avoid mis-scaling Qwen2.5-VL native pixel outputs on ultra-wide frames (e.g. 1242x375)
    # where max_x <= 1000 and max_y <= img_h (ADR-013).
    scale_from_1000 = coord_mode == "qwen1000" or (
        coord_mode == "auto" and max_coord <= 1000.0 and (max_y > img_h or max_x > img_w)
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
    ignore_boxes: list[Box2D] | None = None,
    ignore_ioa_threshold: float = 0.50,
) -> CriticFeedback:
    """Compare student predictions vs VLM critic boxes with greedy 1-to-1 IoU matching.

    Unmatched VLM detections overlapping ``ignore_boxes`` (e.g., KITTI ``DontCare``/``Truck``)
    at ``IoA >= ignore_ioa_threshold`` are excluded from ``vlm_only_misses`` and the
    disagreement denominator (ADR-011).
    """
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
                "vlm_ignored_in_dontcare": 0,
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

    vlm_ignored = 0
    vlm_only = 0
    ign_list = ignore_boxes or []
    for vi, vd in enumerate(vlm_dets):
        if vi in matched_v:
            continue
        if ign_list and any(vd.box2d.ioa(ib) >= ignore_ioa_threshold for ib in ign_list):
            vlm_ignored += 1
        else:
            vlm_only += 1

    student_only = len(student_dets) - len(matched_s)
    effective_vlm_count = len(vlm_dets) - vlm_ignored
    denom = len(student_dets) + effective_vlm_count
    f1_same = (2.0 * same_class / denom) if denom > 0 else 1.0
    disagreement = round(min(1.0, max(0.0, 1.0 - f1_same)), 4)

    parts: list[str] = []
    if vlm_only > 0:
        parts.append(f"{vlm_only} VLM-only miss(es)")
    if student_only > 0:
        parts.append(f"{student_only} student-only ghost(s)")
    if class_mismatch > 0:
        parts.append(f"{class_mismatch} class mismatch(es)")
    if vlm_ignored > 0:
        parts.append(f"{vlm_ignored} ignored in DontCare")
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
            "vlm_ignored_in_dontcare": vlm_ignored,
        },
    )


def was_box_list_misscaled_from_1000(
    boxes: list[dict[str, Any]], img_w: int, img_h: int
) -> bool:
    """Detect Qwen2.5-VL pixel boxes mistakenly scaled by (img_w/1000, img_h/1000) (ADR-013)."""
    if not boxes or img_w <= 0 or img_h <= 0:
        return False
    has_non_int_orig = False
    max_orig_y2 = 0.0
    max_inv_x = 0.0
    max_inv_y = 0.0
    for item in boxes:
        coords = item.get("box2d")
        if not isinstance(coords, (list, tuple)) or len(coords) != 4:
            return False
        try:
            x1, y1, x2, y2 = (float(v) for v in coords)
        except (TypeError, ValueError):
            return False
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return False
        for v in (x1, y1, x2, y2):
            if abs(v - round(v)) > 1e-3:
                has_non_int_orig = True
        inv_x1 = x1 * 1000.0 / img_w
        inv_y1 = y1 * 1000.0 / img_h
        inv_x2 = x2 * 1000.0 / img_w
        inv_y2 = y2 * 1000.0 / img_h
        for iv in (inv_x1, inv_y1, inv_x2, inv_y2):
            if abs(iv - round(iv)) > 1e-2:
                return False
        max_orig_y2 = max(max_orig_y2, y2)
        max_inv_x = max(max_inv_x, inv_x1, inv_x2)
        max_inv_y = max(max_inv_y, inv_y1, inv_y2)

    if max_inv_x > 1000.5 or max_inv_y > img_h + 1.0:
        return False
    return has_non_int_orig or (max_orig_y2 <= img_h * 0.42 < max_inv_y)


def rescale_qwen25_vlm_jsonl(
    vlm_jsonl_path: Path,
    stage1_gate_path: Path,
    output_jsonl_path: Path,
    ignore_boxes_by_key: dict[tuple[str, int], list[Box2D]] | None = None,
) -> dict[str, Any]:
    """Losslessly invert accidentally [0..1000]-scaled Qwen2.5-VL pixel boxes in a JSONL."""
    gate = json.loads(stage1_gate_path.read_text(encoding="utf-8"))
    meta_by_key: dict[tuple[str, int], tuple[int, int, list[Detection2D]]] = {}
    for rec in gate.get("records", []):
        key = (str(rec["seq_id"]), int(rec["frame_id"]))
        iw = int(rec.get("img_w", 1242))
        ih = int(rec.get("img_h", 375))
        sdets: list[Detection2D] = []
        for item in rec.get("student_dets", []):
            b = item["box2d"]
            sdets.append(
                Detection2D(
                    canonical_class=str(item["canonical_class"]),
                    score=float(item.get("score", 0.5)),
                    box2d=Box2D(x1=float(b[0]), y1=float(b[1]), x2=float(b[2]), y2=float(b[3])),
                )
            )
        meta_by_key[key] = (iw, ih, sdets)

    rows_total = 0
    rows_rescaled = 0
    disagree_before_sum = 0.0
    disagree_after_sum = 0.0
    zero_match_before = 0
    zero_match_after = 0
    out_lines: list[str] = []
    ign_map = ignore_boxes_by_key or {}

    for raw_line in vlm_jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        rows_total += 1
        seq_id = str(row["seq_id"])
        frame_id = int(row["frame_id"])
        key = (seq_id, frame_id)
        disagree_before_sum += float(row.get("disagreement_score", 0.0))
        stats_before = row.get("stats") or {}
        if int(stats_before.get("matched_same_class", 0)) == 0:
            zero_match_before += 1

        img_w, img_h, student_dets = meta_by_key.get(key, (1242, 375, []))
        raw_boxes = list(row.get("vlm_boxes") or [])
        if was_box_list_misscaled_from_1000(raw_boxes, img_w, img_h):
            rows_rescaled += 1
            fixed_boxes: list[dict[str, Any]] = []
            vlm_dets: list[Detection2D] = []
            for item in raw_boxes:
                x1, y1, x2, y2 = (float(v) for v in item["box2d"])
                nx1 = max(0.0, min(float(img_w), round(x1 * 1000.0 / img_w, 2)))
                ny1 = max(0.0, min(float(img_h), round(y1 * 1000.0 / img_h, 2)))
                nx2 = max(0.0, min(float(img_w), round(x2 * 1000.0 / img_w, 2)))
                ny2 = max(0.0, min(float(img_h), round(y2 * 1000.0 / img_h, 2)))
                box = Box2D(x1=nx1, y1=ny1, x2=nx2, y2=ny2)
                if not box.is_valid:
                    continue
                cls_name = str(item["canonical_class"])
                sc = _safe_confidence(item.get("score", 0.8))
                fixed_boxes.append(
                    {"canonical_class": cls_name, "score": sc, "box2d": [nx1, ny1, nx2, ny2]}
                )
                vlm_dets.append(Detection2D(canonical_class=cls_name, score=sc, box2d=box))
            fb = compute_cross_modal_disagreement(
                frame_id,
                student_dets,
                vlm_dets,
                ignore_boxes=ign_map.get(key),
            )
            row["vlm_boxes"] = fixed_boxes
            row["disagreement_score"] = fb.disagreement_score
            row["rationale"] = fb.rationale
            row["stats"] = fb.raw_response
            row["coord_rescaled_adr013"] = True

        disagree_after_sum += float(row.get("disagreement_score", 0.0))
        stats_after = row.get("stats") or {}
        if int(stats_after.get("matched_same_class", 0)) == 0:
            zero_match_after += 1
        out_lines.append(json.dumps(row, ensure_ascii=False))

    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_jsonl_path.with_suffix(".jsonl.tmp")
    tmp_path.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    os.replace(tmp_path, output_jsonl_path)

    return {
        "rows_total": rows_total,
        "rows_rescaled": rows_rescaled,
        "mean_disagree_before": round(disagree_before_sum / rows_total, 4) if rows_total else 0.0,
        "mean_disagree_after": round(disagree_after_sum / rows_total, 4) if rows_total else 0.0,
        "zero_match_before": zero_match_before,
        "zero_match_after": zero_match_after,
    }
