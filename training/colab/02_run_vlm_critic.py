"""Resumable Google Colab runner for gated Qwen2.5-VL Critic inference.

Processes ONLY frames marked ``gated_for_vlm=True`` in ``stage1_gate.json`` to cut
Colab CU / token cost by ~70%. Append-safe JSONL output lets interrupted runs resume.

Example on Colab (L4 recommended for 7B-4bit; T4 works smoothly for 3B):
    !python training/colab/02_run_vlm_critic.py \
        --stage1-gate stage1_gate.json \
        --image-root /content/kitti_tracking/training/image_02 \
        --output-jsonl vlm_critic_outputs.jsonl \
        --model Qwen/Qwen2.5-VL-3B-Instruct
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Allow standalone execution from repo root or Colab
_SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from autoloop.core.schemas import Box2D  # noqa: E402
from autoloop.mining.vlm_critic import (  # noqa: E402
    build_vlm_critic_prompt,
    call_openai_compat_vlm,
    compute_cross_modal_disagreement,
    parse_vlm_response,
    rescale_qwen25_vlm_jsonl,
    resolve_vlm_coord_mode,
)

_DEFAULT_IGNORE_CLASSES: set[str] = {"DontCare", "Truck", "Tram", "Misc", "Person"}


def _load_ignore_boxes_map(
    label_root: Path | None,
    seq_ids: set[str],
    ignore_classes: set[str] | None = None,
) -> dict[tuple[str, int], list[Box2D]]:
    """Parse KITTI ignore-class boxes (DontCare/Truck/Tram/Misc/Person) per (seq_id, frame_id)."""
    if label_root is None or not label_root.is_dir():
        return {}
    ign = ignore_classes or _DEFAULT_IGNORE_CLASSES
    out: dict[tuple[str, int], list[Box2D]] = {}
    for seq_id in seq_ids:
        lbl_path = label_root / f"{seq_id}.txt"
        if not lbl_path.is_file():
            continue
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            if parts[2] not in ign:
                continue
            fid = int(parts[0])
            box = Box2D(
                x1=float(parts[6]),
                y1=float(parts[7]),
                x2=float(parts[8]),
                y2=float(parts[9]),
            )
            if box.is_valid:
                out.setdefault((seq_id, fid), []).append(box)
    return out
from autoloop.models.base import Detection2D  # noqa: E402


def _load_completed_keys(jsonl_path: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if not jsonl_path.is_file():
        return done
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            done.add((str(obj["seq_id"]), int(obj["frame_id"])))
        except (KeyError, ValueError, json.JSONDecodeError):
            continue
    return done


def _deserialize_dets(raw_list: list[dict[str, Any]]) -> list[Detection2D]:
    dets: list[Detection2D] = []
    for item in raw_list:
        b = item["box2d"]
        dets.append(
            Detection2D(
                canonical_class=str(item["canonical_class"]),
                score=float(item.get("score", 0.5)),
                box2d=Box2D(
                    x1=float(b[0]), y1=float(b[1]), x2=float(b[2]), y2=float(b[3])
                ),
            )
        )
    return dets


def _load_qwen_vl(model_name: str, load_in_4bit: bool):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    kwargs: dict[str, Any] = {"device_map": "auto"}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
    else:
        kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, **kwargs)
    processor = AutoProcessor.from_pretrained(model_name)
    return model, processor


def _infer_single_image(model: Any, processor: Any, image_path: Path, prompt: str) -> str:
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text_prompt], images=[img], return_tensors="pt").to(model.device)
    output_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    trimmed = output_ids[0][inputs["input_ids"].shape[1] :]
    return processor.decode(trimmed, skip_special_tokens=True)


def run_vlm_critic_job(
    stage1_gate_path: Path,
    image_root: Path,
    output_jsonl: Path,
    model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    load_in_4bit: bool = False,
    max_frames: int | None = None,
    mock_offline: bool = False,
    canonical_classes: list[str] | None = None,
    backend: str = "qwen",
    api_base_url: str | None = None,
    api_key_env: str = "AUTOLOOP_VLM_API_KEY",
    label_root: Path | None = None,
) -> dict[str, int]:
    classes = canonical_classes or ["car", "pedestrian", "cyclist"]
    gate = json.loads(stage1_gate_path.read_text(encoding="utf-8"))
    gated = [r for r in gate.get("records", []) if r.get("gated_for_vlm")]
    done = _load_completed_keys(output_jsonl)
    pending = [r for r in gated if (str(r["seq_id"]), int(r["frame_id"])) not in done]
    if max_frames is not None:
        pending = pending[:max_frames]

    if backend not in ("qwen", "openai-compat"):
        raise ValueError(f"Unsupported backend '{backend}'. Choose 'qwen' or 'openai-compat'.")

    api_key = ""
    if not mock_offline and backend == "openai-compat":
        if not api_base_url:
            raise ValueError("--api-base-url is required when --backend openai-compat")
        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            raise ValueError(f"Missing API key in environment variable '{api_key_env}'")

    coord_mode = resolve_vlm_coord_mode(model_name)
    ignore_map = _load_ignore_boxes_map(label_root, {str(r["seq_id"]) for r in pending})
    prompt = build_vlm_critic_prompt(classes, include_qc_guideline=True, coord_mode=coord_mode)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    model, processor = (
        (None, None)
        if (mock_offline or backend != "qwen")
        else _load_qwen_vl(model_name, load_in_4bit)
    )

    processed = 0
    total_pending = len(pending)
    t_start = time.perf_counter()
    with output_jsonl.open("a", encoding="utf-8") as fh:
        for rec in pending:
            seq_id = str(rec["seq_id"])
            frame_id = int(rec["frame_id"])
            img_path = image_root / seq_id / f"{frame_id:06d}.png"
            if "img_w" in rec and "img_h" in rec:
                img_w, img_h = int(rec["img_w"]), int(rec["img_h"])
            elif img_path.is_file():
                from PIL import Image

                with Image.open(img_path) as im:
                    img_w, img_h = im.size
            else:
                img_w, img_h = 1242, 375
            if mock_offline:
                raw_text = "[]"
            elif backend == "openai-compat":
                raw_text = call_openai_compat_vlm(
                    img_path, prompt, model_name, api_base_url or "", api_key
                )
            else:
                raw_text = _infer_single_image(model, processor, img_path, prompt)

            vlm_dets = parse_vlm_response(
                raw_text, img_w, img_h, classes, coord_mode=coord_mode
            )
            student_dets = _deserialize_dets(rec.get("student_dets", []))
            fb = compute_cross_modal_disagreement(
                frame_id,
                student_dets,
                vlm_dets,
                ignore_boxes=ignore_map.get((seq_id, frame_id)),
            )

            out_row = {
                "seq_id": seq_id,
                "frame_id": frame_id,
                "model": "mock-offline" if mock_offline else model_name,
                "backend": backend,
                "disagreement_score": fb.disagreement_score,
                "rationale": fb.rationale,
                "stats": fb.raw_response,
                "vlm_boxes": [
                    {
                        "canonical_class": d.canonical_class,
                        "score": d.score,
                        "box2d": [d.box2d.x1, d.box2d.y1, d.box2d.x2, d.box2d.y2],
                    }
                    for d in vlm_dets
                ],
            }
            fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            fh.flush()
            processed += 1
            if processed == 1 or processed % 25 == 0 or processed == total_pending:
                elapsed = time.perf_counter() - t_start
                rate = elapsed / processed
                eta_min = (total_pending - processed) * rate / 60.0
                print(
                    f"[VLM {processed}/{total_pending}] {rate:.2f}s/fr | "
                    f"elapsed={elapsed:.0f}s | ETA={eta_min:.1f}m | "
                    f"last={seq_id}/{frame_id:06d} disagree={fb.disagreement_score:.3f}",
                    flush=True,
                )

    return {"gated_total": len(gated), "skipped_existing": len(done), "processed": processed}


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable gated VLM Critic runner")
    parser.add_argument("--stage1-gate", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, default=Path("vlm_critic_outputs.jsonl"))
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--backend", choices=["qwen", "openai-compat"], default="qwen")
    parser.add_argument("--api-base-url", type=str, default=None)
    parser.add_argument("--api-key-env", type=str, default="AUTOLOOP_VLM_API_KEY")
    parser.add_argument("--label-root", type=Path, default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--mock-offline", action="store_true")
    parser.add_argument(
        "--rescale-existing",
        action="store_true",
        help="Losslessly fix accidentally [0..1000]-scaled Qwen2.5-VL boxes in --output-jsonl.",
    )
    args = parser.parse_args()

    if args.rescale_existing:
        gate_data = json.loads(args.stage1_gate.read_text(encoding="utf-8"))
        seq_ids = {str(r["seq_id"]) for r in gate_data.get("records", [])}
        ign_map = _load_ignore_boxes_map(args.label_root, seq_ids)
        summary = rescale_qwen25_vlm_jsonl(
            vlm_jsonl_path=args.output_jsonl,
            stage1_gate_path=args.stage1_gate,
            output_jsonl_path=args.output_jsonl,
            ignore_boxes_by_key=ign_map,
        )
        print(json.dumps(summary, indent=2))
        return

    stats = run_vlm_critic_job(
        stage1_gate_path=args.stage1_gate,
        image_root=args.image_root,
        output_jsonl=args.output_jsonl,
        model_name=args.model,
        load_in_4bit=args.load_in_4bit,
        max_frames=args.max_frames,
        mock_offline=args.mock_offline,
        backend=args.backend,
        api_base_url=args.api_base_url,
        api_key_env=args.api_key_env,
        label_root=args.label_root,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
