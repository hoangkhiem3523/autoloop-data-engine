"""Unit tests for Stage 1.1 QC guideline VLM Critic, Night/Rain & SEA domain adapt, and View 06."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from autoloop.config import load_project_config
from autoloop.core.schemas import Box2D
from autoloop.data.domain_adapt import (
    augment_night_image,
    augment_rain_image,
    build_night_rain_dataset,
    build_sea_visaitech_yolo_subset,
)
from autoloop.data.kitti_tracking import create_synthetic_kitti_tracking
from autoloop.mining.vlm_critic import (
    build_vlm_critic_prompt,
    compute_cross_modal_disagreement,
    parse_vlm_response,
    rescale_qwen25_vlm_jsonl,
    resolve_vlm_coord_mode,
)
from autoloop.models.base import Detection2D
from autoloop.review.store import build_frame_review_bundle


def test_vlm_prompt_includes_qc_guideline_and_opt_out() -> None:
    p_on = build_vlm_critic_prompt(["car", "pedestrian", "cyclist"], include_qc_guideline=True)
    p_off = build_vlm_critic_prompt(["car", "pedestrian", "cyclist"], include_qc_guideline=False)
    assert "QC taxonomy rules" in p_on
    assert "rider" in p_on
    assert "QC taxonomy rules" not in p_off


def test_vlm_disagreement_suppresses_unmatched_boxes_in_dontcare() -> None:
    student = [Detection2D("car", 0.9, Box2D(10, 10, 110, 110))]
    vlm = [
        Detection2D("car", 0.9, Box2D(12, 12, 112, 112)),
        # Distant horizon car completely inside DontCare region
        Detection2D("car", 0.7, Box2D(500, 180, 520, 195)),
    ]
    dontcare = [Box2D(490, 175, 560, 210)]

    fb_unmasked = compute_cross_modal_disagreement(0, student, vlm)
    fb_masked = compute_cross_modal_disagreement(0, student, vlm, ignore_boxes=dontcare)

    assert fb_unmasked.raw_response["vlm_only_misses"] == 1
    assert fb_unmasked.disagreement_score > 0.0
    assert fb_masked.raw_response["vlm_only_misses"] == 0
    assert fb_masked.raw_response["vlm_ignored_in_dontcare"] == 1
    assert fb_masked.disagreement_score == 0.0


def test_night_and_rain_augment_deterministic_and_same_shape() -> None:
    arr = np.full((120, 240, 3), 180, dtype=np.uint8)
    arr[10:25, 100:120] = 250  # bright headlight region for bloom path
    img = Image.fromarray(arr, mode="RGB")

    n1 = augment_night_image(img, np.random.default_rng(7))
    n2 = augment_night_image(img, np.random.default_rng(7))
    assert n1.size == img.size
    assert np.array_equal(np.asarray(n1), np.asarray(n2))
    assert np.asarray(n1).mean() < arr.mean()  # noticeably darkened

    r1 = augment_rain_image(img, np.random.default_rng(11))
    r2 = augment_rain_image(img, np.random.default_rng(11))
    assert r1.size == img.size
    assert np.array_equal(np.asarray(r1), np.asarray(r2))
    assert not np.array_equal(np.asarray(r1), arr)


def test_build_night_rain_dataset_preserves_labels_and_blocks_leakage(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    src = tmp_path / "src_yolo"
    for split, names in [
        ("train", ["0000_000000.png", "0001_000005.png"]),
        ("val", ["0006_000000.png"]),
        ("test", ["0013_000000.png"]),
    ]:
        (src / "images" / split).mkdir(parents=True)
        (src / "labels" / split).mkdir(parents=True)
        for nm in names:
            Image.fromarray(np.full((64, 128, 3), 140, dtype=np.uint8)).save(
                src / "images" / split / nm
            )
            (src / "labels" / split / f"{Path(nm).stem}.txt").write_text(
                "0 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8"
            )

    out = tmp_path / "out_nr"
    manifest = build_night_rain_dataset(
        src, out, cfg.dataset, night_fraction=0.5, rain_fraction=0.5, seed=42
    )
    assert manifest["counts"]["train_base"] == 2
    assert manifest["counts"]["train_night"] == 1
    assert manifest["counts"]["train_rain"] == 1
    assert manifest["counts"]["val_untouched"] == 1
    assert manifest["counts"]["test_untouched"] == 1
    assert (out / "data.yaml").is_file()
    assert len(list((out / "images" / "val").glob("*.png"))) == 1
    assert len(list((out / "images" / "val").glob("*_night*"))) == 0

    # Leakage guard: val sequence '0006' inside train/ must raise ValueError
    bad_src = tmp_path / "bad_yolo"
    (bad_src / "images" / "train").mkdir(parents=True)
    (bad_src / "labels" / "train").mkdir(parents=True)
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(
        bad_src / "images" / "train" / "0006_000000.png"
    )
    with pytest.raises(ValueError, match="DATA LEAKAGE BLOCKED"):
        build_night_rain_dataset(bad_src, tmp_path / "bad_out", cfg.dataset)


def test_build_sea_visaitech_yolo_subset_remaps_and_drops_3wheeler(tmp_path: Path) -> None:
    sea = tmp_path / "sea"
    lbl_dir = sea / "labels" / "train"
    lbl_dir.mkdir(parents=True)
    # 0=2-wheeler->2, 1=3-wheeler->drop, 2=4-wheeler->0, 3=pedestrian->1
    (lbl_dir / "f0.txt").write_text(
        "0 0.5 0.5 0.1 0.2\n1 0.3 0.3 0.2 0.2\n2 0.7 0.5 0.2 0.2\n3 0.1 0.6 0.05 0.15\n",
        encoding="utf-8",
    )
    (lbl_dir / "f1.txt").write_text("0 0.4 0.5 0.1 0.2\nbad row\n", encoding="utf-8")

    out = tmp_path / "sea_out"
    manifest = build_sea_visaitech_yolo_subset(sea, out, val_fraction=0.5, seed=1)
    assert manifest["malformed_rows"] == 1
    assert manifest["dropped_raw_counts"] == {"3-wheeler": 1}
    assert manifest["mapped_raw_counts"] == {"2-wheeler": 2, "4-wheeler": 1, "pedestrian": 1}
    assert (out / "sea_subset_manifest.json").is_file()
    data = json.loads((out / "sea_subset_manifest.json").read_text(encoding="utf-8"))
    assert data["split_label_files"]["train"] + data["split_label_files"]["val"] == 2


def test_review_bundle_includes_ignored_boxes_and_bev_data(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    syn_root = tmp_path / "syn"
    create_synthetic_kitti_tracking(syn_root)
    bundle = build_frame_review_bundle(syn_root, "0000", 0, cfg.dataset)
    assert "ignored_boxes" in bundle
    assert "boxes3d" in bundle
    assert "bev_lidar_xz" in bundle
    assert len(bundle["boxes3d"]) == len(bundle["boxes"])
    assert len(bundle["bev_lidar_xz"]) > 0
    assert any(ib["raw_type"] == "DontCare" for ib in bundle["ignored_boxes"])


def test_build_night_rain_dataset_supports_golden_test_layout(tmp_path: Path) -> None:
    cfg, _ = load_project_config(Path("configs"))
    src = tmp_path / "src_gt"
    for split, nm in [
        ("train", "0000_000000.png"),
        ("val", "0006_000000.png"),
        ("golden_test", "0013_000000.png"),
    ]:
        (src / "images" / split).mkdir(parents=True)
        (src / "labels" / split).mkdir(parents=True)
        Image.fromarray(np.full((48, 96, 3), 130, dtype=np.uint8)).save(
            src / "images" / split / nm
        )
        (src / "labels" / split / f"{Path(nm).stem}.txt").write_text(
            "0 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8"
        )
    out = tmp_path / "out_gt"
    manifest = build_night_rain_dataset(
        src, out, cfg.dataset, night_fraction=1.0, rain_fraction=0.0, seed=42
    )
    assert manifest["test_split_name"] == "golden_test"
    assert manifest["counts"]["test_untouched"] == 1
    assert "test: images/golden_test" in (out / "data.yaml").read_text(encoding="utf-8")
    assert (out / "images" / "golden_test" / "0013_000000.png").is_file()


def test_colab_notebooks_are_valid_nbformat4() -> None:
    nb01_path = Path("notebooks/01_colab_stage1_1_heavy_vlm_and_night_rain.ipynb")
    nb02_path = Path("notebooks/02_colab_stage2_pointpillars_3d.ipynb")
    for nb_path in [nb01_path, nb02_path]:
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        raw = nb_path.read_text(encoding="utf-8")
        assert "sk-" not in raw and "AIza" not in raw
        nb = json.loads(raw)
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 5
        for cell in nb["cells"]:
            assert cell["cell_type"] in ("markdown", "code")
            assert cell["source"] and "".join(cell["source"]).strip()

    nb01_raw = nb01_path.read_text(encoding="utf-8")
    assert "preds_seed10_pool.json" in nb01_raw
    assert "--imgsz 1280" in nb01_raw
    assert "03_export_and_bench_onnx.py" in nb01_raw
    nb01_cells = json.loads(nb01_raw)["cells"]
    nb01_by_id = {c.get("metadata", {}).get("id"): "".join(c["source"]) for c in nb01_cells}
    cell7_src = nb01_by_id["s11_train_eval_onnx"]
    assert "--imgsz 1280" in cell7_src
    assert "--imgsz 640" not in cell7_src
    cell8_src = nb01_by_id["s11_ablation_controls"]
    assert "r2_rand_11l_1280" in cell8_src
    assert "r2_vlm_only_11l_1280" in cell8_src
    assert "nuscenes_ood_seed10_11l.json" in cell8_src

    nb02_cells = json.loads(nb02_path.read_text(encoding="utf-8"))["cells"]
    nb02_all = "\n".join("".join(c["source"]) for c in nb02_cells)
    assert "--export-full-pool" in nb02_all
    assert "TORCH_CUDA_ARCH_LIST" in nb02_all
    assert "--openpcdet-root /content/OpenPCDet" in nb02_all
    cell5_src = "".join(nb02_cells[-1]["source"])
    assert "split_filter='val'" in cell5_src
    assert "split_filter='test'" in cell5_src
    assert "predictions_3d_seed10_pool.json" in cell5_src
    assert "val/default/result.pkl" not in cell5_src


def test_vlm_runner_image_size_fallback_and_mine_emits_dims(tmp_path: Path) -> None:
    import importlib.util

    from typer.testing import CliRunner

    from autoloop.cli import app

    script_path = Path("training/colab/02_run_vlm_critic.py")
    spec = importlib.util.spec_from_file_location("run_vlm", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Create gate without img_w/img_h and verify PIL fallback reads real image dims
    img_dir = tmp_path / "images" / "0000"
    img_dir.mkdir(parents=True)
    Image.new("RGB", (320, 180)).save(img_dir / "000000.png")
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "seq_id": "0000",
                        "frame_id": 0,
                        "gated_for_vlm": True,
                        "student_dets": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "vlm_out.jsonl"
    stats = mod.run_vlm_critic_job(
        stage1_gate_path=gate_path,
        image_root=tmp_path / "images",
        output_jsonl=out_jsonl,
        mock_offline=True,
    )
    assert stats["processed"] == 1
    assert out_jsonl.is_file()

    # Verify `autoloop mine` emits img_w / img_h in stage1_gate.json
    syn_root = tmp_path / "syn"
    create_synthetic_kitti_tracking(syn_root, num_frames=2, inject_defects=False)
    s1_in = tmp_path / "stage1_inputs.json"
    s1_in.write_text(
        json.dumps(
            [
                {
                    "seq_id": "0000",
                    "frame_id": 0,
                    "student_dets": [
                        {
                            "canonical_class": "car",
                            "score": 0.9,
                            "box2d": [10.0, 10.0, 40.0, 25.0],
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    gate_out = tmp_path / "mined_gate.json"
    queue_out = tmp_path / "mined_queue.json"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "mine",
            "--stage1-inputs",
            str(s1_in),
            "--root-dir",
            str(syn_root),
            "--target-k",
            "1",
            "--gate-out",
            str(gate_out),
            "--output",
            str(queue_out),
        ],
    )
    assert res.exit_code == 0, res.stdout
    mined_gate = json.loads(gate_out.read_text(encoding="utf-8"))
    rec0 = mined_gate["records"][0]
    assert rec0["img_w"] == 64
    assert rec0["img_h"] == 32


def test_onnx_bench_delta_never_anchors_to_fp16_when_fp32_failed() -> None:
    import importlib.util

    script_path = Path("training/colab/03_export_and_bench_onnx.py")
    spec = importlib.util.spec_from_file_location("onnx_bench_s", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rows = [
        {"precision": "FP32", "status": "failed", "error": "oom"},
        {"precision": "FP16", "golden_test_mAP50": 0.6500},
        {"precision": "INT8", "golden_test_mAP50": 0.6400},
    ]
    out = mod.compute_delta_vs_fp32(rows)
    assert out[1]["delta_mAP50_vs_fp32"] is None
    assert out[2]["delta_mAP50_vs_fp32"] is None

    rows_ok = [
        {"precision": "FP32", "golden_test_mAP50": 0.6600},
        {"precision": "FP16", "golden_test_mAP50": 0.6550},
    ]
    out_ok = mod.compute_delta_vs_fp32(rows_ok)
    assert out_ok[0]["delta_mAP50_vs_fp32"] == pytest.approx(0.0)
    assert out_ok[1]["delta_mAP50_vs_fp32"] == pytest.approx(-0.005)


def test_adr013_qwen25_pixel_mode_and_lossless_jsonl_recovery(tmp_path: Path) -> None:
    assert resolve_vlm_coord_mode("Qwen/Qwen2.5-VL-7B-Instruct") == "pixel"
    assert resolve_vlm_coord_mode("Qwen/Qwen2-VL-7B-Instruct") == "qwen1000"
    assert resolve_vlm_coord_mode("some-other-vlm") == "auto"

    # Prompt matches coordinate convention
    p_px = build_vlm_critic_prompt(["car"], coord_mode="pixel")
    assert "absolute image pixel coordinates" in p_px

    # Auto mode must NOT shrink native pixel KITTI boxes when max_x <= 1000 and max_y <= 375
    raw_px = '[{"label":"car","bbox_2d":[286,154,423,257],"confidence":0.9}]'
    dets_px = parse_vlm_response(raw_px, 1242, 375, ["car"], coord_mode="auto")
    assert dets_px[0].box2d.x1 == pytest.approx(286.0)
    assert dets_px[0].box2d.y1 == pytest.approx(154.0)
    assert dets_px[0].box2d.x2 == pytest.approx(423.0)
    assert dets_px[0].box2d.y2 == pytest.approx(257.0)

    # Auto mode STILL scales normalized [0..1000] boxes when y2 > img_h
    raw_norm = '[{"label":"car","bbox_2d":[100,200,300,600],"confidence":0.9}]'
    dets_norm = parse_vlm_response(raw_norm, 1242, 375, ["car"], coord_mode="auto")
    assert dets_norm[0].box2d.x1 == pytest.approx(124.2)
    assert dets_norm[0].box2d.y2 == pytest.approx(225.0)

    # Lossless JSONL rescaler recovers real live Colab row 0 exactly
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "seq_id": "0000",
                        "frame_id": 10,
                        "img_w": 1242,
                        "img_h": 375,
                        "student_dets": [
                            {"canonical_class": "car", "score": 0.9, "box2d": [286, 154, 423, 257]}
                        ],
                    },
                    {
                        "seq_id": "0000",
                        "frame_id": 11,
                        "img_w": 1242,
                        "img_h": 375,
                        "student_dets": [
                            {"canonical_class": "car", "score": 0.9, "box2d": [900, 150, 1100, 260]}
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    vlm_path = tmp_path / "vlm.jsonl"
    vlm_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "seq_id": "0000",
                        "frame_id": 10,
                        "disagreement_score": 1.0,
                        "stats": {"matched_same_class": 0},
                        "vlm_boxes": [
                            {
                                "canonical_class": "car",
                                "score": 0.9,
                                "box2d": [355.212, 57.75, 525.366, 96.375],
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "seq_id": "0000",
                        "frame_id": 11,
                        "disagreement_score": 0.0,
                        "stats": {"matched_same_class": 1},
                        "vlm_boxes": [
                            {
                                "canonical_class": "car",
                                "score": 0.9,
                                "box2d": [900.0, 150.0, 1100.0, 260.0],
                            }
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    summary = rescale_qwen25_vlm_jsonl(vlm_path, gate_path, vlm_path)
    assert summary["rows_total"] == 2
    assert summary["rows_rescaled"] == 1
    assert summary["mean_disagree_before"] == 0.5
    assert summary["mean_disagree_after"] == 0.0
    assert summary["zero_match_before"] == 1
    assert summary["zero_match_after"] == 0

    fixed = [json.loads(ln) for ln in vlm_path.read_text(encoding="utf-8").splitlines()]
    assert fixed[0]["vlm_boxes"][0]["box2d"] == [286.0, 154.0, 423.0, 257.0]
    assert fixed[1]["vlm_boxes"][0]["box2d"] == [900.0, 150.0, 1100.0, 260.0]
    assert "coord_rescaled_adr013" not in fixed[1]


