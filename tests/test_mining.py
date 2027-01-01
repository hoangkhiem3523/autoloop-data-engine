"""Unit tests for Stage 1 summed entropy, cam_rect LiDAR corridor, VLM critic, and strict stride."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from autoloop.cli import app
from autoloop.config import load_project_config
from autoloop.core.geometry import cam_rect_to_velo
from autoloop.core.schemas import Box2D, Box3D, Calibration, CriticFeedback, Detection2D
from autoloop.data.kitti_tracking import (
    _default_synthetic_calib,
    create_synthetic_kitti_tracking,
    project_box3d_to_2d,
)
from autoloop.mining.acquisition import select_active_learning_batch
from autoloop.mining.stage1_filter import (
    compute_detection_uncertainty,
    compute_frame_lidar_anomaly,
    compute_frame_uncertainty,
    run_stage1_gate,
)
from autoloop.mining.vlm_critic import (
    build_vlm_critic_prompt,
    compute_cross_modal_disagreement,
    parse_vlm_response,
    rescale_qwen25_vlm_jsonl,
    resolve_vlm_coord_mode,
)


def _calib() -> Calibration:
    return _default_synthetic_calib()


def test_binary_entropy_and_summed_vru_weighted_uncertainty() -> None:
    b = Box2D(10.0, 10.0, 80.0, 80.0)
    certain = Detection2D("car", 0.96, b)
    borderline = Detection2D("car", 0.50, b)
    assert compute_detection_uncertainty(borderline) == pytest.approx(1.0, abs=1e-4)
    assert compute_detection_uncertainty(borderline) > compute_detection_uncertainty(certain)

    peaked_probs = Detection2D("car", 0.50, b, class_probs={"car": 0.98, "pedestrian": 0.02})
    uniform_probs = Detection2D("car", 0.50, b, class_probs={"car": 0.50, "pedestrian": 0.50})
    assert compute_detection_uncertainty(uniform_probs) > compute_detection_uncertainty(
        peaked_probs
    )

    # Summed uncertainty increases with number of uncertain objects and VRU weight
    u_one_car = compute_frame_uncertainty([borderline])
    u_three_cars = compute_frame_uncertainty([borderline, borderline, borderline])
    u_one_cyc = compute_frame_uncertainty([Detection2D("cyclist", 0.50, b)])
    assert u_three_cars > u_one_car
    assert u_one_cyc > u_one_car
    assert compute_frame_uncertainty([Detection2D("car", 0.05, b)]) == 0.0


def test_lidar_anomaly_corridor_cam_rect_x_and_operating_conf() -> None:
    cfg, _ = load_project_config(Path("configs"))
    calib = _calib()
    img_sz = cfg.dataset.image_size

    # Clean car inside driving corridor (x_cam=-1.5, z_cam=18)
    car_box3d = Box3D(h=1.55, w=1.85, l=4.20, x=-1.5, y=1.70, z=18.0, rotation_y=0.0)
    car_box2d = project_box3d_to_2d(car_box3d, calib, img_sz)
    assert car_box2d is not None
    cam_pts = np.array(
        [
            [-1.5 + dx, 0.9 + dy, 18.0 + dz]
            for dx in (-0.4, 0.0, 0.4)
            for dy in (-0.2, 0.2)
            for dz in (-0.3, 0.3)
        ]
    )
    velo_pts = cam_rect_to_velo(cam_pts, calib)
    clean_det = Detection2D("car", 0.9, car_box2d)

    clean_res = compute_frame_lidar_anomaly(
        [clean_det], velo_pts, calib, cfg.dataset.geometry, img_sz
    )
    assert clean_res["lidar_available"] is True
    assert clean_res["corridor_frame"] == "cam_rect_x"
    assert clean_res["empty_box_count"] == 0
    assert clean_res["unexplained_corridor_cells"] == 0
    assert clean_res["anomaly_score"] == 0.0

    # Sidewalk / tree obstacle outside lateral corridor (|x_cam| = 7.0m > 4.5m) -> 0 cells!
    sidewalk_pts = np.array(
        [
            [7.0 + dx, 0.5 + dy, 18.0 + dz]
            for dx in (-0.1, 0.0, 0.1)
            for dy in (-0.2, 0.2)
            for dz in (-0.1, 0.1)
        ]
    )
    sidewalk_velo = cam_rect_to_velo(sidewalk_pts, calib)
    sidewalk_res = compute_frame_lidar_anomaly(
        [], sidewalk_velo, calib, cfg.dataset.geometry, img_sz, corridor_half_width_m=4.5
    )
    assert sidewalk_res["unexplained_corridor_cells"] == 0
    assert sidewalk_res["anomaly_score"] == 0.0

    # Unboxed obstacle inside lateral corridor & one 0.5m BEV cell (x_cam=1.75, z_cam=18.25)
    in_lane_pts = np.array(
        [
            [1.75 + dx, 0.5 + dy, 18.25 + dz]
            for dx in (-0.05, 0.0, 0.05)
            for dy in (-0.2, 0.2)
            for dz in (-0.05, 0.05)
        ]
    )
    in_lane_velo = cam_rect_to_velo(in_lane_pts, calib)
    miss_res = compute_frame_lidar_anomaly(
        [], in_lane_velo, calib, cfg.dataset.geometry, img_sz, corridor_half_width_m=4.5
    )
    assert miss_res["unexplained_corridor_cells"] >= 1
    assert miss_res["anomaly_score"] > 0.0

    # Low-confidence background noise (score=0.08 < operating_conf_threshold=0.20) is ignored
    low_conf_ghost = Detection2D("car", 0.08, Box2D(100.0, 80.0, 170.0, 140.0))
    res_ignored = compute_frame_lidar_anomaly(
        [clean_det, low_conf_ghost],
        velo_pts,
        calib,
        cfg.dataset.geometry,
        img_sz,
        operating_conf_threshold=0.20,
    )
    assert res_ignored["empty_box_count"] == 0

    # Operating-confidence ghost FP (score=0.60 >= 0.20) is caught
    ghost = Detection2D("car", 0.60, Box2D(100.0, 80.0, 170.0, 140.0))
    ghost_res = compute_frame_lidar_anomaly(
        [clean_det, ghost],
        velo_pts,
        calib,
        cfg.dataset.geometry,
        img_sz,
        operating_conf_threshold=0.20,
    )
    assert ghost_res["empty_box_count"] == 1
    assert ghost_res["anomaly_score"] > 0.3

    # Graceful degradation when LiDAR unavailable
    no_lidar = compute_frame_lidar_anomaly([clean_det], None, calib, cfg.dataset.geometry, img_sz)
    assert no_lidar["lidar_available"] is False
    assert no_lidar["anomaly_score"] == 0.0


def test_vlm_parser_guideline_dontcare_and_adr013_rescaler(tmp_path: Path) -> None:
    p_on = build_vlm_critic_prompt(["car", "pedestrian", "cyclist"], include_qc_guideline=True)
    p_off = build_vlm_critic_prompt(["car", "pedestrian", "cyclist"], include_qc_guideline=False)
    assert "QC taxonomy rules" in p_on
    assert "rider" in p_on
    assert "QC taxonomy rules" not in p_off

    raw = """Here is what I found:
```json
[
  {"label": "Van", "bbox_2d": [100, 200, 300, 600], "confidence": 0.9},
  {"label": "person", "bbox_2d": [500, 300, 560, 700], "confidence": 0.8},
  {"label": "tree", "bbox_2d": [700, 100, 800, 500], "confidence": 0.7}
]
```"""
    parsed = parse_vlm_response(
        raw, img_w=1242, img_h=375, canonical_classes=["car", "pedestrian", "cyclist"]
    )
    assert len(parsed) == 2
    assert [d.canonical_class for d in parsed] == ["car", "pedestrian"]
    assert parsed[0].box2d.x1 == pytest.approx(124.2)
    assert parsed[0].box2d.y2 == pytest.approx(225.0)

    # DontCare IoA suppression
    student = [Detection2D("car", 0.9, Box2D(10, 10, 110, 110))]
    vlm = [
        Detection2D("car", 0.9, Box2D(12, 12, 112, 112)),
        Detection2D("car", 0.7, Box2D(500, 180, 520, 195)),
    ]
    dontcare = [Box2D(490, 175, 560, 210)]
    assert compute_cross_modal_disagreement(0, student, vlm).raw_response["vlm_only_misses"] == 1
    masked = compute_cross_modal_disagreement(0, student, vlm, ignore_boxes=dontcare)
    assert masked.raw_response["vlm_only_misses"] == 0
    assert masked.raw_response["vlm_ignored_in_dontcare"] == 1
    assert masked.disagreement_score == 0.0

    # ADR-013 Qwen2.5-VL native pixel detection & lossless recovery
    assert resolve_vlm_coord_mode("Qwen/Qwen2.5-VL-7B-Instruct") == "pixel"
    assert resolve_vlm_coord_mode("Qwen/Qwen2-VL-7B-Instruct") == "qwen1000"
    raw_px = '[{"label":"car","bbox_2d":[286,154,423,257],"confidence":0.9}]'
    dets_px = parse_vlm_response(raw_px, 1242, 375, ["car"], coord_mode="auto")
    assert dets_px[0].box2d.x1 == pytest.approx(286.0)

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
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    vlm_path = tmp_path / "vlm.jsonl"
    vlm_path.write_text(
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
        )
        + "\n",
        encoding="utf-8",
    )
    summary = rescale_qwen25_vlm_jsonl(vlm_path, gate_path, vlm_path)
    assert summary["rows_rescaled"] == 1
    assert summary["mean_disagree_after"] == 0.0


def test_stage1_gate_and_strict_stride_acquisition() -> None:
    cfg, _ = load_project_config(Path("configs"))
    records = [
        {
            "seq_id": "0000",
            "frame_id": fid,
            "uncertainty_score": 0.9 if fid in (10, 11, 12, 20) else 0.1,
            "lidar_anomaly_score": 0.8 if fid == 20 else 0.05,
        }
        for fid in range(30)
    ]
    gate = run_stage1_gate(records, cfg.active_learning)
    assert gate["gated_count"] == 9
    assert gate["estimated_vlm_savings_pct"] == pytest.approx(70.0)

    vlm_fb = {("0000", 20): CriticFeedback(20, [], 0.9, "2 VLM-only miss(es)")}
    batch = select_active_learning_batch(
        gate,
        vlm_fb,
        cfg.active_learning,
        cfg.dataset,
        target_k=3,
        already_selected={("0000", 10)},
    )
    assert batch["stride_enforced"] is True
    picked = sorted(item["frame_id"] for item in batch["queue"])
    assert 10 not in picked
    assert 20 in picked
    for a, b in zip(picked, picked[1:], strict=False):
        assert abs(b - a) >= cfg.active_learning.temporal_min_stride_frames

    # Even if target_k exceeds max stride-compliant frames, stride MUST NOT be violated!
    tiny_gate = {
        "records": [
            {
                "seq_id": "0000",
                "frame_id": fid,
                "uncertainty_score": 0.8,
                "lidar_anomaly_score": 0.2,
                "gated_for_vlm": True,
            }
            for fid in range(6)
        ]
    }
    strict_batch = select_active_learning_batch(
        tiny_gate, {}, cfg.active_learning, cfg.dataset, target_k=5
    )
    assert strict_batch["selected_count"] == 2
    strict_fids = sorted(item["frame_id"] for item in strict_batch["queue"])
    assert strict_fids[-1] - strict_fids[0] >= cfg.active_learning.temporal_min_stride_frames

    # Leakage guard
    leaked_gate = {
        "records": [
            {
                "seq_id": "0013",
                "frame_id": 0,
                "uncertainty_score": 0.9,
                "lidar_anomaly_score": 0.9,
                "gated_for_vlm": True,
            }
        ]
    }
    with pytest.raises(ValueError, match="DATA LEAKAGE BLOCKED"):
        select_active_learning_batch(leaked_gate, {}, cfg.active_learning, cfg.dataset, target_k=1)


def test_cli_mine_emits_img_dims_and_vlm_fallback(tmp_path: Path) -> None:
    import importlib.util

    cfg_dir = tmp_path / "configs"
    shutil.copytree("configs", cfg_dir)
    log_dir = (tmp_path / "logs" / "runs").as_posix()
    man_dir = (tmp_path / "logs" / "manifests").as_posix()
    (cfg_dir / "logging.yaml").write_text(
        f'level: "INFO"\nlog_dir: "{log_dir}"\nmanifest_dir: "{man_dir}"\n'
        "console_rich: false\njsonl_enabled: true\n",
        encoding="utf-8",
    )

    syn_root = tmp_path / "syn"
    create_synthetic_kitti_tracking(syn_root, num_frames=4, inject_defects=False)
    s1_in = tmp_path / "stage1_inputs.json"
    s1_in.write_text(
        json.dumps(
            [
                {
                    "seq_id": "0000",
                    "frame_id": 0,
                    "student_dets": [
                        {"canonical_class": "car", "score": 0.9, "box2d": [10.0, 10.0, 40.0, 25.0]}
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    gate_out = tmp_path / "mined_gate.json"
    queue_out = tmp_path / "mined_queue.json"
    res = CliRunner().invoke(
        app,
        [
            "mine",
            "--config-dir",
            str(cfg_dir),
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
    assert res.exit_code == 0, res.output
    rec0 = json.loads(gate_out.read_text(encoding="utf-8"))["records"][0]
    assert rec0["img_w"] == 64
    assert rec0["img_h"] == 32

    script_path = Path("training/colab/02_run_vlm_critic.py")
    spec = importlib.util.spec_from_file_location("run_vlm", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    img_dir = tmp_path / "images" / "0000"
    img_dir.mkdir(parents=True)
    Image.new("RGB", (320, 180)).save(img_dir / "000000.png")
    out_jsonl = tmp_path / "vlm_out.jsonl"
    stats = mod.run_vlm_critic_job(
        stage1_gate_path=gate_out,
        image_root=tmp_path / "images",
        output_jsonl=out_jsonl,
        mock_offline=True,
    )
    assert stats["processed"] == 1
