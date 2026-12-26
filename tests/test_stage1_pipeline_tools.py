"""Unit tests for Stage 1 inference formatting, nuScenes OOD projection, and SEA COCO audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from autoloop.data.sea_motorbike import (
    audit_coco_sea_annotations,
    download_and_audit_hf_annotations,
)
from autoloop.eval.nuscenes_ood import (
    build_nuscenes_cam_front_gt,
    nuscenes_box_corners_global,
    project_corners_cam_to_box2d,
)
from autoloop.eval.yolo_infer import format_ultralytics_boxes


def test_format_ultralytics_boxes_maps_and_filters() -> None:
    xyxy = np.array([[10.0, 20.0, 110.0, 220.0], [50.0, 50.0, 40.0, 90.0], [0.0, 0.0, 10.0, 10.0]])
    confs = np.array([0.876543, 0.9, 0.7])
    cls_ids = np.array([0, 1, 9])  # index 1 invalid box, index 9 out of bounds
    out = format_ultralytics_boxes(xyxy, confs, cls_ids, ["car", "pedestrian", "cyclist"])
    assert len(out) == 1
    assert out[0]["canonical_class"] == "car"
    assert out[0]["score"] == pytest.approx(0.87654)
    assert out[0]["box2d"] == [10.0, 20.0, 110.0, 220.0]


def test_nuscenes_box_projection_front_clip_and_behind() -> None:
    k_mat = np.array([[1200.0, 0.0, 800.0], [0.0, 1200.0, 450.0], [0.0, 0.0, 1.0]])
    corners_front = np.array(
        [
            [-1.0, -1.0, 18.0],
            [1.0, -1.0, 18.0],
            [1.0, 1.0, 18.0],
            [-1.0, 1.0, 18.0],
            [-1.0, -1.0, 22.0],
            [1.0, -1.0, 22.0],
            [1.0, 1.0, 22.0],
            [-1.0, 1.0, 22.0],
        ]
    )
    b2d = project_corners_cam_to_box2d(corners_front, k_mat, (1600, 900))
    assert b2d is not None and b2d.is_valid
    assert 0.0 <= b2d.x1 < b2d.x2 <= 1600.0

    # Straddling z=0 near plane still produces valid clipped 2D box
    straddle = corners_front.copy()
    straddle[:, 2] -= 19.0
    assert project_corners_cam_to_box2d(straddle, k_mat, (1600, 900)) is not None

    # Entirely behind camera -> None
    behind = corners_front.copy()
    behind[:, 2] = -10.0
    assert project_corners_cam_to_box2d(behind, k_mat, (1600, 900)) is None

    # Global corners shape check
    g = nuscenes_box_corners_global([0.0, 0.0, 0.0], [2.0, 4.0, 1.6], [1.0, 0.0, 0.0, 0.0])
    assert g.shape == (8, 3)
    assert np.isclose(g[:, 0].max() - g[:, 0].min(), 4.0)  # length along X
    assert np.isclose(g[:, 1].max() - g[:, 1].min(), 2.0)  # width along Y


def test_build_nuscenes_cam_front_gt_synthetic(tmp_path: Path) -> None:
    meta = tmp_path / "v1.0-mini"
    meta.mkdir(parents=True)
    (meta / "scene.json").write_text(
        json.dumps([{"token": "sc1", "name": "scene-1", "description": "Night, after rain"}])
    )
    (meta / "sample.json").write_text(json.dumps([{"token": "sp1", "scene_token": "sc1"}]))
    (meta / "category.json").write_text(
        json.dumps(
            [
                {"token": "c1", "name": "vehicle.car"},
                {"token": "c2", "name": "vehicle.truck"},
            ]
        )
    )
    (meta / "instance.json").write_text(
        json.dumps(
            [
                {"token": "i1", "category_token": "c1"},
                {"token": "i2", "category_token": "c2"},
            ]
        )
    )
    (meta / "visibility.json").write_text(json.dumps([{"token": "v4", "level": "v80-100"}]))
    (meta / "ego_pose.json").write_text(
        json.dumps([{"token": "ep1", "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]}])
    )
    # Camera looking along +Z in camera frame == +X in ego frame
    # Rotation mapping cam->ego: R_z(-90deg) @ R_x(-90deg) = [0.5, -0.5, 0.5, -0.5]
    (meta / "calibrated_sensor.json").write_text(
        json.dumps(
            [
                {
                    "token": "cs1",
                    "translation": [0, 0, 0],
                    "rotation": [0.5, -0.5, 0.5, -0.5],
                    "camera_intrinsic": [
                        [1000.0, 0.0, 800.0],
                        [0.0, 1000.0, 450.0],
                        [0.0, 0.0, 1.0],
                    ],
                }
            ]
        )
    )
    (meta / "sample_data.json").write_text(
        json.dumps(
            [
                {
                    "token": "sd1",
                    "sample_token": "sp1",
                    "ego_pose_token": "ep1",
                    "calibrated_sensor_token": "cs1",
                    "is_key_frame": True,
                    "filename": "samples/CAM_FRONT/test.jpg",
                    "width": 1600,
                    "height": 900,
                }
            ]
        )
    )
    (meta / "sample_annotation.json").write_text(
        json.dumps(
            [
                {
                    "sample_token": "sp1",
                    "instance_token": "i1",
                    "visibility_token": "v4",
                    "translation": [20.0, 0.0, 0.0],
                    "size": [1.8, 4.2, 1.5],
                    "rotation": [1, 0, 0, 0],
                },
                {
                    "sample_token": "sp1",
                    "instance_token": "i2",
                    "visibility_token": "v4",
                    "translation": [25.0, 4.0, 0.0],
                    "size": [2.5, 6.0, 3.0],
                    "rotation": [1, 0, 0, 0],
                },
            ]
        )
    )

    frames = build_nuscenes_cam_front_gt(tmp_path)
    assert len(frames) == 1
    assert frames[0]["condition"] == "night_after_rain"
    assert len(frames[0]["gt_by_cls"]["car"]) == 1
    # Truck placed into car ioa_ignore_by_cls (R3-03)
    assert len(frames[0]["ioa_ignore_by_cls"]["car"]) == 1


def test_r3_model_names_and_url_filename_guards(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from autoloop.data.sea_motorbike import unify_sea_class
    from autoloop.eval.yolo_infer import validate_model_class_names

    # R3-01: reject COCO class names against KITTI 3-class taxonomy
    coco_model = SimpleNamespace(names={0: "person", 1: "bicycle", 2: "car"})
    with pytest.raises(ValueError, match="do not match"):
        validate_model_class_names(coco_model, ["car", "pedestrian", "cyclist"])

    # Matching model passes cleanly
    kitti_model = SimpleNamespace(names={0: "car", 1: "pedestrian", 2: "cyclist"})
    validate_model_class_names(kitti_model, ["car", "pedestrian", "cyclist"])

    # R3-10: hyphenated 'two-wheeler' normalizes cleanly
    assert unify_sea_class("two-wheeler") == "two_wheeler"
    assert unify_sea_class("2-wheeler") == "two_wheeler"

    # R3-04: reject percent-encoded traversal and query/fragment injection
    with pytest.raises(ValueError, match="Unsafe annotation filename"):
        download_and_audit_hf_annotations(
            "thirdeyelabs/indian-road-dataset", "annotations/%2e%2e/x.json", tmp_path
        )
    with pytest.raises(ValueError, match="Unsafe annotation filename"):
        download_and_audit_hf_annotations(
            "thirdeyelabs/indian-road-dataset", "a.json?raw=1", tmp_path
        )


def test_audit_coco_sea_annotations_and_path_guard(tmp_path: Path) -> None:
    coco = {
        "images": [{"id": 1}, {"id": 2}],
        "categories": [{"id": 1, "name": "motorbike"}, {"id": 2, "name": "car"}],
        "annotations": [
            {"id": 1, "category_id": 1},
            {"id": 2, "category_id": 1},
            {"id": 3, "category_id": 2},
        ],
    }
    res = audit_coco_sea_annotations(coco)
    assert res["images"] == 2
    assert res["annotations"] == 3
    assert res["two_wheeler_share_pct"] == pytest.approx(66.67)

    with pytest.raises(ValueError, match="Unsafe annotation filename"):
        download_and_audit_hf_annotations(
            "thirdeyelabs/indian-road-dataset", "../evil.json", tmp_path
        )
