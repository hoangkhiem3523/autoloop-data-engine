"""Unit tests for zero-devkit nuScenes adapter, TarSlip protection, and SEA motorbike helpers."""

from __future__ import annotations

import json
import tarfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from autoloop.data.nuscenes_adapter import (
    classify_scene_condition,
    nusc_quat_to_rotation_matrix,
    run_nuscenes_eda,
    safe_extract_tar_gz,
    transform_global_to_camera,
)
from autoloop.data.sea_motorbike import audit_sea_yolo_dir, unify_sea_class


def test_nuscenes_quaternion_order_and_camera_transform() -> None:
    # 90 deg rotation around +Z: [w, x, y, z] = [cos(pi/4), 0, 0, sin(pi/4)]
    q_z90 = [np.cos(np.pi / 4.0), 0.0, 0.0, np.sin(np.pi / 4.0)]
    rot = nusc_quat_to_rotation_matrix(q_z90)
    v = rot @ np.array([1.0, 0.0, 0.0])
    assert np.allclose(v, [0.0, 1.0, 0.0], atol=1e-6)

    # Identity ego + identity cam at offset [0, 0, 1] -> global [1, 2, 10] becomes [1, 2, 9]
    out = transform_global_to_camera(
        np.array([[1.0, 2.0, 10.0]]),
        ego_translation=[0.0, 0.0, 0.0],
        ego_rotation_wxyz=[1.0, 0.0, 0.0, 0.0],
        cam_translation=[0.0, 0.0, 1.0],
        cam_rotation_wxyz=[1.0, 0.0, 0.0, 0.0],
    )
    assert np.allclose(out, [[1.0, 2.0, 9.0]], atol=1e-6)


def test_classify_scene_condition() -> None:
    assert classify_scene_condition("Sunny downtown intersection") == "day"
    assert classify_scene_condition("Night driving with streetlights") == "night"
    assert classify_scene_condition("Night, after rain, wet road") == "night_after_rain"
    assert classify_scene_condition("Heavy rain afternoon") == "day_rain"


def test_safe_extract_tar_gz_blocks_tarslip(tmp_path: Path) -> None:
    malicious_tgz = tmp_path / "evil.tgz"
    with tarfile.open(malicious_tgz, "w:gz") as tf:
        data = b"pwned"
        info = tarfile.TarInfo(name="../outside.txt")
        info.size = len(data)
        tf.addfile(info, BytesIO(data))

    with pytest.raises(ValueError, match="TarSlip"):
        safe_extract_tar_gz(malicious_tgz, tmp_path / "dest")


def test_run_nuscenes_eda_on_synthetic_fixture(tmp_path: Path) -> None:
    meta = tmp_path / "v1.0-mini"
    meta.mkdir(parents=True)
    tables = {
        "scene": [
            {"token": "s1", "name": "scene-0001", "nbr_samples": 1, "description": "Sunny day"},
            {
                "token": "s2",
                "name": "scene-1094",
                "nbr_samples": 1,
                "description": "Night, after rain",
            },
        ],
        "sample": [
            {"token": "sa1", "scene_token": "s1"},
            {"token": "sa2", "scene_token": "s2"},
        ],
        "category": [
            {"token": "c_car", "name": "vehicle.car"},
            {"token": "c_moto", "name": "vehicle.motorcycle"},
            {"token": "c_ped", "name": "human.pedestrian.adult"},
            {"token": "c_cone", "name": "movable_object.trafficcone"},
        ],
        "instance": [
            {"token": "i1", "category_token": "c_car"},
            {"token": "i2", "category_token": "c_moto"},
            {"token": "i3", "category_token": "c_ped"},
            {"token": "i4", "category_token": "c_cone"},
        ],
        "visibility": [{"token": "v4", "level": "v80-100"}],
        "sample_annotation": [
            {"sample_token": "sa1", "instance_token": "i1", "visibility_token": "v4"},
            {"sample_token": "sa2", "instance_token": "i2", "visibility_token": "v4"},
            {"sample_token": "sa2", "instance_token": "i3", "visibility_token": "v4"},
            {"sample_token": "sa2", "instance_token": "i4", "visibility_token": "v4"},
        ],
        "sample_data": [
            {"is_key_frame": True, "filename": "samples/CAM_FRONT/a.jpg"},
            {"is_key_frame": True, "filename": "samples/CAM_BACK/b.jpg"},
        ],
    }
    for name, rows in tables.items():
        (meta / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")

    report = run_nuscenes_eda(tmp_path)
    assert report["totals"]["scenes"] == 2
    assert report["totals"]["samples"] == 2
    assert report["totals"]["cam_front_keyframes"] == 1
    assert report["totals"]["mapped_objects"] == 3
    assert report["totals"]["ignored_objects"] == 1
    assert report["class_counts"]["two_wheeler"] == 1
    assert report["ood_slices"]["night_scenes"] == ["scene-1094"]


def test_sea_motorbike_taxonomy_and_yolo_audit(tmp_path: Path) -> None:
    assert unify_sea_class("Motorbike") == "two_wheeler"
    assert unify_sea_class("scooter") == "two_wheeler"
    assert unify_sea_class("auto rickshaw") == "truck_bus"
    assert unify_sea_class("unknown_alien") is None

    lbl_dir = tmp_path / "labels" / "train"
    lbl_dir.mkdir(parents=True)
    (lbl_dir / "img01.txt").write_text(
        "0 0.5 0.5 0.2 0.3\n0 0.3 0.6 0.1 0.2\n1 0.7 0.5 0.2 0.2\nbad row\n",
        encoding="utf-8",
    )
    audit = audit_sea_yolo_dir(tmp_path, {0: "motorbike", 1: "car"})
    assert audit["malformed_rows"] == 1
    assert audit["unified_class_counts"] == {"car": 1, "two_wheeler": 2}
    assert audit["two_wheeler_share_pct"] == pytest.approx(66.67)
