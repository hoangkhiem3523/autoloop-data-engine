"""Unit tests for CVAT Datumaro 3D 1.0 JSON, PCD/BIN point-cloud I/O, and KITTI 3D export."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from autoloop.core.geometry import (
    box3d_cam_to_velo,
    box3d_velo_to_cam,
    compute_3d_iou,
    identity_velo_calib,
)
from autoloop.core.schemas import (
    Box2D,
    Box3D,
    MissingIdCandidate,
    TrackObject,
    TrackTriageItem,
)
from autoloop.data.cvat_3d import (
    export_datumaro_3d,
    export_kitti_tracking_labels,
    import_datumaro_3d,
    load_pcd,
    load_point_cloud,
)
from autoloop.data.kitti_tracking import _default_synthetic_calib, parse_kitti_tracking_labels


def test_cam_rect_velo_box3d_roundtrip_exact() -> None:
    for calib in (identity_velo_calib(), _default_synthetic_calib()):
        for ry in (-math.pi / 2.0, -0.35, 0.0, 0.72, math.pi * 0.95):
            orig = Box3D(h=1.55, w=1.82, l=4.35, x=-2.4, y=1.68, z=18.5, rotation_y=ry)
            c_v, yaw_v, lwh = box3d_cam_to_velo(orig, calib)
            rec = box3d_velo_to_cam(c_v, yaw_v, lwh, calib)
            assert compute_3d_iou(orig, rec) > 0.999
            assert rec.x == pytest.approx(orig.x, abs=1e-4)
            assert rec.y == pytest.approx(orig.y, abs=1e-4)
            assert rec.z == pytest.approx(orig.z, abs=1e-4)


def test_datumaro_3d_export_import_preserves_tracks_and_drafts(tmp_path: Path) -> None:
    calib = _default_synthetic_calib()
    b3 = Box3D(h=1.60, w=1.85, l=4.20, x=1.5, y=1.70, z=16.0, rotation_y=-1.52)
    frames = {
        0: [TrackObject(0, 7, "Car", "car", 0.0, 0, 0.0, Box2D(10, 10, 80, 60), b3, score=0.91)],
        1: [TrackObject(1, 7, "Car", "car", 0.0, 1, 0.0, Box2D(12, 10, 82, 60), b3, score=0.88)],
    }
    triage = {
        7: TrackTriageItem(
            seq_id="0000",
            track_id=7,
            canonical_class="car",
            status="REVIEW_TRACK",
            risk_score=0.52,
            frame_start=0,
            frame_end=1,
            num_frames=2,
            reasons=["roof_gap_oversized(med=0.55m)"],
            worst_frames=[0],
        )
    }
    draft = MissingIdCandidate(
        seq_id="0000",
        draft_track_id=900001,
        canonical_class="car",
        confidence=0.85,
        frame_start=0,
        frame_end=1,
        num_frames=2,
        mean_points=45.0,
        mean_range_m=22.0,
        boxes_by_frame={
            0: Box3D(1.5, 1.8, 4.0, -3.5, 1.7, 22.0, -1.5),
            1: Box3D(1.5, 1.8, 4.0, -3.5, 1.7, 22.5, -1.5),
        },
    )

    out_json = tmp_path / "annotations" / "default.json"
    export_datumaro_3d(
        frames,
        out_json,
        calib=calib,
        triage_by_track=triage,
        missing_candidates=[draft],
        refined_track_ids={7},
    )
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(raw["items"]) == 2
    anns0 = raw["items"][0]["annotations"]
    assert len(anns0) == 2
    assert anns0[0]["type"] == "cuboid_3d"
    assert anns0[0]["track_id"] == 7
    assert anns0[0]["attributes"]["track_id"] == 7
    assert anns0[0]["attributes"]["triage_status"] == "REVIEW_TRACK"
    assert anns0[1]["attributes"]["triage_status"] == "MISSING_DRAFT"

    # Default import skips MISSING_DRAFT; include_drafts=True imports both
    imported = import_datumaro_3d(out_json, calib=calib, include_drafts=False)
    assert len(imported[0]) == 1
    assert imported[0][0].track_id == 7
    assert compute_3d_iou(imported[0][0].box3d, b3) > 0.995

    imported_all = import_datumaro_3d(out_json, calib=calib, include_drafts=True)
    assert {o.track_id for o in imported_all[0]} == {7, 900001}

    # KITTI 3D export round-trip
    out_txt = tmp_path / "0000.txt"
    export_kitti_tracking_labels(frames, out_txt, calib=calib)
    re_frames, _ = parse_kitti_tracking_labels(out_txt, {"Car": "car"}, set())
    assert len(re_frames) == 2
    assert compute_3d_iou(re_frames[0][0].box3d, b3) > 0.995


def test_pcd_ascii_and_binary_loaders(tmp_path: Path) -> None:
    pts = np.array([[10.5, -1.2, -0.5, 0.4], [15.0, 2.3, 0.2, 0.8]], dtype=np.float32)

    ascii_pcd = tmp_path / "cloud_ascii.pcd"
    ascii_pcd.write_text(
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\n"
        "TYPE F F F F\nCOUNT 1 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n"
        "10.5 -1.2 -0.5 0.4\n15.0 2.3 0.2 0.8\n",
        encoding="utf-8",
    )
    arr_a = load_point_cloud(ascii_pcd)
    assert arr_a.shape == (2, 4)
    np.testing.assert_allclose(arr_a, pts, atol=1e-5)

    bin_pcd = tmp_path / "cloud_bin.pcd"
    header = (
        "VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\n"
        "TYPE F F F F\nCOUNT 1 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary\n"
    ).encode("ascii")
    bin_pcd.write_bytes(header + pts.astype("<f4").tobytes())
    arr_b = load_pcd(bin_pcd)
    assert arr_b.shape == (2, 4)
    np.testing.assert_allclose(arr_b, pts, atol=1e-5)
