"""Offline architecture & voxelization tests for pure-PyTorch PointPillars wrapper."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_pointpillars_voxelizer_and_forward_shapes() -> None:
    from autoloop.models.pointpillars_kitti import (
        POINTPILLARS_PC_RANGE,
        POINTPILLARS_VOXEL_SIZE,
        PointPillarsNet,
        filter_point_cloud_range,
        hard_voxelize_pillars_np,
    )

    rng = np.random.default_rng(0)
    pts = np.column_stack(
        [
            rng.uniform(2.0, 40.0, size=200),
            rng.uniform(-15.0, 15.0, size=200),
            rng.uniform(-2.0, 0.5, size=200),
            rng.uniform(0.0, 1.0, size=200),
        ]
    ).astype(np.float32)
    filtered = filter_point_cloud_range(pts, POINTPILLARS_PC_RANGE)
    vox, coor, npts = hard_voxelize_pillars_np(
        filtered, POINTPILLARS_VOXEL_SIZE, POINTPILLARS_PC_RANGE
    )
    assert vox.ndim == 3 and vox.shape[1] == 32 and vox.shape[2] == 4
    assert coor.shape == (vox.shape[0], 3)
    assert npts.shape == (vox.shape[0],)
    assert int(npts.min()) >= 1

    net = PointPillarsNet(nclasses=3).eval()
    pad_c = np.pad(coor, ((0, 0), (1, 0)), mode="constant", constant_values=0)
    with torch.inference_mode():
        cls_p, reg_p, dir_p = net.forward_pillars(
            torch.from_numpy(vox), torch.from_numpy(pad_c), torch.from_numpy(npts)
        )
    # 496/2 = 248, 432/2 = 216
    assert cls_p.shape == (1, 18, 248, 216)
    assert reg_p.shape == (1, 42, 248, 216)
    assert dir_p.shape == (1, 12, 248, 216)
