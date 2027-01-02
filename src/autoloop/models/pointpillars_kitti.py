"""Exact pure-PyTorch port of zhulf0804/PointPillars (MIT) for frozen KITTI 3D inference.

Matches the official ``pretrained/epoch_160.pth`` state_dict strictly (``strict=True``)
without requiring spconv, mmdet3d, or custom CUDA/C++ compilation. Runs smoothly on
laptop RTX 3050 (4 GB VRAM) and Colab GPUs using pure PyTorch + NumPy rotated BEV NMS.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from autoloop.core.geometry import compute_bev_iou, project_box3d_to_2d, velo_to_cam_rect
from autoloop.core.schemas import Box3D, Calibration, Detection3D

POINTPILLARS_CLASSES: tuple[str, ...] = ("pedestrian", "cyclist", "car")
POINTPILLARS_VOXEL_SIZE: tuple[float, float, float] = (0.16, 0.16, 4.0)
POINTPILLARS_PC_RANGE: tuple[float, float, float, float, float, float] = (
    0.0,
    -39.68,
    -3.0,
    69.12,
    39.68,
    1.0,
)
POINTPILLARS_MAX_POINTS = 32
POINTPILLARS_MAX_VOXELS_TEST = 40000


def _limit_period(val: np.ndarray, offset: float = 1.0, period: float = math.pi) -> np.ndarray:
    return val - np.floor(val / period + offset) * period


def _wrap_angle(angle: float) -> float:
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def filter_point_cloud_range(
    pts: np.ndarray,
    pc_range: tuple[float, float, float, float, float, float] = POINTPILLARS_PC_RANGE,
) -> np.ndarray:
    """Keep points strictly inside PointPillars detection range (matching upstream test.py)."""
    if pts.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    mask = (
        (pts[:, 0] > pc_range[0])
        & (pts[:, 1] > pc_range[1])
        & (pts[:, 2] > pc_range[2])
        & (pts[:, 0] < pc_range[3])
        & (pts[:, 1] < pc_range[4])
        & (pts[:, 2] < pc_range[5])
    )
    return np.ascontiguousarray(pts[mask], dtype=np.float32)


def hard_voxelize_pillars_np(
    pts: np.ndarray,
    voxel_size: tuple[float, float, float] = POINTPILLARS_VOXEL_SIZE,
    pc_range: tuple[float, float, float, float, float, float] = POINTPILLARS_PC_RANGE,
    max_points: int = POINTPILLARS_MAX_POINTS,
    max_voxels: int = POINTPILLARS_MAX_VOXELS_TEST,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic vectorized hard pillar voxelization matching mmdet3d/PointPillars.

    Returns:
        voxels: (M, max_points, C) float32
        coors: (M, 3) int64 ordered (ix, iy, iz) to match upstream ``coors.flip(-1)``
        num_points: (M,) int64
    """
    c_dim = pts.shape[1] if pts.ndim == 2 else 4
    if pts.size == 0:
        return (
            np.zeros((0, max_points, c_dim), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )

    vx, vy, vz = voxel_size
    x_min, y_min, z_min, x_max, y_max, z_max = pc_range
    nx = round((x_max - x_min) / vx)
    ny = round((y_max - y_min) / vy)
    nz = round((z_max - z_min) / vz)

    ix = np.floor((pts[:, 0] - x_min) / vx).astype(np.int64)
    iy = np.floor((pts[:, 1] - y_min) / vy).astype(np.int64)
    iz = np.floor((pts[:, 2] - z_min) / vz).astype(np.int64)
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
    pts_v = pts[valid]
    ix, iy, iz = ix[valid], iy[valid], iz[valid]
    if pts_v.shape[0] == 0:
        return (
            np.zeros((0, max_points, c_dim), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )

    # Stable sort by linearized pillar key preserves original point arrival order per pillar
    keys = (iz * ny + iy) * nx + ix
    order = np.argsort(keys, kind="stable")
    s_keys = keys[order]
    s_pts = pts_v[order]
    s_ix, s_iy, s_iz = ix[order], iy[order], iz[order]

    uniq_keys, starts, counts = np.unique(s_keys, return_index=True, return_counts=True)
    n_vox = min(int(uniq_keys.shape[0]), max_voxels)
    starts = starts[:n_vox]
    counts = np.minimum(counts[:n_vox], max_points)

    voxels = np.zeros((n_vox, max_points, c_dim), dtype=np.float32)
    coors = np.stack([s_ix[starts], s_iy[starts], s_iz[starts]], axis=1).astype(np.int64)

    # Vectorized scatter into (n_vox, max_points, c_dim)
    pt_offsets = np.arange(s_pts.shape[0], dtype=np.int64) - np.repeat(
        starts, np.diff(np.append(starts, s_pts.shape[0]))
    )[: s_pts.shape[0]] if n_vox == int(uniq_keys.shape[0]) else None

    if pt_offsets is not None:
        keep_pt = pt_offsets < max_points
        vox_ids = np.repeat(
            np.arange(n_vox, dtype=np.int64),
            np.diff(np.append(starts, s_pts.shape[0])),
        )
        voxels[vox_ids[keep_pt], pt_offsets[keep_pt]] = s_pts[keep_pt]
    else:
        for vi in range(n_vox):
            s = int(starts[vi])
            c = int(counts[vi])
            voxels[vi, :c] = s_pts[s : s + c]

    return voxels, coors, counts.astype(np.int64)


class _Anchors:
    def __init__(self, ranges: list[list[float]], sizes: list[list[float]], rotations: list[float]):
        self.ranges = ranges
        self.sizes = sizes
        self.rotations = rotations

    def get_anchors(
        self,
        feature_map_size: tuple[int, int],
        anchor_range: list[float],
        anchor_size: list[float],
        rotations: list[float],
        device: torch.device,
    ) -> torch.Tensor:
        y_l, x_l = feature_map_size
        x_centers = torch.linspace(anchor_range[0], anchor_range[3], x_l + 1, device=device)
        y_centers = torch.linspace(anchor_range[1], anchor_range[4], y_l + 1, device=device)
        z_centers = torch.linspace(anchor_range[2], anchor_range[5], 2, device=device)
        x_centers = x_centers[:x_l] + 0.5 * (x_centers[1] - x_centers[0])
        y_centers = y_centers[:y_l] + 0.5 * (y_centers[1] - y_centers[0])
        z_centers = z_centers[:1] + 0.5 * (z_centers[1] - z_centers[0])
        rots = torch.tensor(rotations, dtype=torch.float32, device=device)

        mg = list(torch.meshgrid(x_centers, y_centers, z_centers, rots, indexing="ij"))
        mg = [g[..., None] for g in mg]
        sz = torch.tensor(anchor_size, dtype=torch.float32, device=device).view(1, 1, 1, 1, 3)
        sz = sz.repeat(x_l, y_l, 1, len(rotations), 1)
        mg.insert(3, sz)
        anchors = torch.cat(mg, dim=-1).permute(2, 1, 0, 3, 4).contiguous()
        return anchors.squeeze(0)  # (y_l, x_l, 2, 7)

    def get_multi_anchors(
        self, feature_map_size: tuple[int, int], device: torch.device
    ) -> torch.Tensor:
        out = [
            self.get_anchors(feature_map_size, r, s, self.rotations, device)[:, :, None, :, :]
            for r, s in zip(self.ranges, self.sizes, strict=True)
        ]
        return torch.cat(out, dim=2)  # (y_l, x_l, 3, 2, 7)


def _anchors2bboxes(anchors: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    da = torch.sqrt(anchors[:, 3] ** 2 + anchors[:, 4] ** 2)
    x = deltas[:, 0] * da + anchors[:, 0]
    y = deltas[:, 1] * da + anchors[:, 1]
    z = deltas[:, 2] * anchors[:, 5] + anchors[:, 2] + anchors[:, 5] / 2.0
    w = anchors[:, 3] * torch.exp(deltas[:, 3])
    length = anchors[:, 4] * torch.exp(deltas[:, 4])
    h = anchors[:, 5] * torch.exp(deltas[:, 5])
    z = z - h / 2.0
    theta = anchors[:, 6] + deltas[:, 6]
    return torch.stack([x, y, z, w, length, h, theta], dim=1)


class _PillarEncoder(nn.Module):
    def __init__(
        self,
        voxel_size: tuple[float, float, float],
        point_cloud_range: tuple[float, float, float, float, float, float],
        in_channel: int = 9,
        out_channel: int = 64,
    ):
        super().__init__()
        self.out_channel = out_channel
        self.vx, self.vy = voxel_size[0], voxel_size[1]
        self.x_offset = voxel_size[0] / 2.0 + point_cloud_range[0]
        self.y_offset = voxel_size[1] / 2.0 + point_cloud_range[1]
        self.x_l = round((point_cloud_range[3] - point_cloud_range[0]) / voxel_size[0])
        self.y_l = round((point_cloud_range[4] - point_cloud_range[1]) / voxel_size[1])
        self.conv = nn.Conv1d(in_channel, out_channel, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_channel, eps=1e-3, momentum=0.01)

    def forward(
        self,
        pillars: torch.Tensor,
        coors_batch: torch.Tensor,
        npoints_per_pillar: torch.Tensor,
    ) -> torch.Tensor:
        device = pillars.device
        n_pts_f = npoints_per_pillar.to(pillars.dtype)[:, None, None].clamp(min=1.0)
        mean_xyz = torch.sum(pillars[:, :, :3], dim=1, keepdim=True) / n_pts_f
        offset_pt_center = pillars[:, :, :3] - mean_xyz
        cx_pi = coors_batch[:, None, 1:2].to(pillars.dtype) * self.vx + self.x_offset
        cy_pi = coors_batch[:, None, 2:3].to(pillars.dtype) * self.vy + self.y_offset
        x_off_pi = pillars[:, :, :1] - cx_pi
        y_off_pi = pillars[:, :, 1:2] - cy_pi

        features = torch.cat([pillars, offset_pt_center, x_off_pi, y_off_pi], dim=-1)
        # Matches upstream mmdet3d/zhulf0804 convention (issue #1150)
        features[:, :, 0:1] = x_off_pi
        features[:, :, 1:2] = y_off_pi

        voxel_ids = torch.arange(0, pillars.size(1), device=device)
        mask = (voxel_ids[None, :] < npoints_per_pillar[:, None]).to(features.dtype)
        features = features * mask[:, :, None]

        features = features.permute(0, 2, 1).contiguous()
        features = F.relu(self.bn(self.conv(features)))
        pooled = torch.max(features, dim=-1)[0]

        bs = int(coors_batch[-1, 0].item()) + 1 if coors_batch.size(0) > 0 else 1
        batched = []
        for i in range(bs):
            idx_m = coors_batch[:, 0] == i
            cur_c = coors_batch[idx_m]
            cur_f = pooled[idx_m]
            canvas = torch.zeros(
                (self.x_l, self.y_l, self.out_channel), dtype=pooled.dtype, device=device
            )
            if cur_c.size(0) > 0:
                canvas[cur_c[:, 1], cur_c[:, 2]] = cur_f
            batched.append(canvas.permute(2, 1, 0).contiguous())
        return torch.stack(batched, dim=0)


class _Backbone(nn.Module):
    def __init__(
        self,
        in_channel: int,
        out_channels: list[int],
        layer_nums: list[int],
        layer_strides: tuple[int, ...] = (2, 2, 2),
    ):
        super().__init__()
        self.multi_blocks = nn.ModuleList()
        cur_c = in_channel
        for out_c, n_lay, stride in zip(out_channels, layer_nums, layer_strides, strict=True):
            layers: list[nn.Module] = [
                nn.Conv2d(cur_c, out_c, 3, stride=stride, bias=False, padding=1),
                nn.BatchNorm2d(out_c, eps=1e-3, momentum=0.01),
                nn.ReLU(inplace=True),
            ]
            for _ in range(n_lay):
                layers.extend(
                    [
                        nn.Conv2d(out_c, out_c, 3, bias=False, padding=1),
                        nn.BatchNorm2d(out_c, eps=1e-3, momentum=0.01),
                        nn.ReLU(inplace=True),
                    ]
                )
            cur_c = out_c
            self.multi_blocks.append(nn.Sequential(*layers))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outs = []
        for blk in self.multi_blocks:
            x = blk(x)
            outs.append(x)
        return outs


class _Neck(nn.Module):
    def __init__(
        self,
        in_channels: list[int],
        upsample_strides: list[int],
        out_channels: list[int],
    ):
        super().__init__()
        self.decoder_blocks = nn.ModuleList()
        for inc, up_s, outc in zip(in_channels, upsample_strides, out_channels, strict=True):
            self.decoder_blocks.append(
                nn.Sequential(
                    nn.ConvTranspose2d(inc, outc, up_s, stride=up_s, bias=False),
                    nn.BatchNorm2d(outc, eps=1e-3, momentum=0.01),
                    nn.ReLU(inplace=True),
                )
            )

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat([blk(f) for blk, f in zip(self.decoder_blocks, feats, strict=True)], dim=1)


class _Head(nn.Module):
    def __init__(self, in_channel: int, n_anchors: int, n_classes: int):
        super().__init__()
        self.conv_cls = nn.Conv2d(in_channel, n_anchors * n_classes, 1)
        self.conv_reg = nn.Conv2d(in_channel, n_anchors * 7, 1)
        self.conv_dir_cls = nn.Conv2d(in_channel, n_anchors * 2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.conv_cls(x), self.conv_reg(x), self.conv_dir_cls(x)


class PointPillarsNet(nn.Module):
    """Exact state_dict-compatible PointPillars network matching zhulf0804/epoch_160.pth."""

    def __init__(
        self,
        nclasses: int = 3,
        voxel_size: tuple[float, float, float] = POINTPILLARS_VOXEL_SIZE,
        point_cloud_range: tuple[float, float, float, float, float, float] = POINTPILLARS_PC_RANGE,
    ):
        super().__init__()
        self.nclasses = nclasses
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range
        self.pillar_encoder = _PillarEncoder(voxel_size, point_cloud_range, 9, 64)
        self.backbone = _Backbone(64, [64, 128, 256], [3, 5, 5])
        self.neck = _Neck([64, 128, 256], [1, 2, 4], [128, 128, 128])
        self.head = _Head(384, 2 * nclasses, nclasses)

        self.anchors_generator = _Anchors(
            ranges=[
                [0.0, -39.68, -0.6, 69.12, 39.68, -0.6],
                [0.0, -39.68, -0.6, 69.12, 39.68, -0.6],
                [0.0, -39.68, -1.78, 69.12, 39.68, -1.78],
            ],
            sizes=[
                [0.6, 0.8, 1.73],
                [0.6, 1.76, 1.73],
                [1.6, 3.9, 1.56],
            ],
            rotations=[0.0, 1.57],
        )
        self._cached_anchors: dict[tuple[int, int, str], torch.Tensor] = {}

    def forward_pillars(
        self,
        pillars: torch.Tensor,
        coors_batch: torch.Tensor,
        npoints_per_pillar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        canvas = self.pillar_encoder(pillars, coors_batch, npoints_per_pillar)
        xs = self.backbone(canvas)
        x = self.neck(xs)
        return self.head(x)

    def _get_anchors(self, h_fm: int, w_fm: int, device: torch.device) -> torch.Tensor:
        key = (h_fm, w_fm, str(device))
        if key not in self._cached_anchors:
            self._cached_anchors[key] = self.anchors_generator.get_multi_anchors(
                (h_fm, w_fm), device
            )
        return self._cached_anchors[key]


def _lidar_bbox_to_cam_box3d(row: np.ndarray, calib: Calibration) -> Box3D:
    """Convert zhulf0804/PointPillars lidar_bbox [xv, yv, zv, w, l, h, ry] to cam_rect Box3D."""
    pos_cam = velo_to_cam_rect(row[:3].reshape(1, 3), calib)[0]
    w, length, h = float(row[3]), float(row[4]), float(row[5])
    ry = _wrap_angle(float(row[6]))
    return Box3D(
        h=h,
        w=w,
        l=length,
        x=float(pos_cam[0]),
        y=float(pos_cam[1]),
        z=float(pos_cam[2]),
        rotation_y=ry,
    )


def _rotated_bev_nms(boxes: list[Box3D], scores: np.ndarray, iou_thr: float = 0.01) -> list[int]:
    order = np.argsort(-scores)
    keep: list[int] = []
    for idx in order:
        i = int(idx)
        cand = boxes[i]
        if any(compute_bev_iou(cand, boxes[k]) > iou_thr for k in keep):
            continue
        keep.append(i)
    return keep


class FrozenPointPillarsDetector:
    """Inference-only wrapper around pretrained PointPillars returning KITTI cam_rect Box3Ds."""

    def __init__(
        self,
        checkpoint_path: Path,
        device: str = "auto",
        score_thr: float = 0.05,
        nms_thr: float = 0.01,
        nms_pre: int = 200,
        max_num: int = 80,
    ):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.score_thr = score_thr
        self.nms_thr = nms_thr
        self.nms_pre = nms_pre
        self.max_num = max_num

        self.model = PointPillarsNet(nclasses=len(POINTPILLARS_CLASSES))
        state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict_batch(
        self,
        clouds_velo: list[np.ndarray],
        calibs: list[Calibration],
        image_sizes: list[tuple[int, int]] | None = None,
        *,
        score_thr: float | None = None,
        fov_filter: bool = True,
    ) -> list[list[Detection3D]]:
        """Run batched frozen PointPillars inference on Velodyne (N, 4) float32 point clouds."""
        bs = len(clouds_velo)
        if bs == 0:
            return []
        thr = self.score_thr if score_thr is None else score_thr
        img_sizes = image_sizes or [(1242, 375)] * bs

        pillars_list: list[torch.Tensor] = []
        coors_list: list[torch.Tensor] = []
        npts_list: list[torch.Tensor] = []
        for b_idx, pc_raw in enumerate(clouds_velo):
            pc = filter_point_cloud_range(pc_raw, self.model.point_cloud_range)
            vox, coor, npts = hard_voxelize_pillars_np(
                pc, self.model.voxel_size, self.model.point_cloud_range
            )
            if vox.shape[0] == 0:
                vox = np.zeros((1, POINTPILLARS_MAX_POINTS, 4), dtype=np.float32)
                coor = np.zeros((1, 3), dtype=np.int64)
                npts = np.ones((1,), dtype=np.int64)
            pillars_list.append(torch.from_numpy(vox))
            pad_c = np.pad(coor, ((0, 0), (1, 0)), mode="constant", constant_values=b_idx)
            coors_list.append(torch.from_numpy(pad_c))
            npts_list.append(torch.from_numpy(npts))

        pillars_t = torch.cat(pillars_list, dim=0).to(self.device, non_blocking=True)
        coors_t = torch.cat(coors_list, dim=0).to(self.device, non_blocking=True)
        npts_t = torch.cat(npts_list, dim=0).to(self.device, non_blocking=True)

        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=(self.device.type == "cuda"),
        ):
            cls_preds, reg_preds, dir_preds = self.model.forward_pillars(
                pillars_t, coors_t, npts_t
            )
        cls_preds = cls_preds.float()
        reg_preds = reg_preds.float()
        dir_preds = dir_preds.float()
        h_fm, w_fm = int(cls_preds.shape[2]), int(cls_preds.shape[3])
        anchors = self.model._get_anchors(h_fm, w_fm, self.device).reshape(-1, 7)

        results: list[list[Detection3D]] = []
        for b_idx in range(bs):
            calib = calibs[b_idx]
            img_sz = img_sizes[b_idx]
            c_map = cls_preds[b_idx].permute(1, 2, 0).reshape(-1, self.model.nclasses)
            r_map = reg_preds[b_idx].permute(1, 2, 0).reshape(-1, 7)
            d_map = dir_preds[b_idx].permute(1, 2, 0).reshape(-1, 2)

            scores_all = torch.sigmoid(c_map)
            dir_cls_all = torch.argmax(d_map, dim=1)

            max_sc = scores_all.max(dim=1).values
            pre_k = min(self.nms_pre, int(max_sc.shape[0]))
            top_idx = torch.topk(max_sc, pre_k).indices
            sc_sub = scores_all[top_idx]
            reg_sub = _anchors2bboxes(anchors[top_idx], r_map[top_idx]).cpu().numpy()
            dir_sub = dir_cls_all[top_idx].cpu().numpy()
            sc_np = sc_sub.cpu().numpy()

            per_frame_dets: list[Detection3D] = []
            for cls_id, cls_name in enumerate(POINTPILLARS_CLASSES):
                col = sc_np[:, cls_id]
                keep_m = col > thr
                if not np.any(keep_m):
                    continue
                b_rows = reg_sub[keep_m].copy()
                d_rows = dir_sub[keep_m]
                s_rows = col[keep_m]

                b_rows[:, -1] = _limit_period(b_rows[:, -1], offset=1.0, period=math.pi)
                b_rows[:, -1] += (1 - d_rows) * math.pi

                cam_boxes = [_lidar_bbox_to_cam_box3d(row, calib) for row in b_rows]
                keep_idx = _rotated_bev_nms(cam_boxes, s_rows, iou_thr=self.nms_thr)
                for ki in keep_idx:
                    cb = cam_boxes[ki]
                    # Filter boxes outside camera FOV to align with KITTI Tracking labels
                    if fov_filter:
                        if cb.z <= 0.5:
                            continue
                        proj = project_box3d_to_2d(cb, calib, img_sz)
                        if proj is None or not proj.is_valid:
                            continue
                    per_frame_dets.append(
                        Detection3D(
                            canonical_class=cls_name,
                            score=round(float(s_rows[ki]), 5),
                            box3d=cb,
                            track_id=-1,
                        )
                    )

            per_frame_dets.sort(key=lambda d: -d.score)
            results.append(per_frame_dets[: self.max_num])
        # Free transient pillar buffers so tight 4 GB laptop GPUs never spill into WDDM RAM
        del pillars_t, coors_t, npts_t, cls_preds, reg_preds, dir_preds
        if self.device.type == "cuda" and torch.cuda.memory_reserved() > 2_000_000_000:
            torch.cuda.empty_cache()
        return results

    def predict_single(
        self,
        pc_velo: np.ndarray,
        calib: Calibration,
        image_size: tuple[int, int] = (1242, 375),
        *,
        score_thr: float | None = None,
        fov_filter: bool = True,
    ) -> list[Detection3D]:
        return self.predict_batch(
            [pc_velo], [calib], [image_size], score_thr=score_thr, fov_filter=fov_filter
        )[0]


def save_detections_3d_json(
    records: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json_dumps_compact(records), encoding="utf-8")
    return output_path


def json_dumps_compact(obj: Any) -> str:
    import json

    return json.dumps(obj, separators=(",", ":"))
