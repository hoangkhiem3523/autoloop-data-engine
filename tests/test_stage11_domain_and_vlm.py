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
    for nb_path in [
        Path("notebooks/01_colab_stage1_1_heavy_vlm_and_night_rain.ipynb"),
        Path("notebooks/02_colab_stage2_pointpillars_3d.ipynb"),
    ]:
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        raw = nb_path.read_text(encoding="utf-8")
        assert "sk-" not in raw and "AIza" not in raw
        nb = json.loads(raw)
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 5
        for cell in nb["cells"]:
            assert cell["cell_type"] in ("markdown", "code")
            assert cell["source"] and "".join(cell["source"]).strip()

