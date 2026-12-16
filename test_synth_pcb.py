#!/usr/bin/env python3
"""Unit tests for synth_pcb connectivity metrics and dataset invariants."""

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import label as nd_label

from synth_pcb import STRUCTURE_8, SynthConfig, _verify_layer_isolation, conn_metrics, generate_dataset, iou


def test_metrics_unit() -> None:
    gt = np.zeros((64, 64), dtype=np.uint8)
    # Component 1: horizontal bar from x=5..30 at y=10..12
    gt[10:13, 5:31] = 255
    # Component 2: horizontal bar from x=5..30 at y=25..27
    gt[25:28, 5:31] = 255
    # Component 3: square pad at y=40..50, x=40..50
    gt[40:51, 40:51] = 255

    # 1) Perfect match
    assert iou(gt, gt) == 1.0
    m0 = conn_metrics(gt, gt)
    assert m0["n_gt"] == 3
    assert m0["broken_rate"] == 0.0
    assert m0["merged_rate"] == 0.0
    assert m0["exact_topo_rate"] == 1.0

    # 2) Tiny 3px gap breaking component 1 -> high IoU (>0.96), 1/3 broken!
    pred_cut = gt.copy()
    pred_cut[10:13, 16:19] = 0
    cut_iou = iou(pred_cut, gt)
    m_cut = conn_metrics(pred_cut, gt)
    assert cut_iou > 0.94, f"Expected high IoU, got {cut_iou}"
    assert m_cut["n_broken"] == 1
    assert m_cut["n_split"] == 1
    assert abs(m_cut["broken_rate"] - 1 / 3) < 1e-6
    assert m_cut["merged_rate"] == 0.0

    # 3) Tiny 1px-wide bridge merging component 1 and component 2 -> high IoU, 2/3 merged!
    pred_bridge = gt.copy()
    pred_bridge[12:26, 15:16] = 255
    br_iou = iou(pred_bridge, gt)
    m_br = conn_metrics(pred_bridge, gt)
    assert br_iou > 0.94, f"Expected high IoU, got {br_iou}"
    assert m_br["n_broken"] == 0
    assert m_br["n_merged_gt"] == 2
    assert m_br["n_merged_pred"] == 1
    assert abs(m_br["merged_rate"] - 2 / 3) < 1e-6


def test_generated_dataset(data_dir: Path = Path("data_synth")) -> None:
    meta_path = data_dir / "meta.json"
    assert meta_path.exists(), f"Missing {meta_path}"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["n_boards"] == len(meta["boards"])
    assert meta["summary"]["total_cuts"] > 0
    assert meta["summary"]["total_bridges"] > 0

    from PIL import Image

    for b in meta["boards"]:
        for key, info in b["layers"].items():
            img_p = data_dir / info["image"]
            msk_p = data_dir / info["mask"]
            net_p = data_dir / info["nets"]
            assert img_p.exists() and msk_p.exists() and net_p.exists()
            msk = np.array(Image.open(msk_p))
            assert iou(msk, msk) == 1.0
            cm = conn_metrics(msk, msk)
            assert cm["broken_rate"] == 0.0 and cm["merged_rate"] == 0.0


def verify_splits_and_tampers(data_dir: Path, expect_randomized: bool = False) -> None:
    """Verify board-level split disjointness, logged randomization, and cut/bridge transitions."""
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    boards = meta["boards"]
    assert len(boards) == meta["n_boards"]

    seen_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    seen_all: set[str] = set()
    cuts_checked = 0
    bridges_checked = 0

    for b in boards:
        bid = b["board_id"]
        sp = b["split"]
        assert sp in seen_by_split, f"Invalid split {sp!r} on {bid}"
        assert bid not in seen_all, f"Duplicate board {bid} across splits"
        seen_all.add(bid)
        seen_by_split[sp].add(bid)

        # Ensure all 4 layer files exist and belong to this single board
        for k, info in b["layers"].items():
            assert (data_dir / info["image"]).exists()
            assert (data_dir / info["mask"]).exists()
            assert (data_dir / info["nets"]).exists()

        if expect_randomized:
            deg = b["degradation"]
            assert 1.0 <= deg["blur"] <= 1.6, f"Out-of-range blur: {deg}"
            assert 0.04 <= deg["noise"] <= 0.20, f"Out-of-range noise: {deg}"
            assert 0.15 <= deg["ghost"] <= 0.50, f"Out-of-range ghost: {deg}"
            widths = list(b["net_widths"].values())
            assert widths and all(w in (2, 3, 4) for w in widths), f"Invalid widths: {widths}"

        # Clean layer isolation invariant
        for l in (0, 1):
            c_nets = np.array(Image.open(data_dir / b["layers"][f"L{l}_clean"]["nets"]))
            _verify_layer_isolation(c_nets)

        # Tamper topology checks grouped per layer
        tampers_by_layer: dict[int, list[dict]] = {0: [], 1: []}
        for t in b["tampers"]:
            tampers_by_layer[int(t["layer"])].append(t)

        for l, ltampers in tampers_by_layer.items():
            if not ltampers:
                continue
            c_msk = np.array(Image.open(data_dir / b["layers"][f"L{l}_clean"]["mask"])) > 127
            t_msk = np.array(Image.open(data_dir / b["layers"][f"L{l}_tampered"]["mask"])) > 127
            c_lbl, n_c = nd_label(c_msk, structure=STRUCTURE_8)
            t_lbl, n_t = nd_label(t_msk, structure=STRUCTURE_8)

            if len(ltampers) == 1:
                t = ltampers[0]
                if t["type"] == "cut":
                    removed = c_msk & (~t_msk)
                    affected_cids = [int(v) for v in np.unique(c_lbl[removed]) if v > 0]
                    assert len(affected_cids) == 1, f"{bid} L{l} cut touched {affected_cids}"
                    cid = affected_cids[0]
                    _, pieces_after = nd_label((c_lbl == cid) & t_msk, structure=STRUCTURE_8)
                    assert pieces_after == 2, f"{bid} L{l} cut produced {pieces_after} pieces (expected 2)"
                    assert n_t == n_c + 1, f"{bid} L{l} expected {n_c + 1} comps, got {n_t}"
                    cuts_checked += 1
                elif t["type"] == "bridge":
                    added = t_msk & (~c_msk)
                    # Find clean components touching a 1px neighborhood of the added bridge
                    dil = cv2.dilate(added.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    merged_cids = [int(v) for v in np.unique(c_lbl[dil]) if v > 0]
                    assert len(merged_cids) == 2, f"{bid} L{l} bridge touched {merged_cids}"
                    resulting_tids = [int(v) for v in np.unique(t_lbl[np.isin(c_lbl, merged_cids)]) if v > 0]
                    assert len(resulting_tids) == 1, f"{bid} L{l} bridge left {resulting_tids} components (expected 1)"
                    assert n_t == n_c - 1, f"{bid} L{l} expected {n_c - 1} comps, got {n_t}"
                    bridges_checked += 1
            else:
                # If a layer has both a cut and a bridge, replay cut first to verify 1->2, then bridge 2->1
                work = c_msk.astype(np.uint8)
                for t in ltampers:
                    w_lbl, n_before = nd_label(work > 0, structure=STRUCTURE_8)
                    if t["type"] == "cut":
                        cx, cy = t["center"]
                        cv2.circle(work, (cx, cy), int(t["radius"]), 0, -1, lineType=cv2.LINE_8)
                        _, n_after = nd_label(work > 0, structure=STRUCTURE_8)
                        assert n_after == n_before + 1
                        cuts_checked += 1
                    elif t["type"] == "bridge":
                        p1, p2 = tuple(t["p1"]), tuple(t["p2"])
                        br_u8 = np.zeros(work.shape, dtype=np.uint8)
                        cv2.line(br_u8, p1, p2, 1, thickness=int(t["width"]), lineType=cv2.LINE_8)
                        dil = cv2.dilate(br_u8, np.ones((3, 3), np.uint8)) > 0
                        touched = [int(v) for v in np.unique(w_lbl[dil]) if v > 0]
                        assert len(touched) == 2
                        work[br_u8 > 0] = 1
                        w_after_lbl, n_after = nd_label(work > 0, structure=STRUCTURE_8)
                        assert len([int(v) for v in np.unique(w_after_lbl[np.isin(w_lbl, touched)]) if v > 0]) == 1
                        assert n_after == n_before - 1
                        bridges_checked += 1

    # Pairwise disjointness across splits
    assert seen_by_split["train"].isdisjoint(seen_by_split["val"])
    assert seen_by_split["train"].isdisjoint(seen_by_split["test"])
    assert seen_by_split["val"].isdisjoint(seen_by_split["test"])
    assert cuts_checked > 0 and bridges_checked > 0


def test_board_splits_and_randomize_tampers() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        generate_dataset(tmp_dir, n_boards=12, seed=7, cfg=SynthConfig(randomize=True))
        verify_splits_and_tampers(tmp_dir, expect_randomized=True)


def test_regression_default_byte_identical() -> None:
    ref_dir = Path("data_synth")
    assert ref_dir.exists(), "Expected existing data_synth directory for regression check"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        generate_dataset(tmp_dir, n_boards=20, seed=0, cfg=SynthConfig(randomize=False))
        verify_splits_and_tampers(tmp_dir, expect_randomized=False)
        for sub in ("images", "masks", "nets"):
            ref_files = sorted((ref_dir / sub).glob("*.png"))
            new_files = sorted((tmp_dir / sub).glob("*.png"))
            assert [p.name for p in ref_files] == [p.name for p in new_files]
            for rp, np_path in zip(ref_files, new_files):
                assert rp.read_bytes() == np_path.read_bytes(), f"Mismatch in {sub}/{rp.name}"


if __name__ == "__main__":
    test_metrics_unit()
    test_generated_dataset()
    test_board_splits_and_randomize_tampers()
    test_regression_default_byte_identical()
    if Path("data_v2/meta.json").exists():
        verify_splits_and_tampers(Path("data_v2"), expect_randomized=True)
    print("All synth_pcb unit and dataset checks passed!")
