#!/usr/bin/env python3
"""Evaluate tamper detection (cut & bridge fidelity) from model predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import label as nd_label
from skimage.filters import threshold_otsu

from synth_pcb import STRUCTURE_8, conn_metrics, iou


def eval_tamper_preservation(data_dir: Path, method: str = "otsu", pred_dir: Path | None = None, shot_suffix: str = "") -> dict[str, Any]:
    """Check whether clean vs tampered segmentations preserve injected cuts & bridges."""
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    cut_total, cut_detected = 0, 0
    bridge_total, bridge_detected = 0, 0

    for b in meta["boards"]:
        for t in b["tampers"]:
            layer = t["layer"]
            c_info = b["layers"][f"L{layer}_clean"]
            t_info = b["layers"][f"L{layer}_tampered"]

            c_img = np.array(Image.open(data_dir / c_info["image"]))
            t_img = np.array(Image.open(data_dir / t_info["image"]))
            c_gt = np.array(Image.open(data_dir / c_info["mask"])) > 127
            t_gt = np.array(Image.open(data_dir / t_info["mask"])) > 127

            if method == "otsu":
                c_pred = c_img > threshold_otsu(c_img)
                t_pred = t_img > threshold_otsu(t_img)
            elif method == "otsu_open":
                import cv2
                k = np.ones((3, 3), np.uint8)
                c_pred = cv2.morphologyEx((c_img > threshold_otsu(c_img)).astype(np.uint8), cv2.MORPH_OPEN, k) > 0
                t_pred = cv2.morphologyEx((t_img > threshold_otsu(t_img)).astype(np.uint8), cv2.MORPH_OPEN, k) > 0
            elif method == "pred_dir" and pred_dir is not None:
                c_p = pred_dir / f"{b['board_id']}_L{layer}_clean{shot_suffix}.png"
                t_p = pred_dir / f"{b['board_id']}_L{layer}_tampered{shot_suffix}.png"
                if not c_p.exists() or not t_p.exists():
                    continue
                c_pred = np.array(Image.open(c_p)) > 127
                t_pred = np.array(Image.open(t_p)) > 127
            else:
                raise ValueError(f"Unsupported method {method}")

            # Evaluate tampered prediction against CLEAN GT inside tamper locality:
            # A cut should appear as a broken component vs clean GT; a bridge as a merged component vs clean GT.
            cm_vs_clean = conn_metrics(t_pred, c_gt)
            cm_vs_tamp = conn_metrics(t_pred, t_gt)
            x0, y0, x1, y1 = t["bbox"]
            h, w = c_gt.shape
            x0, y0 = max(0, x0 - 2), max(0, y0 - 2)
            x1, y1 = min(w, x1 + 2), min(h, y1 + 2)

            if t["type"] == "cut":
                cut_total += 1
                # Cut detected locally if predicted copper drops significantly inside cut region
                # AND tampered-vs-clean shows break while tampered-vs-tampered stays mostly intact
                cut_region_gt_diff = c_gt[y0:y1, x0:x1] & (~t_gt[y0:y1, x0:x1])
                cut_region_pred_absent = (~t_pred[y0:y1, x0:x1]) & cut_region_gt_diff
                recall_gap = float(cut_region_pred_absent.sum()) / max(1, int(cut_region_gt_diff.sum()))
                if recall_gap >= 0.5 and cm_vs_clean["n_broken"] >= 1:
                    cut_detected += 1

            elif t["type"] == "bridge":
                bridge_total += 1
                br_region_gt_diff = t_gt[y0:y1, x0:x1] & (~c_gt[y0:y1, x0:x1])
                br_region_pred_present = t_pred[y0:y1, x0:x1] & br_region_gt_diff
                recall_br = float(br_region_pred_present.sum()) / max(1, int(br_region_gt_diff.sum()))
                if recall_br >= 0.5 and cm_vs_clean["n_merged_pred"] >= 1:
                    bridge_detected += 1

    return {
        "cut_total": cut_total,
        "cut_detected": cut_detected,
        "cut_recall": round(cut_detected / max(1, cut_total), 4),
        "bridge_total": bridge_total,
        "bridge_detected": bridge_detected,
        "bridge_recall": round(bridge_detected / max(1, bridge_total), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate cut/bridge tamper preservation.")
    parser.add_argument("--data", type=Path, default=Path("data_synth"))
    parser.add_argument("--method", choices=["otsu", "otsu_open", "pred_dir"], default="otsu")
    parser.add_argument("--pred-dir", type=Path, default=None)
    parser.add_argument("--shot-suffix", type=str, default="")
    args = parser.parse_args()

    res = eval_tamper_preservation(args.data, args.method, args.pred_dir, args.shot_suffix)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
