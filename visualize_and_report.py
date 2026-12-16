#!/usr/bin/env python3
"""Visualize clean/tampered synthetic PCB X-rays, masks, and error overlays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import label as nd_label
from skimage.filters import threshold_otsu

from synth_pcb import STRUCTURE_8, conn_metrics, iou


def make_board_overview(data_dir: Path, board_idx: int = 0, out_path: Path = Path("outputs/board_overview.png")) -> None:
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    b = meta["boards"][board_idx]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=140)
    for row, layer in enumerate((0, 1)):
        c_info = b["layers"][f"L{layer}_clean"]
        t_info = b["layers"][f"L{layer}_tampered"]

        c_img = np.array(Image.open(data_dir / c_info["image"]))
        c_msk = np.array(Image.open(data_dir / c_info["mask"])) > 127
        t_img = np.array(Image.open(data_dir / t_info["image"]))
        t_msk = np.array(Image.open(data_dir / t_info["mask"])) > 127

        # Difference highlight: red = cut (removed copper), lime = bridge (added copper)
        diff_rgb = np.stack([t_img, t_img, t_img], axis=-1).astype(np.float32) / 255.0
        removed = c_msk & (~t_msk)
        added = t_msk & (~c_msk)
        diff_rgb[removed] = [1.0, 0.2, 0.2]
        diff_rgb[added] = [0.2, 1.0, 0.2]

        panels = [
            (c_img, f"L{layer} Clean X-Ray", "gray"),
            (c_msk, f"L{layer} Clean GT ({c_info['n_components']} comps)", "gray"),
            (t_img, f"L{layer} Tampered X-Ray", "gray"),
            (diff_rgb, f"L{layer} Tamper Diff (Cut=Red, Bridge=Green)", None),
        ]
        for col, (arr, title, cmap) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(arr, cmap=cmap)
            ax.set_title(title, fontsize=10)
            ax.axis("off")

    t_summary = ", ".join(f"{t['type']}@L{t['layer']}" for t in b["tampers"])
    fig.suptitle(f"{b['board_id']} | nets={b['n_nets']} | tampers: {t_summary}", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_error_comparison(
    data_dir: Path,
    pred_path: Path | None,
    layer_id: str,
    out_path: Path = Path("outputs/error_comparison.png"),
) -> None:
    """Plot GT vs Otsu vs Model prediction with broken/merged components highlighted."""
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    img_path = data_dir / "images" / f"{layer_id}.png"
    msk_path = data_dir / "masks" / f"{layer_id}.png"
    img = np.array(Image.open(img_path))
    gt = np.array(Image.open(msk_path)) > 127

    otsu_pred = img > threshold_otsu(img)
    otsu_iou = iou(otsu_pred, gt)
    otsu_cm = conn_metrics(otsu_pred, gt)

    cols = 3 if pred_path is None or not pred_path.exists() else 4
    fig, axes = plt.subplots(1, cols, figsize=(4.5 * cols, 4.5), dpi=150)

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title(f"{layer_id}\nX-Ray Input", fontsize=10)

    axes[1].imshow(gt, cmap="gray")
    axes[1].set_title("Ground Truth Copper", fontsize=10)

    axes[2].imshow(otsu_pred, cmap="gray")
    axes[2].set_title(
        f"Otsu Baseline\nIoU={otsu_iou:.3f} | brk={otsu_cm['broken_rate']*100:.1f}% mrg={otsu_cm['merged_rate']*100:.1f}%",
        fontsize=9,
    )

    if cols == 4 and pred_path is not None:
        m_pred = np.array(Image.open(pred_path)) > 127
        m_iou = iou(m_pred, gt)
        m_cm = conn_metrics(m_pred, gt)
        # Overlay FN in red (missing gaps), FP in cyan
        overlay = np.zeros((*gt.shape, 3), dtype=np.float32)
        tp = gt & m_pred
        fn = gt & (~m_pred)
        fp = (~gt) & m_pred
        overlay[tp] = [1.0, 1.0, 1.0]
        overlay[fn] = [1.0, 0.2, 0.2]
        overlay[fp] = [0.2, 0.8, 1.0]
        axes[3].imshow(overlay)
        axes[3].set_title(
            f"Model (White=TP, Red=Gap, Cyan=FP)\nIoU={m_iou:.3f} | brk={m_cm['broken_rate']*100:.1f}% mrg={m_cm['merged_rate']*100:.1f}%",
            fontsize=9,
        )

    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create inspection visualizations.")
    parser.add_argument("--data", type=Path, default=Path("data_synth"))
    parser.add_argument("--board-idx", type=int, default=0)
    parser.add_argument("--pred", type=Path, default=None)
    parser.add_argument("--layer-id", type=str, default="board_005_L0_clean")
    args = parser.parse_args()

    make_board_overview(args.data, args.board_idx, Path("outputs/board_overview.png"))
    make_error_comparison(args.data, args.pred, args.layer_id, Path("outputs/error_comparison.png"))
    print("Saved outputs/board_overview.png and outputs/error_comparison.png")


if __name__ == "__main__":
    main()
