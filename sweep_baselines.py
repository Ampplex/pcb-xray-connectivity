#!/usr/bin/env python3
"""Sweep Otsu and fixed/adaptive threshold baselines across X-ray degradations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu

from synth_pcb import SynthConfig, conn_metrics, generate_board_geometry, iou, render_xray_layer


def eval_threshold_on_dir(data_dir: Path, method: str = "otsu", fixed_thresh: int = 128) -> dict:
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    ious, brokens, mergeds, exacts = [], [], [], []

    for b in meta["boards"]:
        for variant in ("clean", "tampered"):
            for layer in (0, 1):
                info = b["layers"][f"L{layer}_{variant}"]
                img = np.array(Image.open(data_dir / info["image"]))
                gt = np.array(Image.open(data_dir / info["mask"])) > 127
                if method == "otsu":
                    t = threshold_otsu(img)
                    pred = img > t
                elif method == "fixed":
                    pred = img > fixed_thresh
                elif method == "otsu_open":
                    t = threshold_otsu(img)
                    pred = cv2.morphologyEx((img > t).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
                else:
                    raise ValueError(f"Unknown method: {method}")

                ious.append(iou(pred, gt))
                cm = conn_metrics(pred, gt)
                brokens.append(cm["broken_rate"])
                mergeds.append(cm["merged_rate"])
                exacts.append(cm["exact_topo_rate"])

    return {
        "n_layers": len(ious),
        "iou_mean": float(np.mean(ious)),
        "broken_rate_mean": float(np.mean(brokens)),
        "merged_rate_mean": float(np.mean(mergeds)),
        "exact_topo_mean": float(np.mean(exacts)),
    }


def run_degradation_sweep(n_boards: int = 8, seed: int = 42, out_csv: Path = Path("outputs/otsu_sweep.csv")) -> list[dict]:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Pre-generate clean board geometries per TW to isolate rendering effects cleanly
    geoms_by_tw: dict[int, list] = {}
    for tw in (2, 3, 4):
        cfg_base = SynthConfig(tw=tw)
        geoms_by_tw[tw] = [generate_board_geometry(rng, cfg_base) for _ in range(n_boards)]

    settings = [
        # (label, tw, blur, noise, ghost)
        ("clean_default", 3, 1.2, 0.06, 0.25),
        ("thin_trace", 2, 1.2, 0.06, 0.25),
        ("moderate_noise", 3, 1.2, 0.14, 0.30),
        ("heavy_noise", 3, 1.2, 0.24, 0.30),
        ("thin_heavy_noise", 2, 1.2, 0.22, 0.30),
        ("heavy_blur", 3, 2.6, 0.08, 0.35),
        ("heavy_ghost", 3, 1.4, 0.08, 0.65),
        ("harsh_all", 2, 1.8, 0.20, 0.45),
    ]

    rows: list[dict] = []
    for label, tw, blur, noise, ghost in settings:
        cfg = SynthConfig(tw=tw, blur=blur, noise=noise, ghost=ghost, ghost_blur=max(1.5, blur * 1.4))
        stats = {m: {"ious": [], "brokens": [], "mergeds": [], "exacts": []} for m in ("otsu", "fixed_128", "fixed_145")}
        for bi, (clean_mask, _, pad_via_mask, _) in enumerate(geoms_by_tw[tw]):
            for l in (0, 1):
                r_rng = np.random.default_rng(seed * 100 + bi * 10 + l)
                img = render_xray_layer(r_rng, clean_mask[l], clean_mask[1 - l], pad_via_mask[l], cfg)
                gt = clean_mask[l] > 127
                preds = {
                    "otsu": img > threshold_otsu(img),
                    "fixed_128": img > 128,
                    "fixed_145": img > 145,
                }
                for m, pred in preds.items():
                    stats[m]["ious"].append(iou(pred, gt))
                    cm = conn_metrics(pred, gt)
                    stats[m]["brokens"].append(cm["broken_rate"])
                    stats[m]["mergeds"].append(cm["merged_rate"])
                    stats[m]["exacts"].append(cm["exact_topo_rate"])

        for m, st in stats.items():
            rows.append(
                {
                    "setting": label,
                    "method": m,
                    "tw": tw,
                    "blur": blur,
                    "noise": noise,
                    "ghost": ghost,
                    "iou": round(float(np.mean(st["ious"])), 4),
                    "broken_rate": round(float(np.mean(st["brokens"])), 4),
                    "merged_rate": round(float(np.mean(st["mergeds"])), 4),
                    "exact_topo_rate": round(float(np.mean(st["exacts"])), 4),
                }
            )

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Otsu/threshold baselines and sweep degradations.")
    parser.add_argument("--data", type=Path, default=Path("data_synth"))
    parser.add_argument("--n-sweep", type=int, default=8)
    args = parser.parse_args()

    if (args.data / "meta.json").exists():
        for m in ("otsu", "otsu_open", "fixed"):
            res = eval_threshold_on_dir(args.data, method=m)
            print(f"[{args.data} | {m:9s}] IoU={res['iou_mean']:.4f} | broken={res['broken_rate_mean']*100:5.2f}% | merged={res['merged_rate_mean']*100:5.2f}% | exact={res['exact_topo_mean']*100:5.2f}%")

    print("\n--- Degradation Sweep (Otsu & Fixed Thresholds) ---")
    rows = run_degradation_sweep(n_boards=args.n_sweep)
    for r in rows:
        print(
            f"{r['setting']:18s} | {r['method']:9s} | TW={r['tw']} blur={r['blur']:.1f} noise={r['noise']:.2f} ghost={r['ghost']:.2f} "
            f"| IoU={r['iou']:.4f} | broken={r['broken_rate']*100:5.2f}% | merged={r['merged_rate']*100:5.2f}% | exact={r['exact_topo_rate']*100:5.2f}%"
        )


if __name__ == "__main__":
    main()
