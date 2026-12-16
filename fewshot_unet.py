#!/usr/bin/env python3
"""Train and evaluate a few-shot PyTorch U-Net on synthetic PCB X-ray layers.

Evaluates 1-shot, 3-shot, and 5-shot regimes (using K training layer masks) on
held-out test layers, reporting pixel IoU alongside `conn_metrics()` (broken
and merged component rates) to test whether learned models exhibit high IoU
while still breaking thin traces.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from synth_pcb import conn_metrics, iou


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetSmall(nn.Module):
    """Lightweight 4-stage U-Net suitable for CPU/M1 few-shot experiments."""

    def __init__(self, base: int = 24) -> None:
        super().__init__()
        self.enc1 = DoubleConv(1, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.bottleneck = DoubleConv(base * 4, base * 8)

        self.dec3 = DoubleConv(base * 8 + base * 4, base * 4)
        self.dec2 = DoubleConv(base * 4 + base * 2, base * 2)
        self.dec1 = DoubleConv(base * 2 + base, base)
        self.head = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))

        d3 = F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


def dice_loss_with_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(2, 3))
    denom = probs.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    return 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()


def load_layer_pairs(data_dir: Path, meta: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """Split boards so boards 0..4 provide few-shot prompts and 5..N-1 are held out."""
    train_pool: list[dict] = []
    test_pool: list[dict] = []

    for idx, b in enumerate(meta["boards"]):
        # For train shots, use clean layers from the first 5 boards (up to 10 layers).
        if idx < 5:
            for layer in (0, 1):
                info = b["layers"][f"L{layer}_clean"]
                train_pool.append(
                    {
                        "id": f"{b['board_id']}_L{layer}_clean",
                        "image": np.array(Image.open(data_dir / info["image"]), dtype=np.float32) / 255.0,
                        "mask": (np.array(Image.open(data_dir / info["mask"]), dtype=np.float32) > 127).astype(np.float32),
                    }
                )
        else:
            for variant in ("clean", "tampered"):
                for layer in (0, 1):
                    info = b["layers"][f"L{layer}_{variant}"]
                    test_pool.append(
                        {
                            "id": f"{b['board_id']}_L{layer}_{variant}",
                            "variant": variant,
                            "layer": layer,
                            "image": np.array(Image.open(data_dir / info["image"]), dtype=np.float32) / 255.0,
                            "mask": (np.array(Image.open(data_dir / info["mask"]), dtype=np.float32) > 127).astype(np.float32),
                        }
                    )
    return train_pool, test_pool


def sample_batch(
    train_items: list[dict],
    rng: np.random.Generator,
    batch_size: int = 8,
    crop_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for _ in range(batch_size):
        item = train_items[int(rng.integers(0, len(train_items)))]
        img, msk = item["image"], item["mask"]
        h, w = img.shape
        r0 = int(rng.integers(0, h - crop_size + 1))
        c0 = int(rng.integers(0, w - crop_size + 1))
        xi = img[r0 : r0 + crop_size, c0 : c0 + crop_size]
        yi = msk[r0 : r0 + crop_size, c0 : c0 + crop_size]
        k_rot = int(rng.integers(0, 4))
        if k_rot:
            xi = np.rot90(xi, k_rot)
            yi = np.rot90(yi, k_rot)
        if rng.random() < 0.5:
            xi = np.fliplr(xi)
            yi = np.fliplr(yi)
        xs.append(xi.copy())
        ys.append(yi.copy())
    tx = torch.from_numpy(np.stack(xs))[:, None, :, :]
    ty = torch.from_numpy(np.stack(ys))[:, None, :, :]
    return tx, ty


def train_and_eval_kshot(
    train_pool: list[dict],
    test_pool: list[dict],
    shots: int,
    steps: int = 90,
    lr: float = 3e-3,
    seed: int = 0,
    base_ch: int = 16,
    crop_size: int = 192,
    batch_size: int = 4,
    save_preds_dir: Path | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Select distinct boards first (L0 of boards 0..shots-1)
    selected = [train_pool[i * 2] for i in range(min(shots, len(train_pool) // 2))]
    if len(selected) < shots:
        selected = train_pool[:shots]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = UNetSmall(base=base_ch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    bce = nn.BCEWithLogitsLoss()

    model.train()
    for step in range(steps):
        xb, yb = sample_batch(selected, rng, batch_size=batch_size, crop_size=crop_size)
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = 0.5 * bce(logits, yb) + 0.5 * dice_loss_with_logits(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    ious, brokens, mergeds, exacts = [], [], [], []
    if save_preds_dir is not None:
        save_preds_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for idx, item in enumerate(test_pool):
            x = torch.from_numpy(item["image"])[None, None, :, :].to(device)
            prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
            pred = prob > 0.5
            gt = item["mask"] > 0.5

            ious.append(iou(pred, gt))
            cm = conn_metrics(pred, gt)
            brokens.append(cm["broken_rate"])
            mergeds.append(cm["merged_rate"])
            exacts.append(cm["exact_topo_rate"])

            if save_preds_dir is not None and idx < 8:
                Image.fromarray((pred.astype(np.uint8)) * 255, mode="L").save(
                    save_preds_dir / f"{item['id']}_unet_{shots}shot.png"
                )

    return {
        "shots": int(shots),
        "n_test": len(test_pool),
        "iou_mean": round(float(np.mean(ious)), 4),
        "iou_std": round(float(np.std(ious)), 4),
        "broken_rate": round(float(np.mean(brokens)), 4),
        "merged_rate": round(float(np.mean(mergeds)), 4),
        "exact_topo_rate": round(float(np.mean(exacts)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Few-shot U-Net benchmark with connectivity metrics.")
    parser.add_argument("--data", type=Path, default=Path("data_synth"))
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--steps", type=int, default=90)
    parser.add_argument("--base-ch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/fewshot_unet.csv"))
    parser.add_argument("--save-preds", type=Path, default=Path("outputs/unet_preds"))
    args = parser.parse_args()

    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
    train_pool, test_pool = load_layer_pairs(args.data, meta)
    print(f"Loaded {args.data} (TW={meta['config']['tw']}, noise={meta['config']['noise']}, blur={meta['config']['blur']}, ghost={meta['config']['ghost']}) | train_pool={len(train_pool)} test_pool={len(test_pool)}", flush=True)

    rows = []
    for k in args.shots:
        res = train_and_eval_kshot(
            train_pool,
            test_pool,
            shots=k,
            steps=args.steps,
            seed=args.seed,
            base_ch=args.base_ch,
            save_preds_dir=args.save_preds,
        )
        rows.append(res)
        print(
            f"[U-Net {k}-shot] IoU={res['iou_mean']:.4f} (±{res['iou_std']:.4f}) "
            f"| broken={res['broken_rate']*100:5.2f}% | merged={res['merged_rate']*100:5.2f}% | exact={res['exact_topo_rate']*100:5.2f}%",
            flush=True,
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
