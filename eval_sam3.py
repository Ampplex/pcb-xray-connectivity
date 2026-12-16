#!/usr/bin/env python3
"""Prompt-only SAM 3 evaluation script for synthetic PCB X-ray layers.

Supports multiple SAM 3 loading backends (depending on your environment/access):
  1. `sam3`        : Official Meta `facebookresearch/sam3` package (`Sam3Processor`)
  2. `hf_sam3`     : Hugging Face `transformers` (`Sam3Model` / `Sam3Processor`)
  3. `ultralytics` : `ultralytics.SAM` with `sam3.pt` / `sam3.1_multiplex.pt`
  4. `eval_dir`    : Evaluate pre-computed SAM 3 mask predictions saved to disk

In 1-to-5 shot prompt-only mode, `k` reference `(image, mask)` examples from
boards `0..k-1` are used (without any weight training) to build visual prompts
for held-out boards `5..N-1`, and every prediction is evaluated with `iou()` and
`conn_metrics()`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import label as nd_label

from synth_pcb import conn_metrics, iou


def build_incontext_prompts_from_examples(
    support_pairs: list[tuple[np.ndarray, np.ndarray]],
    target_img: np.ndarray,
    n_pos: int = 12,
    n_neg: int = 8,
    min_dist: int = 24,
) -> dict[str, Any]:
    """Derive positive/negative point & box prompts on `target_img` from k mask examples.

    Uses foreground/background intensity & local contrast statistics computed
    strictly from the `k` reference `(image, mask)` examples (zero weight updates).
    """
    fg_vals = np.concatenate([img[msk > 127].astype(np.float32) for img, msk in support_pairs])
    bg_vals = np.concatenate([img[msk <= 127].astype(np.float32) for img, msk in support_pairs])

    fg_mu, fg_std = float(fg_vals.mean()), max(1e-3, float(fg_vals.std()))
    bg_mu, bg_std = float(bg_vals.mean()), max(1e-3, float(bg_vals.std()))

    # Log-likelihood ratio map (Gaussian approximation from k support masks)
    t_f = target_img.astype(np.float32)
    ll_fg = -0.5 * ((t_f - fg_mu) / fg_std) ** 2 - np.log(fg_std)
    ll_bg = -0.5 * ((t_f - bg_mu) / bg_std) ** 2 - np.log(bg_std)
    score_map = ll_fg - ll_bg

    # Smooth slightly to suppress isolated pixel noise spikes
    score_smooth = cv2.GaussianBlur(score_map, (5, 5), 1.0)

    def pick_spaced_points(field: np.ndarray, k_pts: int, largest: bool = True) -> list[list[int]]:
        flat_idx = np.argsort(field.ravel())
        if largest:
            flat_idx = flat_idx[::-1]
        h, w = field.shape
        pts: list[list[int]] = []
        for idx in flat_idx:
            y, x = divmod(int(idx), w)
            if all((x - px) ** 2 + (y - py) ** 2 >= min_dist ** 2 for px, py in pts):
                pts.append([int(x), int(y)])
                if len(pts) >= k_pts:
                    break
        return pts

    pos_pts = pick_spaced_points(score_smooth, n_pos, largest=True)
    neg_pts = pick_spaced_points(score_smooth, n_neg, largest=False)

    # Candidate bounding boxes from high-confidence foreground regions
    cand_bin = (score_smooth > 1.0).astype(np.uint8)
    lbl, n_c = nd_label(cand_bin)
    boxes: list[list[int]] = []
    for cid in range(1, n_c + 1):
        ys, xs = np.where(lbl == cid)
        if len(xs) >= 12:
            boxes.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])

    return {
        "pos_points": pos_pts,
        "neg_points": neg_pts,
        "points": pos_pts + neg_pts,
        "labels": [1] * len(pos_pts) + [0] * len(neg_pts),
        "boxes_xyxy": boxes,
        "support_fg_mu": fg_mu,
        "support_bg_mu": bg_mu,
    }


def load_splits(data_dir: Path, n_support_max: int = 5) -> tuple[list[dict], list[dict]]:
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    support_pool, test_pool = [], []
    for idx, b in enumerate(meta["boards"]):
        if idx < n_support_max:
            info = b["layers"]["L0_clean"]
            support_pool.append(
                {
                    "id": f"{b['board_id']}_L0_clean",
                    "image_path": data_dir / info["image"],
                    "mask_path": data_dir / info["mask"],
                }
            )
        else:
            for variant in ("clean", "tampered"):
                for layer in (0, 1):
                    info = b["layers"][f"L{layer}_{variant}"]
                    test_pool.append(
                        {
                            "id": f"{b['board_id']}_L{layer}_{variant}",
                            "image_path": data_dir / info["image"],
                            "mask_path": data_dir / info["mask"],
                        }
                    )
    return support_pool, test_pool


def predict_with_backend(
    backend: str,
    checkpoint: str,
    text_prompt: str,
    target_path: Path,
    prompts: dict[str, Any],
    cache: dict[str, Any],
) -> np.ndarray:
    """Run SAM 3 inference on one image and return a boolean foreground union mask."""
    img_pil = Image.open(target_path).convert("RGB")
    w, h = img_pil.size

    if backend == "sam3":
        try:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as exc:
            raise RuntimeError(
                "Official `sam3` package not found. Install from https://github.com/facebookresearch/sam3"
            ) from exc

        if "model" not in cache:
            cache["model"] = build_sam3_image_model(checkpoint_path=checkpoint) if checkpoint else build_sam3_image_model()
            cache["proc"] = Sam3Processor(cache["model"])

        proc = cache["proc"]
        state = proc.set_image(img_pil)
        if text_prompt:
            state = proc.set_text_prompt(state=state, prompt=text_prompt)
        for box in prompts["boxes_xyxy"][:5]:
            x0, y0, x1, y1 = box
            cxcywh = [(x0 + x1) / (2 * w), (y0 + y1) / (2 * h), (x1 - x0) / w, (y1 - y0) / h]
            state = proc.add_geometric_prompt(state=state, box=cxcywh, label=True)

        masks = state.get("masks", [])
        if len(masks) == 0:
            return np.zeros((h, w), dtype=bool)
        union = np.zeros((h, w), dtype=bool)
        for m in masks:
            arr = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
            union |= np.squeeze(arr) > 0.5
        return union

    if backend == "hf_sam3":
        try:
            import torch
            from transformers import Sam3Model, Sam3Processor
        except ImportError as exc:
            raise RuntimeError(
                "`Sam3Model` not found in installed `transformers`. Upgrade transformers (>=4.57) and log in to Hugging Face (`facebook/sam3`)."
            ) from exc

        if "model" not in cache:
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            model_id = checkpoint or "facebook/sam3"
            cache["device"] = device
            cache["model"] = Sam3Model.from_pretrained(model_id).to(device).eval()
            cache["proc"] = Sam3Processor.from_pretrained(model_id)

        inputs = cache["proc"](
            images=img_pil,
            text=text_prompt or "copper circuit trace",
            return_tensors="pt",
        ).to(cache["device"])
        with torch.no_grad():
            outputs = cache["model"](**inputs)
        results = cache["proc"].post_process_instance_segmentation(
            outputs, threshold=0.35, mask_threshold=0.5, target_sizes=[(h, w)]
        )[0]
        masks = results.get("masks", [])
        if len(masks) == 0:
            return np.zeros((h, w), dtype=bool)
        union = np.zeros((h, w), dtype=bool)
        for m in masks:
            union |= m.detach().cpu().numpy() > 0.5
        return union

    if backend == "ultralytics":
        try:
            from ultralytics import SAM
        except ImportError as exc:
            raise RuntimeError("`ultralytics` not installed. Run `pip install ultralytics`.") from exc

        if "model" not in cache:
            cache["model"] = SAM(checkpoint or "sam3.pt")
        model = cache["model"]
        kwargs: dict[str, Any] = {"source": str(target_path), "verbose": False}
        if text_prompt:
            kwargs["prompt"] = text_prompt
        elif prompts["points"]:
            kwargs["points"] = prompts["points"]
            kwargs["labels"] = prompts["labels"]
        results = model(**kwargs)
        union = np.zeros((h, w), dtype=bool)
        for res in results:
            if res.masks is not None and res.masks.data is not None:
                for m in res.masks.data:
                    union |= m.detach().cpu().numpy() > 0.5
        return union

    raise ValueError(f"Unsupported backend: {backend}")


def evaluate_directory_predictions(data_dir: Path, preds_dir: Path) -> dict[str, Any]:
    """Evaluate pre-saved binary prediction PNGs matching `<id>.png` in `preds_dir`."""
    _, test_pool = load_splits(data_dir)
    ious, brokens, mergeds, exacts = [], [], [], []
    missing = 0
    for item in test_pool:
        pred_path = preds_dir / f"{item['id']}.png"
        if not pred_path.exists():
            missing += 1
            continue
        pred = np.array(Image.open(pred_path)) > 127
        gt = np.array(Image.open(item["mask_path"])) > 127
        ious.append(iou(pred, gt))
        cm = conn_metrics(pred, gt)
        brokens.append(cm["broken_rate"])
        mergeds.append(cm["merged_rate"])
        exacts.append(cm["exact_topo_rate"])

    if not ious:
        raise FileNotFoundError(f"No matching prediction masks found in {preds_dir}")
    return {
        "n_eval": len(ious),
        "n_missing": missing,
        "iou_mean": round(float(np.mean(ious)), 4),
        "broken_rate": round(float(np.mean(brokens)), 4),
        "merged_rate": round(float(np.mean(mergeds)), 4),
        "exact_topo_rate": round(float(np.mean(exacts)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SAM 3 prompt-only on synthetic PCB X-ray data.")
    parser.add_argument("--data", type=Path, default=Path("data_synth"))
    parser.add_argument(
        "--backend",
        choices=["sam3", "hf_sam3", "ultralytics", "eval_dir"],
        default="hf_sam3",
        help="SAM 3 backend (or eval_dir for pre-computed masks).",
    )
    parser.add_argument("--checkpoint", type=str, default="", help="Model ID or checkpoint path")
    parser.add_argument("--text-prompt", type=str, default="copper PCB traces and pads")
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--preds-dir", type=Path, default=Path("outputs/sam3_preds"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/sam3_eval.csv"))
    args = parser.parse_args()

    if args.backend == "eval_dir":
        res = evaluate_directory_predictions(args.data, args.preds_dir)
        print(
            f"[SAM3 eval_dir | {args.preds_dir}] n={res['n_eval']} "
            f"| IoU={res['iou_mean']:.4f} | broken={res['broken_rate']*100:5.2f}% "
            f"| merged={res['merged_rate']*100:5.2f}% | exact={res['exact_topo_rate']*100:5.2f}%"
        )
        return

    support_pool, test_pool = load_splits(args.data, n_support_max=max(args.shots))
    support_loaded = [
        (np.array(Image.open(s["image_path"])), np.array(Image.open(s["mask_path"])))
        for s in support_pool
    ]

    cache: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    args.preds_dir.mkdir(parents=True, exist_ok=True)

    for k in args.shots:
        k_support = support_loaded[:k]
        ious, brokens, mergeds, exacts = [], [], [], []
        for item in test_pool:
            target_img = np.array(Image.open(item["image_path"]))
            gt = np.array(Image.open(item["mask_path"])) > 127
            prompts = build_incontext_prompts_from_examples(k_support, target_img)
            pred = predict_with_backend(
                args.backend, args.checkpoint, args.text_prompt, item["image_path"], prompts, cache
            )
            Image.fromarray((pred.astype(np.uint8)) * 255, mode="L").save(
                args.preds_dir / f"{item['id']}_{k}shot.png"
            )
            ious.append(iou(pred, gt))
            cm = conn_metrics(pred, gt)
            brokens.append(cm["broken_rate"])
            mergeds.append(cm["merged_rate"])
            exacts.append(cm["exact_topo_rate"])

        row = {
            "backend": args.backend,
            "shots": int(k),
            "n_test": len(test_pool),
            "iou_mean": round(float(np.mean(ious)), 4),
            "broken_rate": round(float(np.mean(brokens)), 4),
            "merged_rate": round(float(np.mean(mergeds)), 4),
            "exact_topo_rate": round(float(np.mean(exacts)), 4),
        }
        rows.append(row)
        print(
            f"[SAM3 {args.backend} | {k}-shot] IoU={row['iou_mean']:.4f} "
            f"| broken={row['broken_rate']*100:5.2f}% | merged={row['merged_rate']*100:5.2f}% "
            f"| exact={row['exact_topo_rate']*100:5.2f}%"
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
