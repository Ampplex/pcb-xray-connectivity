"""
connectsam_lora.py - ConnectSAM: Frozen SAM + LoRA + soft-clDice few-shot segmentation,
oracle-free exemplar prompt-only baseline, Hann-blended uniform tiling, and mask export
for end-to-end RQ3 graph tamper evaluation.

Recommended execution: Google Colab GPU (T4 / L4 / A100).
Install once on Colab:
  pip install -q transformers accelerate networkx scikit-image scipy opencv-python-headless

Usage:
  # Prompt-only baseline (zero training)
  python3 connectsam_lora.py --root data_v2 --mode prompt_only --shots 1 5 --eval_split val

  # LoRA BCE+Dice vs LoRA BCE+Dice+clDice (with optional tiling & RQ3 mask export)
  python3 connectsam_lora.py --root data_v2 --mode lora --backbone sam_vit_b \
      --shots 1 3 5 --seeds 3 --steps 150 --lora_r 8 --alpha 0.5 \
      --eval_split test --export_pred_dir preds_connectsam

  # Run RQ3 tamper detection on exported ConnectSAM masks
  python3 graph_tamper_pipeline.py --root data_v2 --split test --pred_mode dir \
      --pred_dir preds_connectsam/K5_lora_cldice_seed0
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, SamModel

from eval_protocol import cluster_bootstrap, fmt, load_split, paired_bootstrap, per_board_table


# =====================================================================
# 1. Losses (Dice + Differentiable soft-clDice)
# =====================================================================
def soft_erode(x: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-x, (3, 1), 1, (1, 0))
    p2 = -F.max_pool2d(-x, (1, 3), 1, (0, 1))
    return torch.min(p1, p2)


def soft_dilate(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(x, 3, 1, 1)


def soft_open(x: torch.Tensor) -> torch.Tensor:
    return soft_dilate(soft_erode(x))


def soft_skel(x: torch.Tensor, iters: int = 4) -> torch.Tensor:
    skel = F.relu(x - soft_open(x))
    for _ in range(iters):
        x = soft_erode(x)
        delta = F.relu(x - soft_open(x))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cl_dice_loss(prob: torch.Tensor, target: torch.Tensor, iters: int = 4, eps: float = 1.0) -> torch.Tensor:
    sp, st = soft_skel(prob, iters), soft_skel(target, iters)
    tprec = ((sp * target).sum() + eps) / (sp.sum() + eps)
    tsens = ((st * prob).sum() + eps) / (st.sum() + eps)
    return 1.0 - (2.0 * tprec * tsens) / (tprec + tsens + 1e-8)


def dice_loss(prob: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    inter = (prob * target).sum()
    return 1.0 - (2.0 * inter + eps) / (prob.sum() + target.sum() + eps)


# =====================================================================
# 2. Lightweight Self-Contained LoRA Injection
# =====================================================================
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scale = alpha / max(r, 1)
        self.lora_a = nn.Linear(base.in_features, r, bias=False)
        self.lora_b = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale


def inject_lora_into_attention(root: nn.Module, r: int = 8, alpha: float = 16.0) -> int:
    """Replace Linear qkv / q_proj / v_proj layers inside attention blocks with LoRALinear."""
    replaced = 0
    for full_name, module in list(root.named_modules()):
        if "attn" not in full_name.lower():
            continue
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and any(k in child_name.lower() for k in ("qkv", "q_proj", "v_proj")):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha))
                replaced += 1
    return replaced


# =====================================================================
# 3. ConnectSAM Model (Frozen SAM Encoder + LoRA + High-Res Skip Head)
# =====================================================================
BACKBONE_IDS = {
    "sam_vit_b": "facebook/sam-vit-base",
    "sam2_tiny": "facebook/sam2.1-hiera-tiny",
    "sam3": "facebook/sam3",
}


def load_sam_backbone(backbone: str, model_id: str | None = None):
    mid = model_id or BACKBONE_IDS[backbone]
    if backbone == "sam_vit_b":
        sam = SamModel.from_pretrained(mid)
        enc = sam.vision_encoder
        enc_size = int(sam.config.vision_config.image_size)  # 1024
        feat_dim = int(sam.config.vision_config.output_channels)  # 256
        return sam, enc, enc_size, feat_dim

    sam = AutoModel.from_pretrained(mid, trust_remote_code=True)
    enc = getattr(sam, "vision_encoder", getattr(sam, "image_encoder", sam))
    enc_size = int(getattr(getattr(sam.config, "vision_config", sam.config), "image_size", 1024))
    feat_dim = int(getattr(getattr(sam.config, "vision_config", sam.config), "output_channels", 256))
    return sam, enc, enc_size, feat_dim


def _normalize_for_sam(x_gray: torch.Tensor, enc_size: int) -> torch.Tensor:
    """Convert (B, 1, H, W) in [0,1] -> (B, 3, enc_size, enc_size) ImageNet-normalized."""
    x3 = x_gray.repeat(1, 3, 1, 1)
    if x3.shape[-2:] != (enc_size, enc_size):
        x3 = F.interpolate(x3, size=(enc_size, enc_size), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x3.device, dtype=x3.dtype)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=x3.device, dtype=x3.dtype)[None, :, None, None]
    return (x3 - mean) / std


def _extract_4d_features(encoder: nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
    out = encoder(pixel_values)
    feat = out.last_hidden_state if hasattr(out, "last_hidden_state") else (out[0] if isinstance(out, (tuple, list)) else out)
    if feat.ndim == 3:
        B, N, C = feat.shape
        S = int(round(math.sqrt(N)))
        feat = feat[:, : S * S, :].transpose(1, 2).reshape(B, C, S, S)
    return feat


class ConnectSAM(nn.Module):
    def __init__(self, backbone: str = "sam_vit_b", model_id: str | None = None, lora_r: int = 8, lora_alpha: float = 16.0):
        super().__init__()
        self.backbone_name = backbone
        _, self.encoder, self.enc_size, feat_dim = load_sam_backbone(backbone, model_id)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.n_lora = inject_lora_into_attention(self.encoder, r=lora_r, alpha=lora_alpha)

        # Lightweight high-resolution local skip branch to preserve 1-3px traces
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.GroupNorm(4, 24),
            nn.ReLU(True),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.GroupNorm(4, 24),
            nn.ReLU(True),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(feat_dim, 64, 1),
            nn.GroupNorm(8, 64),
            nn.ReLU(True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(32 + 24, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(True),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, x_gray: torch.Tensor) -> torch.Tensor:
        H, W = x_gray.shape[-2:]
        pv = _normalize_for_sam(x_gray, self.enc_size)
        feat = _extract_4d_features(self.encoder, pv)
        sem = F.interpolate(self.proj(feat), size=(H, W), mode="bilinear", align_corners=False)
        loc = self.stem((x_gray - 0.5) / 0.25)
        return self.head(torch.cat([sem, loc], dim=1))


# =====================================================================
# 4. Oracle-Free Exemplar Prompt-Only SAM Baseline (Zero Training)
# =====================================================================
@torch.no_grad()
def run_prompt_only_baseline(
    shots: list[dict],
    eval_items: list[dict],
    backbone: str,
    model_id: str | None,
    dev: str,
    n_pos: int = 8,
    n_neg: int = 8,
) -> list[np.ndarray]:
    sam, enc, enc_size, _ = load_sam_backbone(backbone, model_id)
    sam.to(dev).eval()

    # Build foreground / background feature prototypes from K support shots
    fg_vecs, bg_vecs = [], []
    for it in shots:
        x = torch.from_numpy(it["img"].astype(np.float32) / 255.0)[None, None].to(dev)
        gt = torch.from_numpy((it["gt"] > 0).astype(np.float32))[None, None].to(dev)
        feat = F.normalize(_extract_4d_features(enc, _normalize_for_sam(x, enc_size)), dim=1)
        Hf, Wf = feat.shape[-2:]
        m_small = F.interpolate(gt, size=(Hf, Wf), mode="area")[0, 0]
        f_flat = feat[0].permute(1, 2, 0)  # (Hf, Wf, C)
        if (m_small > 0.25).any():
            fg_vecs.append(f_flat[m_small > 0.25].mean(dim=0))
        if (m_small < 0.05).any():
            bg_vecs.append(f_flat[m_small < 0.05].mean(dim=0))

    proto_fg = F.normalize(torch.stack(fg_vecs).mean(dim=0), dim=0)
    proto_bg = F.normalize(torch.stack(bg_vecs).mean(dim=0), dim=0)

    preds = []
    use_sam_decoder = hasattr(sam, "prompt_encoder") and hasattr(sam, "mask_decoder") and backbone == "sam_vit_b"
    for it in eval_items:
        H, W = it["img"].shape
        x = torch.from_numpy(it["img"].astype(np.float32) / 255.0)[None, None].to(dev)
        feat_raw = _extract_4d_features(enc, _normalize_for_sam(x, enc_size))
        feat = F.normalize(feat_raw, dim=1)[0]  # (C, Hf, Wf)
        Hf, Wf = feat.shape[-2:]
        score = (feat * proto_fg[:, None, None]).sum(0) - (feat * proto_bg[:, None, None]).sum(0)

        if use_sam_decoder:
            flat = score.flatten()
            pos_idx = torch.topk(flat, k=min(n_pos, flat.numel())).indices
            neg_idx = torch.topk(-flat, k=min(n_neg, flat.numel())).indices
            pts, labels = [], []
            for idx in pos_idx.tolist():
                ry, rx = divmod(idx, Wf)
                pts.append([(rx + 0.5) * (enc_size / Wf), (ry + 0.5) * (enc_size / Hf)])
                labels.append(1)
            for idx in neg_idx.tolist():
                ry, rx = divmod(idx, Wf)
                pts.append([(rx + 0.5) * (enc_size / Wf), (ry + 0.5) * (enc_size / Hf)])
                labels.append(0)
            input_points = torch.tensor([[pts]], dtype=torch.float32, device=dev)
            input_labels = torch.tensor([[labels]], dtype=torch.long, device=dev)
            out = sam(
                image_embeddings=feat_raw,
                input_points=input_points,
                input_labels=input_labels,
                multimask_output=False,
            )
            low_res = out.pred_masks[:, 0]  # (1, 1, 256, 256)
            prob = torch.sigmoid(F.interpolate(low_res, size=(H, W), mode="bilinear", align_corners=False))[0, 0]
            preds.append(((prob > 0.5).cpu().numpy() * 255).astype(np.uint8))
        else:
            up = F.interpolate(score[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
            preds.append(((up > 0.0).cpu().numpy() * 255).astype(np.uint8))
    return preds


# =====================================================================
# 5. Training & Hann-Blended Tiled Inference
# =====================================================================
def sample_crops(items: list[dict], bs: int, size: int, rng: np.random.Generator, dev: str, fg_prob: float = 0.75):
    xs, ys = [], []
    for _ in range(bs):
        it = items[int(rng.integers(len(items)))]
        H, W = it["img"].shape
        sz = min(size, H, W)
        fg = it["_fg"]
        if len(fg) > 0 and rng.random() < fg_prob:
            cy, cx = fg[int(rng.integers(len(fg)))]
            y0 = int(np.clip(cy - sz // 2 + int(rng.integers(-sz // 3, sz // 3 + 1)), 0, H - sz))
            x0 = int(np.clip(cx - sz // 2 + int(rng.integers(-sz // 3, sz // 3 + 1)), 0, W - sz))
        else:
            y0 = int(rng.integers(0, H - sz + 1))
            x0 = int(rng.integers(0, W - sz + 1))
        x = it["img"][y0 : y0 + sz, x0 : x0 + sz].astype(np.float32) / 255.0
        y = (it["gt"][y0 : y0 + sz, x0 : x0 + sz] > 0).astype(np.float32)
        k = int(rng.integers(0, 4))
        if k:
            x, y = np.rot90(x, k), np.rot90(y, k)
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        xs.append(x.copy())
        ys.append(y.copy())
    to_t = lambda a: torch.from_numpy(np.stack(a))[:, None].to(dev)
    return to_t(xs), to_t(ys)


def train_connectsam(
    shots: list[dict],
    use_cldice: bool,
    seed: int,
    dev: str,
    backbone: str,
    model_id: str | None,
    steps: int,
    lora_r: int,
    alpha: float,
    skel_iters: int,
    crop_size: int,
    bs: int,
    lr: float,
) -> ConnectSAM:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    for it in shots:
        if "_fg" not in it:
            it["_fg"] = np.argwhere(it["gt"] > 0)

    model = ConnectSAM(backbone=backbone, model_id=model_id, lora_r=lora_r, lora_alpha=2.0 * lora_r).to(dev)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_tot = sum(p.numel() for p in model.parameters())
    print(f"  LoRA layers={model.n_lora} | trainable={n_train/1e6:.2f}M / {n_tot/1e6:.2f}M ({100*n_train/n_tot:.2f}%)", flush=True)

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    warm_end = steps // 4

    model.train()
    for step in range(steps):
        x, y = sample_crops(shots, bs, crop_size, rng, dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
            logit = model(x)
            prob = torch.sigmoid(logit)
            loss = F.binary_cross_entropy_with_logits(logit, y) + dice_loss(prob, y)
            if use_cldice and step >= warm_end:
                ramp = min(1.0, (step - warm_end + 1) / max(1, steps // 4))
                loss = loss + (alpha * ramp) * cl_dice_loss(prob, y, iters=skel_iters)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
    return model


def _hann2d(h: int, w: int) -> np.ndarray:
    wy = np.hanning(h) if h > 1 else np.ones(1)
    wx = np.hanning(w) if w > 1 else np.ones(1)
    return np.maximum(np.outer(wy, wx).astype(np.float32), 1e-3)


@torch.no_grad()
def predict_model(
    model: ConnectSAM,
    items: list[dict],
    dev: str,
    tile_size: int = 0,
    tile_overlap: int = 128,
) -> list[np.ndarray]:
    model.eval()
    preds = []
    for it in items:
        img = it["img"].astype(np.float32) / 255.0
        H, W = img.shape
        if tile_size <= 0 or (H <= tile_size and W <= tile_size):
            x = torch.from_numpy(img)[None, None].to(dev)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                prob = torch.sigmoid(model(x))[0, 0].float().cpu().numpy()
        else:
            stride = max(1, tile_size - tile_overlap)
            acc = np.zeros((H, W), dtype=np.float32)
            wgt = np.zeros((H, W), dtype=np.float32)
            ys = list(range(0, max(1, H - tile_size + 1), stride))
            xs = list(range(0, max(1, W - tile_size + 1), stride))
            if ys[-1] + tile_size < H:
                ys.append(max(0, H - tile_size))
            if xs[-1] + tile_size < W:
                xs.append(max(0, W - tile_size))
            for y0 in ys:
                for x0 in xs:
                    y1, x1 = min(H, y0 + tile_size), min(W, x0 + tile_size)
                    patch = img[y0:y1, x0:x1]
                    x = torch.from_numpy(patch)[None, None].to(dev)
                    with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                        p = torch.sigmoid(model(x))[0, 0].float().cpu().numpy()
                    win = _hann2d(y1 - y0, x1 - x0)
                    acc[y0:y1, x0:x1] += p * win
                    wgt[y0:y1, x0:x1] += win
            prob = acc / np.maximum(wgt, 1e-6)
        preds.append(((prob > 0.5) * 255).astype(np.uint8))
    return preds


def export_split_predictions(
    model: ConnectSAM,
    root: str,
    splits: tuple[str, ...],
    out_dir: Path,
    dev: str,
    tile_size: int,
    tile_overlap: int,
):
    """Save clean & tampered predicted masks for val/test so graph_tamper_pipeline.py can score RQ3."""
    out_dir.mkdir(parents=True, exist_ok=True)
    root_p = Path(root)
    meta = json.loads((root_p / "meta.json").read_text())
    for b in meta["boards"]:
        if b.get("split") not in splits:
            continue
        for lk, info in b["layers"].items():
            img = cv2.imread(str(root_p / info["image"]), cv2.IMREAD_GRAYSCALE)
            pred = predict_model(model, [{"img": img}], dev, tile_size=tile_size, tile_overlap=tile_overlap)[0]
            cv2.imwrite(str(out_dir / Path(info["mask"]).name), pred)


# =====================================================================
# 6. CLI
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_v2")
    ap.add_argument("--eval_split", choices=["val", "test"], default="val")
    ap.add_argument("--mode", choices=["prompt_only", "lora"], default="lora")
    ap.add_argument("--backbone", choices=list(BACKBONE_IDS), default="sam_vit_b")
    ap.add_argument("--model_id", default=None, help="Optional custom HF checkpoint ID")
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--skel_iters", type=int, default=4)
    ap.add_argument("--crop_size", type=int, default=256)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tile_size", type=int, default=0, help="0=full image, >0=overlapping uniform tiling")
    ap.add_argument("--tile_overlap", type=int, default=128)
    ap.add_argument("--export_pred_dir", default=None, help="Export val+test masks for graph_tamper_pipeline.py")
    ap.add_argument("--out", default="connectsam_results.json")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device={dev} | mode={a.mode} | backbone={a.backbone} | root={a.root} | eval_split={a.eval_split}")

    train_items = load_split(a.root, "train")
    eval_items = load_split(a.root, a.eval_split)
    results = {"config": vars(a), "runs": {}, "paired_deltas": {}}

    for K in a.shots:
        if a.mode == "prompt_only":
            per_seed = []
            for s in range(a.seeds):
                rng = np.random.default_rng(1000 + s)
                shots = [train_items[int(i)] for i in rng.choice(len(train_items), min(K, len(train_items)), replace=False)]
                preds = run_prompt_only_baseline(shots, eval_items, a.backbone, a.model_id, dev)
                res = cluster_bootstrap(per_board_table(eval_items, preds))
                per_seed.append(res)
                print(f"K={K} prompt_only seed={s}: {fmt(res)}", flush=True)
            results["runs"][f"K{K}_prompt_only"] = per_seed
            continue

        tables = {"lora_plain": [], "lora_cldice": []}
        for name, use_cl in (("lora_plain", False), ("lora_cldice", True)):
            per_seed = []
            for s in range(a.seeds):
                rng = np.random.default_rng(1000 + s)
                shots = [train_items[int(i)] for i in rng.choice(len(train_items), min(K, len(train_items)), replace=False)]
                model = train_connectsam(
                    shots, use_cl, s, dev, a.backbone, a.model_id,
                    a.steps, a.lora_r, a.alpha, a.skel_iters, a.crop_size, a.bs, a.lr,
                )
                preds = predict_model(model, eval_items, dev, tile_size=a.tile_size, tile_overlap=a.tile_overlap)
                tbl = per_board_table(eval_items, preds)
                res = cluster_bootstrap(tbl)
                tables[name].append(tbl)
                per_seed.append(res)
                print(f"K={K} {name:12s} seed={s}: {fmt(res)}", flush=True)

                if a.export_pred_dir and s == 0:
                    exp_dir = Path(a.export_pred_dir) / f"K{K}_{name}_seed{s}"
                    export_split_predictions(model, a.root, ("val", "test"), exp_dir, dev, a.tile_size, a.tile_overlap)
                    print(f"  Exported val+test masks to {exp_dir}", flush=True)
            results["runs"][f"K{K}_{name}"] = per_seed

        deltas = [paired_bootstrap(tables["lora_plain"][s], tables["lora_cldice"][s]) for s in range(a.seeds)]
        results["paired_deltas"][f"K{K}"] = deltas
        d_br = [d["delta_broken_rate"]["est"] * 100 for d in deltas]
        d_io = [d["delta_iou"]["est"] for d in deltas]
        print(
            f"*** PAIRED K={K} (clDice - plain): Δbroken {np.mean(d_br):+.1f}pp ± {np.std(d_br):.1f}pp | "
            f"ΔIoU {np.mean(d_io):+.3f} ± {np.std(d_io):.3f} ***\n"
        )

    Path(a.out).write_text(json.dumps(results, indent=2))
    print(f"Saved results to {a.out}")


if __name__ == "__main__":
    main()
