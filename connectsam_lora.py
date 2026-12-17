"""
connectsam_lora.py - ConnectSAM v2 using Meta's SAM 3 (facebook/sam3):
  - Prompt-only SAM 3 baseline (text prompt or K-shot exemplar prototypes)
  - Frozen SAM 3 Vision Encoder + LoRA + soft-clDice
  - Default 256x256 Hann-blended tiled inference + val threshold calibration
  - Linear LR warmup + cosine schedule (5e-4 default) for low-shot stability
  - Binary (data_v2) and multi-class (SegPCBX: bg/trace/pad/via) ready
"""
import argparse
import gc
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Sam3Model, Sam3Processor

from eval_protocol import cluster_bootstrap, fmt, load_gray_u8, load_split, paired_bootstrap, per_board_table


# =====================================================================
# 1. Losses: Dice + Differentiable soft-clDice (Binary & Multi-Class)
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


def multiclass_dice_loss(probs: torch.Tensor, target_idx: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Mean Dice loss across foreground classes 1..C-1."""
    C = probs.shape[1]
    oh = F.one_hot(target_idx.clamp(0, C - 1), num_classes=C).permute(0, 3, 1, 2).float()
    losses = []
    for c in range(1, C):
        losses.append(dice_loss(probs[:, c : c + 1], oh[:, c : c + 1], eps=eps))
    return torch.stack(losses).mean() if losses else dice_loss(probs[:, :1], oh[:, :1], eps=eps)


# =====================================================================
# 2. LoRA Injection for SAM 3 Attention Layers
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


def inject_lora_sam3(vision_encoder: nn.Module, r: int = 8, alpha: float = 16.0) -> int:
    replaced = 0
    for full_name, module in list(vision_encoder.named_modules()):
        if not any(tag in full_name.lower() for tag in ("attn", "attention")):
            continue
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and any(
                k in child_name.lower() for k in ("qkv", "q_proj", "v_proj", "query", "value")
            ):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha))
                replaced += 1
    return replaced


# =====================================================================
# 3. SAM 3 Feature Helpers & ConnectSAM Model
# =====================================================================
def get_sam3_preprocess_params(model_id: str) -> tuple[int, list[float], list[float]]:
    proc = Sam3Processor.from_pretrained(model_id)
    ip = proc.image_processor
    size_cfg = getattr(ip, "size", 1008)
    if isinstance(size_cfg, (int, float)):
        img_size = int(size_cfg)
    elif getattr(size_cfg, "height", None) is not None:
        img_size = int(size_cfg.height)
    elif getattr(size_cfg, "longest_edge", None) is not None:
        img_size = int(size_cfg.longest_edge)
    elif hasattr(size_cfg, "get"):
        img_size = int(size_cfg.get("height") or size_cfg.get("longest_edge") or 1008)
    else:
        img_size = 1008
    mean = list(getattr(ip, "image_mean", None) or [0.5, 0.5, 0.5])
    std = list(getattr(ip, "image_std", None) or [0.5, 0.5, 0.5])
    return img_size, mean, std


def preprocess_gray_for_sam3(x_gray: torch.Tensor, img_size: int, mean: list[float], std: list[float]) -> torch.Tensor:
    x3 = x_gray.repeat(1, 3, 1, 1)
    if x3.shape[-2:] != (img_size, img_size):
        x3 = F.interpolate(x3, size=(img_size, img_size), mode="bilinear", align_corners=False)
    m = torch.tensor(mean, device=x3.device, dtype=x3.dtype)[None, :, None, None]
    s = torch.tensor(std, device=x3.device, dtype=x3.dtype)[None, :, None, None]
    return (x3 - m) / s


def extract_sam3_fpn(vision_encoder: nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
    out = vision_encoder(pixel_values)
    fpn = getattr(out, "fpn_hidden_states", None)
    if fpn:
        return max(fpn, key=lambda t: t.shape[-1] * t.shape[-2])
    feat = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    if feat.ndim == 3:
        B, N, C = feat.shape
        S = int(round(math.sqrt(N)))
        feat = feat[:, : S * S, :].transpose(1, 2).reshape(B, C, S, S)
    return feat


class ConnectSAM3(nn.Module):
    def __init__(
        self,
        model_id: str = "facebook/sam3",
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        num_classes: int = 1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.img_size, self.mean, self.std = get_sam3_preprocess_params(model_id)

        full_sam3 = Sam3Model.from_pretrained(model_id)
        self.vision_encoder = full_sam3.vision_encoder
        vcfg = full_sam3.config.vision_config
        feat_dim = int(getattr(vcfg, "fpn_hidden_size", 256))
        del full_sam3
        gc.collect()

        for p in self.vision_encoder.parameters():
            p.requires_grad_(False)
        self.n_lora = inject_lora_sam3(self.vision_encoder, r=lora_r, alpha=lora_alpha)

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
            nn.Conv2d(32, num_classes, 1),
        )

    def forward(self, x_gray: torch.Tensor) -> torch.Tensor:
        H, W = x_gray.shape[-2:]
        pv = preprocess_gray_for_sam3(x_gray, self.img_size, self.mean, self.std)
        feat = extract_sam3_fpn(self.vision_encoder, pv)
        sem = F.interpolate(self.proj(feat), size=(H, W), mode="bilinear", align_corners=False)
        loc = self.stem((x_gray - 0.5) / 0.25)
        return self.head(torch.cat([sem, loc], dim=1))


# =====================================================================
# 4. Prompt-Only SAM 3 Baseline
# =====================================================================
@torch.no_grad()
def run_sam3_prompt_only(
    shots: list[dict],
    eval_items: list[dict],
    model_id: str,
    dev: str,
    text_prompt: str | None = None,
) -> list[np.ndarray]:
    if text_prompt:
        proc = Sam3Processor.from_pretrained(model_id)
        sam3 = Sam3Model.from_pretrained(model_id).to(dev).eval()
        preds = []
        for it in eval_items:
            H, W = it["img"].shape
            pil = Image.fromarray(cv2.cvtColor(it["img"], cv2.COLOR_GRAY2RGB))
            inputs = proc(images=pil, text=text_prompt, return_tensors="pt").to(dev)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                outputs = sam3(**inputs)
            res = proc.post_process_instance_segmentation(
                outputs, threshold=0.35, mask_threshold=0.5, target_sizes=[(H, W)]
            )[0]
            masks = res.get("masks")
            union = (
                (masks.any(dim=0).cpu().numpy().astype(np.uint8)) * 255
                if (masks is not None and len(masks) > 0)
                else np.zeros((H, W), dtype=np.uint8)
            )
            preds.append(union)
        del sam3
        torch.cuda.empty_cache()
        return preds

    img_size, mean, std = get_sam3_preprocess_params(model_id)
    full_sam3 = Sam3Model.from_pretrained(model_id)
    enc = full_sam3.vision_encoder.to(dev).eval()
    del full_sam3
    gc.collect()

    fg_vecs, bg_vecs = [], []
    for it in shots:
        x = torch.from_numpy(it["img"].astype(np.float32) / 255.0)[None, None].to(dev)
        gt = torch.from_numpy((it["gt"] > 0).astype(np.float32))[None, None].to(dev)
        with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
            feat = F.normalize(extract_sam3_fpn(enc, preprocess_gray_for_sam3(x, img_size, mean, std)).float(), dim=1)
        Hf, Wf = feat.shape[-2:]
        m_small = F.interpolate(gt, size=(Hf, Wf), mode="area")[0, 0]
        f_hwc = feat[0].permute(1, 2, 0)
        if (m_small > 0.25).any():
            fg_vecs.append(f_hwc[m_small > 0.25].mean(dim=0))
        if (m_small < 0.05).any():
            bg_vecs.append(f_hwc[m_small < 0.05].mean(dim=0))

    proto_fg = F.normalize(torch.stack(fg_vecs).mean(dim=0), dim=0)
    proto_bg = F.normalize(torch.stack(bg_vecs).mean(dim=0), dim=0)

    preds = []
    for it in eval_items:
        H, W = it["img"].shape
        x = torch.from_numpy(it["img"].astype(np.float32) / 255.0)[None, None].to(dev)
        with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
            feat = F.normalize(extract_sam3_fpn(enc, preprocess_gray_for_sam3(x, img_size, mean, std)).float(), dim=1)[0]
        score = (feat * proto_fg[:, None, None]).sum(0) - (feat * proto_bg[:, None, None]).sum(0)
        up = F.interpolate(score[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        preds.append(((up > 0.0).cpu().numpy() * 255).astype(np.uint8))

    del enc
    torch.cuda.empty_cache()
    return preds


# =====================================================================
# 5. Training (Warmup + Cosine), Hann Tiling & Val Threshold Calibration
# =====================================================================
def sample_crops(
    items: list[dict],
    bs: int,
    size: int,
    rng: np.random.Generator,
    dev: str,
    num_classes: int = 1,
    fg_prob: float = 0.75,
):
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
        raw_y = it["gt"][y0 : y0 + sz, x0 : x0 + sz]
        y = (raw_y > 0).astype(np.float32) if num_classes == 1 else raw_y.astype(np.int64)

        k = int(rng.integers(0, 4))
        if k:
            x, y = np.rot90(x, k), np.rot90(y, k)
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        xs.append(x.copy())
        ys.append(y.copy())

    x_t = torch.from_numpy(np.stack(xs))[:, None].to(dev)
    if num_classes == 1:
        y_t = torch.from_numpy(np.stack(ys))[:, None].to(dev)
    else:
        y_t = torch.from_numpy(np.stack(ys)).long().to(dev)
    return x_t, y_t


def train_connectsam3(
    shots: list[dict],
    use_cldice: bool,
    seed: int,
    dev: str,
    model_id: str,
    steps: int,
    lora_r: int,
    alpha: float,
    skel_iters: int,
    crop_size: int,
    bs: int,
    lr: float,
    warmup_steps: int = 15,
    num_classes: int = 1,
    cldice_target: str = "trace",
) -> ConnectSAM3:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    for it in shots:
        if "_fg" not in it:
            it["_fg"] = np.argwhere(it["gt"] > 0)

    model = ConnectSAM3(
        model_id=model_id, lora_r=lora_r, lora_alpha=2.0 * lora_r, num_classes=num_classes
    ).to(dev)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_tot = sum(p.numel() for p in model.parameters())
    print(
        f"  SAM 3 LoRA layers={model.n_lora} | classes={num_classes} | "
        f"trainable={n_train/1e6:.2f}M / {n_tot/1e6:.2f}M ({100*n_train/n_tot:.2f}%)",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)

    def lr_lambda(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = (step_idx - warmup_steps) / max(1, steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return 0.05 + 0.95 * cosine

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    warm_end = steps // 4

    model.train()
    for step in range(steps):
        x, y = sample_crops(shots, bs, crop_size, rng, dev, num_classes=num_classes)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
            logit = model(x)
            if num_classes == 1:
                prob = torch.sigmoid(logit)
                loss = F.binary_cross_entropy_with_logits(logit, y) + dice_loss(prob, y)
                if use_cldice and step >= warm_end:
                    ramp = min(1.0, (step - warm_end + 1) / max(1, steps // 4))
                    loss = loss + (alpha * ramp) * cl_dice_loss(prob, y, iters=skel_iters)
            else:
                probs = torch.softmax(logit, dim=1)
                ce_w = torch.tensor([0.5, 2.0, 3.0, 1.5], device=logit.device, dtype=logit.dtype) if num_classes == 4 else None
                loss = F.cross_entropy(logit, y, weight=ce_w) + multiclass_dice_loss(probs, y)
                if use_cldice and step >= warm_end:
                    ramp = min(1.0, (step - warm_end + 1) / max(1, steps // 4))
                    if cldice_target == "trace":
                        cl_prob = probs[:, 1:2].clamp(0.0, 1.0)
                        cl_gt = (y == 1).float().unsqueeze(1)
                    else:
                        cl_prob = (1.0 - probs[:, 0:1]).clamp(0.0, 1.0)
                        cl_gt = (y > 0).float().unsqueeze(1)
                    if cl_gt.sum() > 0:
                        loss = loss + (alpha * ramp) * cl_dice_loss(cl_prob, cl_gt, iters=skel_iters)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        prev_scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= prev_scale:
            sched.step()
    return model


def _hann2d(h: int, w: int) -> np.ndarray:
    wy = np.hanning(h) if h > 1 else np.ones(1)
    wx = np.hanning(w) if w > 1 else np.ones(1)
    return np.maximum(np.outer(wy, wx).astype(np.float32), 1e-3)


@torch.no_grad()
def predict_probs(
    model: ConnectSAM3,
    items: list[dict],
    dev: str,
    tile_size: int = 256,
    tile_overlap: int = 64,
) -> list[np.ndarray]:
    """Return list of probability maps: (H, W) for binary or (C, H, W) for multi-class."""
    model.eval()
    C = model.num_classes
    outputs = []
    for it in items:
        img = it["img"].astype(np.float32) / 255.0
        H, W = img.shape
        if tile_size <= 0 or (H <= tile_size and W <= tile_size):
            x = torch.from_numpy(img)[None, None].to(dev)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                logits = model(x)
                p = torch.sigmoid(logits)[0, 0] if C == 1 else torch.softmax(logits, dim=1)[0]
            prob = p.float().cpu().numpy()
        else:
            stride = max(1, tile_size - tile_overlap)
            acc = np.zeros((H, W), dtype=np.float32) if C == 1 else np.zeros((C, H, W), dtype=np.float32)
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
                        logits = model(x)
                        p = torch.sigmoid(logits)[0, 0] if C == 1 else torch.softmax(logits, dim=1)[0]
                    p_np = p.float().cpu().numpy()
                    win = _hann2d(y1 - y0, x1 - x0)
                    if C == 1:
                        acc[y0:y1, x0:x1] += p_np * win
                    else:
                        acc[:, y0:y1, x0:x1] += p_np * win[None, :, :]
                    wgt[y0:y1, x0:x1] += win
            prob = acc / np.maximum(wgt if C == 1 else wgt[None, :, :], 1e-6)
        outputs.append(prob)
    return outputs


def probs_to_masks(probs: list[np.ndarray], tau: float, binary_output: bool = True) -> list[np.ndarray]:
    masks = []
    for p in probs:
        if p.ndim == 2:
            masks.append(((p > tau).astype(np.uint8) * 255))
        else:
            fg_prob = 1.0 - p[0]
            fg_cls = np.argmax(p[1:], axis=0) + 1
            cls_map = np.where(fg_prob > tau, fg_cls, 0).astype(np.uint8)
            masks.append(((cls_map > 0).astype(np.uint8) * 255) if binary_output else cls_map)
    return masks


def calibrate_threshold(
    val_items: list[dict],
    val_probs: list[np.ndarray],
    candidates: tuple[float, ...] = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65),
) -> tuple[float, dict]:
    """Select tau minimizing (broken_rate + merged_rate) first, then maximizing mean IoU."""
    best_tau = 0.50
    best_key = (float("inf"), -float("inf"), float("inf"))
    best_stats = {}
    for tau in candidates:
        masks = probs_to_masks(val_probs, tau, binary_output=True)
        res = cluster_bootstrap(per_board_table(val_items, masks))
        topo_err = float(res["broken_rate"]["est"] + res["merged_rate"]["est"])
        iou_est = float(res["iou"]["est"])
        key = (round(topo_err, 6), -round(iou_est, 4), abs(tau - 0.50))
        if key < best_key:
            best_key = key
            best_tau = float(tau)
            best_stats = {
                "tau": float(tau),
                "iou": iou_est,
                "broken_rate": float(res["broken_rate"]["est"]),
                "merged_rate": float(res["merged_rate"]["est"]),
            }
    return best_tau, best_stats


def export_split_predictions(
    model: ConnectSAM3,
    root: str,
    splits: tuple[str, ...],
    out_dir: Path,
    dev: str,
    tile_size: int,
    tile_overlap: int,
    tau: float = 0.50,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    root_p = Path(root)
    meta = json.loads((root_p / "meta.json").read_text())
    binary_out = model.num_classes == 1
    for b in meta["boards"]:
        if b.get("split") not in splits:
            continue
        for _, info in b["layers"].items():
            img = load_gray_u8(root_p / info["image"])
            prob = predict_probs(model, [{"img": img}], dev, tile_size=tile_size, tile_overlap=tile_overlap)[0]
            pred = probs_to_masks([prob], tau, binary_output=binary_out)[0]
            cv2.imwrite(str(out_dir / Path(info["mask"]).name), pred)


# =====================================================================
# 6. CLI
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_v2")
    ap.add_argument("--eval_split", choices=["val", "test"], default="test")
    ap.add_argument("--mode", choices=["prompt_only", "lora"], default="lora")
    ap.add_argument("--model_id", default="facebook/sam3")
    ap.add_argument("--text_prompt", default=None)
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--warmup_steps", type=int, default=15)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--skel_iters", type=int, default=4)
    ap.add_argument("--crop_size", type=int, default=256)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--num_classes", type=int, default=1, help="1=binary (data_v2), 4=SegPCBX (bg/trace/pad/via)")
    ap.add_argument("--cldice_target", choices=["trace", "fg"], default="trace", help="Channel for 4-class soft-clDice")
    ap.add_argument("--tile_size", type=int, default=256, help="0=full image, >0=Hann-blended tiling (default 256)")
    ap.add_argument("--tile_overlap", type=int, default=64)
    ap.add_argument("--no_calib", action="store_true", help="Disable val threshold sweep and lock tau=0.50")
    ap.add_argument("--export_pred_dir", default=None)
    ap.add_argument("--out", default="connectsam3_results.json")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(
        f"Device={dev} | mode={a.mode} | model={a.model_id} | root={a.root} | "
        f"eval={a.eval_split} | tile={a.tile_size} | lr={a.lr} | warmup={a.warmup_steps} | classes={a.num_classes}"
    )

    train_items = load_split(a.root, "train")
    val_items = load_split(a.root, "val")
    eval_items = val_items if a.eval_split == "val" else load_split(a.root, "test")

    results = {"config": vars(a), "runs": {}, "paired_deltas": {}, "thresholds": {}}

    for K in a.shots:
        if a.mode == "prompt_only":
            per_seed = []
            for s in range(a.seeds):
                rng = np.random.default_rng(1000 + s)
                shots = [train_items[int(i)] for i in rng.choice(len(train_items), min(K, len(train_items)), replace=False)]
                preds = run_sam3_prompt_only(shots, eval_items, a.model_id, dev, text_prompt=a.text_prompt)
                res = cluster_bootstrap(per_board_table(eval_items, preds))
                per_seed.append(res)
                print(f"K={K} sam3_prompt_only seed={s}: {fmt(res)}", flush=True)
            results["runs"][f"K{K}_prompt_only"] = per_seed
            continue

        tables = {"lora_plain": [], "lora_cldice": []}
        for name, use_cl in (("lora_plain", False), ("lora_cldice", True)):
            per_seed = []
            seed_taus = []
            for s in range(a.seeds):
                rng = np.random.default_rng(1000 + s)
                shots = [train_items[int(i)] for i in rng.choice(len(train_items), min(K, len(train_items)), replace=False)]
                model = train_connectsam3(
                    shots, use_cl, s, dev, a.model_id,
                    a.steps, a.lora_r, a.alpha, a.skel_iters, a.crop_size, a.bs, a.lr,
                    warmup_steps=a.warmup_steps, num_classes=a.num_classes, cldice_target=a.cldice_target,
                )

                if a.no_calib:
                    tau = 0.50
                    v_probs = None
                else:
                    v_probs = predict_probs(model, val_items, dev, tile_size=a.tile_size, tile_overlap=a.tile_overlap)
                    tau, _ = calibrate_threshold(val_items, v_probs)
                seed_taus.append(tau)

                eval_probs = (
                    v_probs
                    if (a.eval_split == "val" and v_probs is not None)
                    else predict_probs(model, eval_items, dev, tile_size=a.tile_size, tile_overlap=a.tile_overlap)
                )
                preds = probs_to_masks(eval_probs, tau, binary_output=(a.num_classes == 1))
                tbl = per_board_table(eval_items, preds)
                res = cluster_bootstrap(tbl)
                tables[name].append(tbl)
                per_seed.append(res)
                print(f"K={K} {name:12s} seed={s} (tau={tau:.2f}): {fmt(res)}", flush=True)
                if "per_class_iou" in res:
                    pc = res["per_class_iou"]
                    print(
                        f"    per-class IoU: trace={pc['trace']:.3f} | pad={pc['pad']:.3f} | "
                        f"via={pc['via']:.3f} | macro={pc['macro_fg']:.3f}",
                        flush=True,
                    )

                if a.export_pred_dir and s == 0:
                    exp_dir = Path(a.export_pred_dir) / f"K{K}_{name}_seed{s}"
                    export_split_predictions(
                        model, a.root, ("val", "test"), exp_dir, dev, a.tile_size, a.tile_overlap, tau=tau
                    )
                    print(f"  Exported val+test masks to {exp_dir} (tau={tau:.2f})", flush=True)

                del model
                torch.cuda.empty_cache()
            results["runs"][f"K{K}_{name}"] = per_seed
            results["thresholds"][f"K{K}_{name}"] = seed_taus

        deltas = [paired_bootstrap(tables["lora_plain"][s], tables["lora_cldice"][s]) for s in range(a.seeds)]
        results["paired_deltas"][f"K{K}"] = deltas
        d_br = [d["delta_broken_rate"]["est"] * 100 for d in deltas]
        d_io = [d["delta_iou"]["est"] for d in deltas]
        print(
            f"*** PAIRED K={K} (SAM3+LoRA+clDice - plain): Δbroken {np.mean(d_br):+.1f}pp ± {np.std(d_br):.1f}pp | "
            f"ΔIoU {np.mean(d_io):+.3f} ± {np.std(d_io):.3f} ***\n"
        )

    Path(a.out).write_text(json.dumps(results, indent=2))
    print(f"Saved results to {a.out}")


if __name__ == "__main__":
    main()
