"""
cldice_experiment.py - BCE+Dice vs. BCE+Dice+clDice at K=1,3,5 shots over multiple seeds.
Uses eval_protocol.py board-level splits and paired cluster-bootstrap CIs.

Usage:
  python3 cldice_experiment.py --root data_v2 --eval_split val --quick
  python3 cldice_experiment.py --root data_v2 --eval_split val --seeds 5 --steps 400 --shots 1 3 5 --out results_val_unet.json
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_protocol import cluster_bootstrap, fmt, load_split, paired_bootstrap, per_board_table


# ----------------------------------------------------------- clDice (soft)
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


# ------------------------------------------------------------------- model
def block(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1),
        nn.GroupNorm(4, o),
        nn.ReLU(True),
        nn.Conv2d(o, o, 3, padding=1),
        nn.GroupNorm(4, o),
        nn.ReLU(True),
    )


class UNetSmall(nn.Module):
    def __init__(self, c: int = 16):
        super().__init__()
        self.e1, self.e2, self.e3 = block(1, c), block(c, 2 * c), block(2 * c, 4 * c)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), block(4 * c, 2 * c)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * c, c, 2, 2), block(2 * c, c)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        d = self.d2(torch.cat([self.u2(c), b], 1))
        d = self.d1(torch.cat([self.u1(d), a], 1))
        return self.out(d)


# ---------------------------------------------------------------- training
def crops(items: list[dict], n: int, size: int, rng: np.random.Generator, dev: str, fg_prob: float = 0.7):
    xs, ys = [], []
    for _ in range(n):
        it = items[int(rng.integers(len(items)))]
        H, W = it["img"].shape
        fg_pts = it["_fg"]
        if len(fg_pts) > 0 and rng.random() < fg_prob:
            cy, cx = fg_pts[int(rng.integers(len(fg_pts)))]
            jy = int(rng.integers(-size // 3, size // 3 + 1))
            jx = int(rng.integers(-size // 3, size // 3 + 1))
            y0 = int(np.clip(cy - size // 2 + jy, 0, H - size))
            x0 = int(np.clip(cx - size // 2 + jx, 0, W - size))
        else:
            y0 = int(rng.integers(0, H - size + 1))
            x0 = int(rng.integers(0, W - size + 1))

        x = it["img"][y0 : y0 + size, x0 : x0 + size].astype(np.float32) / 255.0
        y = (it["gt"][y0 : y0 + size, x0 : x0 + size] > 0).astype(np.float32)

        # D4 topology-preserving augmentations (flips + 90-deg rotations)
        k = int(rng.integers(0, 4))
        if k:
            x, y = np.rot90(x, k), np.rot90(y, k)
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        xs.append(x.copy())
        ys.append(y.copy())

    to_t = lambda a: torch.from_numpy(np.stack(a))[:, None].to(dev)
    return to_t(xs), to_t(ys)


def train(
    shots: list[dict],
    use_cldice: bool,
    seed: int,
    dev: str,
    steps: int,
    alpha: float = 0.5,
    skel_iters: int = 4,
    size: int = 192,
    bs: int = 4,
) -> UNetSmall:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    for it in shots:
        if "_fg" not in it:
            it["_fg"] = np.argwhere(it["gt"] > 0)

    net = UNetSmall().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    warm_end = steps // 4

    net.train()
    for step in range(steps):
        x, y = crops(shots, bs, size, rng, dev)
        logit = net((x - 0.5) / 0.25)
        p = torch.sigmoid(logit)
        loss = F.binary_cross_entropy_with_logits(logit, y) + dice_loss(p, y)
        if use_cldice and step >= warm_end:
            ramp = min(1.0, (step - warm_end + 1) / max(1, steps // 4))
            loss = loss + (alpha * ramp) * cl_dice_loss(p, y, iters=skel_iters)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    return net


@torch.no_grad()
def predict(net: UNetSmall, items: list[dict], dev: str) -> list[np.ndarray]:
    net.eval()
    out = []
    for it in items:
        img = it["img"].astype(np.float32) / 255.0
        H, W = img.shape
        ph, pw = (4 - H % 4) % 4, (4 - W % 4) % 4
        x = torch.from_numpy(img)[None, None].to(dev)
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        prob = torch.sigmoid(net((x - 0.5) / 0.25))[0, 0, :H, :W]
        out.append(((prob > 0.5).cpu().numpy() * 255).astype(np.uint8))
    return out


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_v2")
    ap.add_argument("--eval_split", choices=["val", "test"], default="val")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--skel_iters", type=int, default=4)
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--quick", action="store_true", help="1 seed, 30 steps: fast local sanity check")
    ap.add_argument("--out", default="cldice_results.json")
    a = ap.parse_args()

    if a.quick:
        a.seeds, a.steps, a.shots = 1, 30, [1]

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {dev} | root={a.root} | eval_split={a.eval_split} | steps={a.steps} | alpha={a.alpha}")

    train_items = load_split(a.root, "train")
    eval_items = load_split(a.root, a.eval_split)
    results = {"config": vars(a), "runs": {}, "paired_deltas": {}}

    for K in a.shots:
        tables = {"bce_dice": [], "bce_dice_cldice": []}
        for name, use in (("bce_dice", False), ("bce_dice_cldice", True)):
            per_seed = []
            for s in range(a.seeds):
                rng = np.random.default_rng(1000 + s)
                shots = [train_items[int(i)] for i in rng.choice(len(train_items), K, replace=False)]
                net = train(shots, use, s, dev, a.steps, alpha=a.alpha, skel_iters=a.skel_iters)
                tbl = per_board_table(eval_items, predict(net, eval_items, dev))
                res = cluster_bootstrap(tbl)
                tables[name].append(tbl)
                per_seed.append(res)
                print(f"K={K} {name:15s} seed={s}: {fmt(res)}", flush=True)

            br = [r["broken_rate"]["est"] for r in per_seed]
            mr = [r["merged_rate"]["est"] for r in per_seed]
            io = [r["iou"]["est"] for r in per_seed]
            print(
                f"==> K={K} {name:15s}: IoU {np.mean(io):.3f}±{np.std(io):.3f} | "
                f"broken {np.mean(br)*100:.1f}%±{np.std(br)*100:.1f}% | "
                f"merged {np.mean(mr)*100:.1f}%±{np.std(mr)*100:.1f}% ({a.seeds} seeds)\n"
            )
            results["runs"][f"K{K}_{name}"] = per_seed

        deltas = [paired_bootstrap(tables["bce_dice"][s], tables["bce_dice_cldice"][s]) for s in range(a.seeds)]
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
