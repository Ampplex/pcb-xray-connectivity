"""
eval_protocol.py - Board-level evaluation with cluster-bootstrap 95% CIs.
Works on both synthetic boards (data_v2) and real SegPCBX boards (data_segpcbx).
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def load_gray_u8(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert im is not None, f"Failed reading {path}"
    if im.ndim == 3:
        if im.shape[2] == 4:
            im = cv2.cvtColor(im, cv2.COLOR_BGRA2GRAY)
        elif im.shape[2] == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        else:
            im = im[:, :, 0]
    if im.dtype != np.uint8:
        arr = im.astype(np.float32)
        lo, hi = np.percentile(arr, [1.0, 99.5])
        if hi <= lo:
            lo, hi = float(arr.min()), float(arr.max())
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * 255.0
        im = np.round(arr).astype(np.uint8)
    return im


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred > 0, gt > 0
    return float((p & g).sum() / max(int((p | g).sum()), 1))


def load_split(root: str, split: str, variant: str = "clean") -> list[dict]:
    root_p = Path(root)
    meta = json.loads((root_p / "meta.json").read_text())
    items = []
    for b in meta["boards"]:
        layer_keys = sorted(k for k in b["layers"] if k.endswith(f"_{variant}"))
        for lk in layer_keys:
            info = b["layers"][lk]
            layer_split = info.get("split", b.get("split"))
            if layer_split != split:
                continue
            img = load_gray_u8(root_p / info["image"])
            mask_p = root_p / info["mask"]
            gt = cv2.imread(str(mask_p), cv2.IMREAD_UNCHANGED)
            assert gt is not None, f"Missing files for {b['board_id']} {lk}"
            if gt.ndim == 3:
                gt = gt[:, :, 0]
            layer_num = int(lk.split("_")[0][1:])
            item = {
                "board": b["board_id"],
                "layer": layer_num,
                "variant": variant,
                "img": img,
                "gt": gt,
                "degradation": b.get("degradation", {}),
            }
            full6_p = mask_p.parent.parent / "masks_6class" / mask_p.name
            if full6_p.is_file():
                full6 = cv2.imread(str(full6_p), cv2.IMREAD_UNCHANGED)
                if full6 is not None:
                    if full6.ndim == 3:
                        full6 = full6[:, :, 0]
                    item["full6"] = full6
            items.append(item)
    return items


def comp_counts(pred: np.ndarray, gt: np.ndarray, min_px: int = 15) -> tuple[int, int, int]:
    """Raw counts: (broken_gt_components, merged_pred_components, total_gt_components)."""
    n_gt, gl = cv2.connectedComponents((gt > 0).astype(np.uint8), connectivity=8)
    n_pr, pl = cv2.connectedComponents((pred > 0).astype(np.uint8), connectivity=8)
    broken = merged = 0
    for g in range(1, n_gt):
        _, c = np.unique(pl[(gl == g) & (pl > 0)], return_counts=True)
        broken += int((c >= min_px).sum() >= 2)
    for p in range(1, n_pr):
        _, c = np.unique(gl[(pl == p) & (gl > 0)], return_counts=True)
        merged += int((c >= min_px).sum() >= 2)
    return broken, merged, n_gt - 1


def per_board_table(items: list[dict], preds: list[np.ndarray], min_px: int = 15) -> dict:
    """Aggregate layer metrics into one cluster entry per board_id."""
    is_multiclass = (
        bool(items)
        and any(int(it["gt"].max()) in (1, 2, 3) for it in items)
        and all(int(it["gt"].max()) <= 3 and int(p.max()) <= 3 for it, p in zip(items, preds))
    )
    rows = {}
    for it, p in zip(items, preds):
        b, m, n = comp_counts(p, it["gt"], min_px=min_px)
        r = rows.setdefault(
            it["board"],
            {
                "broken": 0,
                "merged": 0,
                "total": 0,
                "iou": [],
                "c_inter": [0, 0, 0],
                "c_union": [0, 0, 0],
                "mc": is_multiclass,
                "cp_fp": 0,
                "cp_total": 0,
            },
        )
        r["broken"] += b
        r["merged"] += m
        r["total"] += n
        r["iou"].append(iou(p, it["gt"]))
        if is_multiclass:
            gt = it["gt"]
            for idx, cid in enumerate((1, 2, 3)):
                pm, gm = (p == cid), (gt == cid)
                r["c_inter"][idx] += int((pm & gm).sum())
                r["c_union"][idx] += int((pm | gm).sum())
        full6 = it.get("full6")
        if full6 is not None:
            cp = full6 == 4
            r["cp_total"] += int(cp.sum())
            r["cp_fp"] += int(((p > 0) & cp).sum())
    return rows


def cluster_bootstrap(rows: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Resample boards with replacement for point estimates and 95% CIs."""
    rng = np.random.default_rng(seed)
    ids = sorted(rows)
    B = np.array([rows[i]["broken"] for i in ids], dtype=float)
    M = np.array([rows[i]["merged"] for i in ids], dtype=float)
    T = np.array([rows[i]["total"] for i in ids], dtype=float)
    U = np.array([np.mean(rows[i]["iou"]) for i in ids], dtype=float)

    def stats(ix):
        tot = max(T[ix].sum(), 1.0)
        return (B[ix].sum() / tot, M[ix].sum() / tot, U[ix].mean())

    point = stats(np.arange(len(ids)))
    boots = np.array([stats(rng.integers(0, len(ids), len(ids))) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    names = ["broken_rate", "merged_rate", "iou"]
    out = {n: {"est": float(point[i]), "ci95": [float(lo[i]), float(hi[i])]} for i, n in enumerate(names)}
    out["counts"] = {
        "broken": int(B.sum()),
        "merged": int(M.sum()),
        "gt_components": int(T.sum()),
        "boards": len(ids),
    }
    if ids and rows[ids[0]].get("mc"):
        c_names = ("trace", "pad", "via")
        pc = {}
        for idx, cname in enumerate(c_names):
            inter = sum(rows[i]["c_inter"][idx] for i in ids)
            union = sum(rows[i]["c_union"][idx] for i in ids)
            pc[cname] = float(inter / max(union, 1))
        pc["macro_fg"] = float(np.mean([pc[c] for c in c_names]))
        out["per_class_iou"] = pc
    cp_fp = np.array([rows[i].get("cp_fp", 0) for i in ids], dtype=float)
    cp_tot = np.array([rows[i].get("cp_total", 0) for i in ids], dtype=float)
    if cp_tot.sum() > 0:
        cp_est = float(cp_fp.sum() / cp_tot.sum())
        cp_boots = np.array([
            cp_fp[ix].sum() / max(cp_tot[ix].sum(), 1.0)
            for ix in (rng.integers(0, len(ids), len(ids)) for _ in range(n_boot))
        ])
        cp_lo, cp_hi = np.percentile(cp_boots, [2.5, 97.5])
        out["copper_plane_fp_leakage"] = {
            "est": cp_est,
            "ci95": [float(cp_lo), float(cp_hi)],
            "fp_pixels": int(cp_fp.sum()),
            "total_pixels": int(cp_tot.sum()),
        }
    return out


def paired_bootstrap(rows_base: dict, rows_cand: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired delta (cand - base) with 95% CI across identical boards."""
    rng = np.random.default_rng(seed)
    ids = sorted(rows_base)
    assert ids == sorted(rows_cand), "Cluster IDs must match for paired comparison"

    Bb = np.array([rows_base[i]["broken"] for i in ids], dtype=float)
    Bc = np.array([rows_cand[i]["broken"] for i in ids], dtype=float)
    Mb = np.array([rows_base[i]["merged"] for i in ids], dtype=float)
    Mc = np.array([rows_cand[i]["merged"] for i in ids], dtype=float)
    T = np.array([rows_base[i]["total"] for i in ids], dtype=float)
    Ub = np.array([np.mean(rows_base[i]["iou"]) for i in ids], dtype=float)
    Uc = np.array([np.mean(rows_cand[i]["iou"]) for i in ids], dtype=float)

    def delta(ix):
        tot = max(T[ix].sum(), 1.0)
        return (
            (Bc[ix].sum() - Bb[ix].sum()) / tot,
            (Mc[ix].sum() - Mb[ix].sum()) / tot,
            (Uc[ix] - Ub[ix]).mean(),
        )

    pt = delta(np.arange(len(ids)))
    boots = np.array([delta(rng.integers(0, len(ids), len(ids))) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    names = ["delta_broken_rate", "delta_merged_rate", "delta_iou"]
    return {n: {"est": float(pt[i]), "ci95": [float(lo[i]), float(hi[i])]} for i, n in enumerate(names)}


def fmt(res: dict) -> str:
    c = res["counts"]
    f = lambda k: f"{res[k]['est']*100:.1f}% [{res[k]['ci95'][0]*100:.1f}, {res[k]['ci95'][1]*100:.1f}]"
    s = (
        f"IoU {res['iou']['est']:.3f} [{res['iou']['ci95'][0]:.3f}, {res['iou']['ci95'][1]:.3f}] | "
        f"broken {c['broken']}/{c['gt_components']} = {f('broken_rate')} | "
        f"merged {c['merged']}/{c['gt_components']} = {f('merged_rate')} | boards={c['boards']}"
    )
    if "copper_plane_fp_leakage" in res:
        s += f" | cp_leak {f('copper_plane_fp_leakage')}"
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="data_v2")
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    a = ap.parse_args()
    items = load_split(a.root, a.split)
    preds = [cv2.threshold(it["img"], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1] for it in items]
    print(f"Otsu ({a.split} split, {len(items)} layers):", fmt(cluster_bootstrap(per_board_table(items, preds))))
