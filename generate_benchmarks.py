import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ---------------- CLI & Paths ----------------
import argparse

_ap = argparse.ArgumentParser(description="Generate SegPCBX benchmark tables, plots, and failure overlays.")
_ap.add_argument("--data_root", default="data_segpcbx")
_ap.add_argument("--results_dir", default="results/segpcbx_v2_1")
_ap.add_argument("--tamper_dir", default="results/segpcbx_v2_1/tamper")
_ap.add_argument("--pred_dir", default="/content/drive/MyDrive/SegPCBX/final_v2_1/preds_segpcbx_final/K10_lora_plain_seed0")
_ap.add_argument("--out_dir", default="figures_segpcbx")
_args = _ap.parse_args()

REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(_args.data_root)
FINAL_DIR = Path(_args.results_dir)
TAMPER_DIR = Path(_args.tamper_dir)
OUT_DIR = Path(_args.out_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- Clean Light-Mode Styling ----------------
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.8,
    "axes.labelcolor": "#111111",
    "text.color": "#111111",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.7,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#D1D5DB",
    "legend.fontsize": 8.5,
})

COLORS = {
    "otsu": "#6B7280",
    "unet_plain": "#9CA3AF",
    "unet_cldice": "#4B5563",
    "prompt": "#D97706",
    "lora_plain": "#1D4ED8",
    "lora_cldice": "#0F766E",
    "notile": "#7C3AED",
    "danger": "#DC2626",
    "ok": "#15803D",
}


# ---------------- Robust JSON Metric Extractor ----------------
_BOUND_KEYS = {
    "lo", "hi", "low", "high", "lower", "upper",
    "ci_lo", "ci_hi", "ci_low", "ci_high", "min", "max",
    "std", "sd", "se", "sem", "n", "count", "total", "boards",
    "k", "num", "den", "numerator", "denominator", "n_boards",
}

def _to_seed_list(obj):
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for k in ("seeds", "per_seed", "runs", "results"):
            if k in obj and isinstance(obj[k], list):
                return obj[k]
        return [obj]
    return []


def _num(x):
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    if isinstance(x, (list, tuple)) and x:
        return _num(x[0])
    if isinstance(x, dict):
        for k in ("mean", "point", "est", "estimate", "val", "value", "rate", "pct", "score", "p", "iou", "center", "median"):
            if k in x and isinstance(x[k], (int, float, np.integer, np.floating)) and not isinstance(x[k], bool):
                return float(x[k])
        for k, v in x.items():
            if k.lower() not in _BOUND_KEYS and isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                return float(v)
    return None


def _pick(d, keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _extract_per_class(d):
    pc = _pick(d, ("per_class_iou", "class_iou", "per_class"))
    out = {}
    if isinstance(pc, dict):
        mapping = {
            "trace": ("trace", "Trace", "1", 1),
            "pad": ("pad", "Pad", "2", 2),
            "via": ("via", "Via", "3", 3),
            "macro": ("macro", "macro_iou", "mean"),
        }
        for cname, ckeys in mapping.items():
            v = _num(_pick(pc, ckeys))
            if v is not None:
                out[cname] = v
    else:
        for cname in ("trace", "pad", "via", "macro"):
            v = _num(_pick(d, (f"{cname}_iou", f"iou_{cname}")))
            if v is not None:
                out[cname] = v
    if "macro" not in out and all(k in out for k in ("trace", "pad", "via")):
        out["macro"] = float(np.mean([out["trace"], out["pad"], out["via"]]))
    return out


def parse_experiment_json(path):
    data = json.loads(Path(path).read_text())
    parsed = {}
    for run_name, raw_val in data.get("runs", {}).items():
        seeds = _to_seed_list(raw_val)
        rows = []
        for s in seeds:
            if not isinstance(s, dict):
                continue
            iou = _num(_pick(s, ("iou", "fg_iou", "mean_iou", "overall_iou")))
            brk = _num(_pick(s, ("broken_rate", "broken_pct", "broken_net_rate", "broken")))
            mrg = _num(_pick(s, ("merged_rate", "merged_pct", "merged_net_rate", "merged")))
            cpl = _num(_pick(s, ("copper_plane_fp_leakage", "cp_leak_rate", "cp_leak_pct", "cp_leak", "copper_plane_leak")))

            # Fallback from counts dict if rate keys were absent
            cnts = s.get("counts")
            if isinstance(cnts, dict):
                tot = _num(_pick(cnts, ("total_nets", "n_nets", "nets", "total", "gt_nets")))
                if brk is None and tot and tot > 0:
                    nb = _num(_pick(cnts, ("broken", "broken_nets")))
                    if nb is not None:
                        brk = nb / tot
                if mrg is None and tot and tot > 0:
                    nm = _num(_pick(cnts, ("merged", "merged_nets")))
                    if nm is not None:
                        mrg = nm / tot

            pc = _extract_per_class(s)
            rows.append({
                "iou": iou,
                "broken": brk,
                "merged": mrg,
                "cp_leak": cpl,
                "trace": pc.get("trace"),
                "pad": pc.get("pad"),
                "via": pc.get("via"),
                "macro": pc.get("macro"),
            })
        parsed[run_name] = rows
    return parsed


def normalize_scales_and_summarize(all_raw_runs):
    for field in ("broken", "merged", "cp_leak"):
        vals = [r[field] for rows in all_raw_runs.values() for r in rows if r[field] is not None]
        if vals and max(vals) <= 1.05:
            for rows in all_raw_runs.values():
                for r in rows:
                    if r[field] is not None:
                        r[field] = r[field] * 100.0

    summary = {}
    for key, rows in all_raw_runs.items():
        s = {"n_seeds": len(rows)}
        for field in ("iou", "broken", "merged", "cp_leak", "trace", "pad", "via", "macro"):
            vals = [r[field] for r in rows if r[field] is not None]
            if vals:
                s[f"{field}_mean"] = float(np.mean(vals))
                s[f"{field}_std"] = float(np.std(vals, ddof=0))
            else:
                s[f"{field}_mean"] = None
                s[f"{field}_std"] = None
        summary[key] = s
    return summary


# ---------------- Live Otsu Evaluation on SegPCBX Test ----------------
def find_cp_mask_path(layer_mask_rel):
    fname = Path(layer_mask_rel).name
    for sub in ("cp_masks", "copper_masks", "copper_plane_masks", "copper_planes", "cp", "ignore_masks", "planes", "plane_masks", "copper_plane", "ignore"):
        cand = DATA_ROOT / sub / fname
        if cand.exists():
            return cand
    return None


def eval_otsu_test(meta):
    ious, broken_cnt, merged_cnt, total_nets, cp_leaks = [], 0, 0, 0, []
    per_layer_records = []

    for b in meta["boards"]:
        if b["split"] != "test":
            continue
        for lname, info in b["layers"].items():
            if not lname.endswith("_clean"):
                continue
            img = cv2.imread(str(DATA_ROOT / info["image"]), cv2.IMREAD_GRAYSCALE)
            gt_raw = cv2.imread(str(DATA_ROOT / info["mask"]), cv2.IMREAD_UNCHANGED)
            if gt_raw.ndim == 3:
                gt_raw = gt_raw[:, :, 0]
            gt = gt_raw > 0
            _, otsu_u8 = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            pr = otsu_u8 > 0

            inter = float((gt & pr).sum())
            union = float((gt | pr).sum())
            iou = inter / (union + 1e-8)
            ious.append(iou)

            n_gt, lbl_gt = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
            n_pr, lbl_pr = cv2.connectedComponents(pr.astype(np.uint8), connectivity=8)
            gt_ids = [i for i in range(1, n_gt) if (lbl_gt == i).sum() >= 10]
            total_nets += len(gt_ids)

            pr_to_gts = {}
            for gid in gt_ids:
                gmask = (lbl_gt == gid)
                ov_prs = np.unique(lbl_pr[gmask])
                ov_prs = [int(p) for p in ov_prs if p > 0 and ((lbl_pr == p) & gmask).sum() >= 5]
                if len(ov_prs) > 1:
                    broken_cnt += 1
                for p in ov_prs:
                    pr_to_gts.setdefault(p, set()).add(gid)

            merged_gts = set()
            for p, gset in pr_to_gts.items():
                if len(gset) > 1:
                    merged_gts.update(gset)
            merged_cnt += len(merged_gts)

            m6_file = DATA_ROOT / "masks_6class" / Path(info["mask"]).name
            cp_leak = None
            cp_area = 0
            if m6_file.exists():
                m6 = cv2.imread(str(m6_file), cv2.IMREAD_UNCHANGED)
                if m6.ndim == 3:
                    m6 = m6[:, :, 0]
                cp_b = (m6 == 4)
                cp_area = int(cp_b.sum())
                if cp_area > 0:
                    cp_leak = float((pr & cp_b).sum()) / float(cp_area) * 100.0
                    cp_leaks.append(cp_leak)

            per_layer_records.append({
                "board_id": b["board_id"],
                "lname": lname,
                "info": info,
                "otsu_iou": iou,
                "otsu_fp": int((pr & (~gt)).sum()),
                "cp_area": cp_area,
                "otsu_cp_leak": cp_leak,
            })

    otsu_summary = {
        "n_seeds": 1,
        "iou_mean": float(np.mean(ious)),
        "iou_std": 0.0,
        "broken_mean": 100.0 * broken_cnt / max(total_nets, 1),
        "broken_std": 0.0,
        "merged_mean": 100.0 * merged_cnt / max(total_nets, 1),
        "merged_std": 0.0,
        "cp_leak_mean": float(np.mean(cp_leaks)) if cp_leaks else None,
        "cp_leak_std": 0.0 if cp_leaks else None,
        "trace_mean": None, "trace_std": None,
        "pad_mean": None, "pad_std": None,
        "via_mean": None, "via_std": None,
        "macro_mean": None, "macro_std": None,
    }
    return otsu_summary, per_layer_records


# ---------------- Load All Saved Results ----------------
def fallback_otsu_from_csv(csv_file: Path) -> dict | None:
    if not csv_file.exists():
        return None
    with csv_file.open() as f:
        for row in csv.DictReader(f):
            if row.get("shots") == "0" or "Otsu" in row.get("method", ""):
                return {
                    "n_seeds": int(row.get("seeds") or 1),
                    "iou_mean": float(row["iou_mean"]),
                    "iou_std": 0.0,
                    "broken_mean": float(row["broken_pct_mean"]),
                    "broken_std": 0.0,
                    "merged_mean": float(row["merged_pct_mean"]),
                    "merged_std": 0.0,
                    "cp_leak_mean": float(row["cp_leak_pct_mean"]) if row.get("cp_leak_pct_mean") else None,
                    "cp_leak_std": 0.0,
                    "trace_mean": None, "trace_std": None,
                    "pad_mean": None, "pad_std": None,
                    "via_mean": None, "via_std": None,
                    "macro_mean": None, "macro_std": None,
                }
    return None


meta_file = DATA_ROOT / "meta.json"
meta = json.loads(meta_file.read_text()) if meta_file.exists() else None

sources = {
    "unet": FINAL_DIR / "results_segpcbx_unet_test.json",
    "prompt": FINAL_DIR / "results_segpcbx_prompt_only_test.json",
    "lora_K1": FINAL_DIR / "results_segpcbx_lora_K1_test.json",
    "lora_K5": FINAL_DIR / "results_segpcbx_lora_K5_test.json",
    "lora_K10": FINAL_DIR / "results_segpcbx_lora_K10_test.json",
    "lora_K5_notile": FINAL_DIR / "results_segpcbx_lora_K5_notile_test.json",
}

print("=== Sample raw seed[0] entries (schema check) ===")
for tag in ("unet", "prompt", "lora_K5"):
    d = json.loads(sources[tag].read_text())
    r0 = next(iter(d["runs"].keys()))
    s0 = _to_seed_list(d["runs"][r0])[0]
    print(f"  [{tag} -> {r0}]: {s0}")

raw_runs = {}
for prefix, p in sources.items():
    parsed = parse_experiment_json(p)
    for rname, rows in parsed.items():
        raw_runs[f"{prefix}__{rname}"] = rows

stats = normalize_scales_and_summarize(raw_runs)
if meta is not None:
    otsu_stats, otsu_layers = eval_otsu_test(meta)
else:
    otsu_stats = fallback_otsu_from_csv(OUT_DIR / "master_benchmark_table.csv")
    if otsu_stats is None:
        raise FileNotFoundError(f"Missing {meta_file} and no Otsu row in {OUT_DIR / 'master_benchmark_table.csv'}")
    otsu_layers = []
stats["otsu"] = otsu_stats
print(f"\nOtsu live test eval: IoU={otsu_stats['iou_mean']:.3f}, broken={otsu_stats['broken_mean']:.1f}%, "
      f"merged={otsu_stats['merged_mean']:.1f}%, cp_leak={otsu_stats['cp_leak_mean']}")

# Guardrail: fail loudly if any core metric failed to parse
for k, s in stats.items():
    for f in ("iou_mean", "broken_mean", "merged_mean"):
        if s[f] is None:
            raise ValueError(f"Failed to parse '{f}' for run '{k}': {s}")

extra_topo = json.loads((TAMPER_DIR / "extra_topology_metrics.json").read_text())


def parse_tamper_json(path):
    d = json.loads(Path(path).read_text())
    m = d["metrics"]
    def _m(sub):
        return {
            "tp": int(_num(_pick(sub, ("tp", "TP"), 0))),
            "fp": int(_num(_pick(sub, ("fp", "FP"), 0))),
            "fn": int(_num(_pick(sub, ("fn", "FN"), 0))),
            "p": float(_num(_pick(sub, ("precision", "P", "p"), 0.0))),
            "r": float(_num(_pick(sub, ("recall", "R", "r"), 0.0))),
            "f1": float(_num(_pick(sub, ("f1", "F1", "f1_score"), 0.0))),
        }
    return {
        "clean_fa": f"{d.get('clean_fa_boards', '?')}/{d.get('clean_boards_total', '?')}",
        "val_fp": d.get("calibration", {}).get("val_fp_per_board"),
        "anchors": d.get("graph_stats", {}).get("avg_pad_via_anchors"),
        "bridge": _m(m["bridge"]),
        "cut": _m(m["cut"]),
        "overall": _m(m["overall"]),
    }


tamper_files = [
    ("Oracle (GT Masks)", TAMPER_DIR / "tamper_oracle.json", False),
    ("K=1 LoRA plain", TAMPER_DIR / "tamper_K1_lora_plain_seed0_norepair.json", False),
    ("K=1 LoRA plain (+repair)", TAMPER_DIR / "tamper_K1_lora_plain_seed0_repair.json", True),
    ("K=1 LoRA +clDice", TAMPER_DIR / "tamper_K1_lora_cldice_seed0_norepair.json", False),
    ("K=1 LoRA +clDice (+repair)", TAMPER_DIR / "tamper_K1_lora_cldice_seed0_repair.json", True),
    ("K=5 LoRA plain", TAMPER_DIR / "tamper_K5_lora_plain_seed0_norepair.json", False),
    ("K=5 LoRA plain (+repair)", TAMPER_DIR / "tamper_K5_lora_plain_seed0_repair.json", True),
    ("K=5 LoRA +clDice", TAMPER_DIR / "tamper_K5_lora_cldice_seed0_norepair.json", False),
    ("K=5 LoRA +clDice (+repair)", TAMPER_DIR / "tamper_K5_lora_cldice_seed0_repair.json", True),
    ("K=10 LoRA plain", TAMPER_DIR / "tamper_K10_lora_plain_seed0_norepair.json", False),
    ("K=10 LoRA plain (+repair)", TAMPER_DIR / "tamper_K10_lora_plain_seed0_repair.json", True),
    ("K=10 LoRA +clDice", TAMPER_DIR / "tamper_K10_lora_cldice_seed0_norepair.json", False),
    ("K=10 LoRA +clDice (+repair)", TAMPER_DIR / "tamper_K10_lora_cldice_seed0_repair.json", True),
]
tamper_rows = [(label, parse_tamper_json(p), is_rep) for label, p, is_rep in tamper_files if p.exists()]
print("Tamper Oracle parsed check:", tamper_rows[0][1]["overall"])


# ---------------- Write Master CSV & Markdown Summary ----------------
def fmt_pm(s, field, dec=3, pct=False):
    m = s.get(f"{field}_mean")
    sd = s.get(f"{field}_std")
    if m is None:
        return "N/A"
    suf = "%" if pct else ""
    if s["n_seeds"] > 1 and sd is not None:
        return f"{m:.{dec}f}{suf} ± {sd:.{dec}f}{suf}"
    return f"{m:.{dec}f}{suf}"


def fmt_val(s, field, dec=3, pct=False):
    m = s.get(f"{field}_mean")
    if m is None:
        return "N/A"
    return f"{m:.{dec}f}%" if pct else f"{m:.{dec}f}"


master_rows = [
    ("0", "Otsu Threshold (binary)", "otsu"),
    ("1", "U-Net 4-class (plain, 300 steps)", "unet__K1_bce_dice"),
    ("1", "U-Net 4-class (+clDice, 300 steps)", "unet__K1_bce_dice_cldice"),
    ("1", "Prompt-only SAM 3 (binary)", "prompt__K1_prompt_only"),
    ("1", "SAM 3 + LoRA (plain, tile=288)", "lora_K1__K1_lora_plain"),
    ("1", "SAM 3 + LoRA (+clDice, tile=288)", "lora_K1__K1_lora_cldice"),
    ("5", "U-Net 4-class (plain, 300 steps)", "unet__K5_bce_dice"),
    ("5", "U-Net 4-class (+clDice, 300 steps)", "unet__K5_bce_dice_cldice"),
    ("5", "Prompt-only SAM 3 (binary)", "prompt__K5_prompt_only"),
    ("5", "SAM 3 + LoRA (plain, tile=0)", "lora_K5_notile__K5_lora_plain"),
    ("5", "SAM 3 + LoRA (+clDice, tile=0)", "lora_K5_notile__K5_lora_cldice"),
    ("5", "SAM 3 + LoRA (plain, tile=288)", "lora_K5__K5_lora_plain"),
    ("5", "SAM 3 + LoRA (+clDice, tile=288)", "lora_K5__K5_lora_cldice"),
    ("10", "U-Net 4-class (plain, 300 steps)", "unet__K10_bce_dice"),
    ("10", "U-Net 4-class (+clDice, 300 steps)", "unet__K10_bce_dice_cldice"),
    ("10", "Prompt-only SAM 3 (binary)", "prompt__K10_prompt_only"),
    ("10", "SAM 3 + LoRA (plain, tile=288)", "lora_K10__K10_lora_plain"),
    ("10", "SAM 3 + LoRA (+clDice, tile=288)", "lora_K10__K10_lora_cldice"),
]

csv_path = OUT_DIR / "master_benchmark_table.csv"
with csv_path.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["shots", "method", "seeds", "iou_mean", "iou_std", "broken_pct_mean", "broken_pct_std",
                "merged_pct_mean", "merged_pct_std", "cp_leak_pct_mean", "cp_leak_pct_std",
                "trace_iou", "pad_iou", "via_iou", "macro_iou"])
    for k, label, key in master_rows:
        s = stats[key]
        w.writerow([
            k, label, s["n_seeds"],
            s["iou_mean"], s["iou_std"],
            s["broken_mean"], s["broken_std"],
            s["merged_mean"], s["merged_std"],
            s["cp_leak_mean"], s["cp_leak_std"],
            s["trace_mean"], s["pad_mean"], s["via_mean"], s["macro_mean"],
        ])

md = []
md.append("# ConnectSAM SegPCBX (`pcb9`) Final Benchmark Summary\n")
md.append("Evaluated on `3` held-out contiguous test regions (`12` clean layers, `142` nets) from the `4x4` intra-board spatial split of deduplicated 4-layer `pcb9` (`10 train / 3 val / 3 test`). All multi-seed values report `mean ± std` across `3` seeds.\n")

md.append("## 1. Master Segmentation & Connectivity Benchmark (`test` regions)\n")
md.append("| Shots | Method | FG IoU | Broken (%) | Merged (%) | `cp_leak` (%) | Trace IoU | Pad IoU | Via IoU | Macro IoU |")
md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
for k, label, key in master_rows:
    s = stats[key]
    md.append(
        f"| K={k} | {label} | {fmt_pm(s, 'iou', 3)} | {fmt_pm(s, 'broken', 1, True)} | "
        f"{fmt_pm(s, 'merged', 1, True)} | {fmt_pm(s, 'cp_leak', 1, True)} | "
        f"{fmt_val(s, 'trace', 3)} | {fmt_val(s, 'pad', 3)} | {fmt_val(s, 'via', 3)} | {fmt_val(s, 'macro', 3)} |"
    )

md.append("\n## 2. Tiling Ablation at `K=5` (`tile=0` Full-Frame vs. `tile=288` Tiled)\n")
md.append("| Variant | Inference | FG IoU | Broken (%) | Merged (%) | `cp_leak` (%) | Trace / Pad / Via IoU | Macro IoU |")
md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
for label, inf, key in [
    ("SAM 3 + LoRA plain", "tile=0", "lora_K5_notile__K5_lora_plain"),
    ("SAM 3 + LoRA plain", "tile=288", "lora_K5__K5_lora_plain"),
    ("SAM 3 + LoRA +clDice", "tile=0", "lora_K5_notile__K5_lora_cldice"),
    ("SAM 3 + LoRA +clDice", "tile=288", "lora_K5__K5_lora_cldice"),
]:
    s = stats[key]
    tpv = f"{fmt_val(s, 'trace', 3)} / {fmt_val(s, 'pad', 3)} / {fmt_val(s, 'via', 3)}"
    md.append(f"| {label} | `{inf}` | {fmt_pm(s, 'iou', 3)} | {fmt_pm(s, 'broken', 1, True)} | {fmt_pm(s, 'merged', 1, True)} | {fmt_pm(s, 'cp_leak', 1, True)} | {tpv} | {fmt_val(s, 'macro', 3)} |")

md.append("\n## 3. Extra Pixel & Topology Metrics (`seed=0` test clean layers)\n")
md.append("| Run | IoU | Dice | clDice | Betti-0 MAE |")
md.append("| :--- | :---: | :---: | :---: | :---: |")
for tag, row in extra_topo.items():
    md.append(f"| `{tag}` | {row['iou']:.3f} | {row['dice']:.3f} | {row['cldice']:.3f} | {row['betti0_mae']:.2f} |")

md.append("\n## 4. RQ3 Multi-Layer Graph Tamper Detection (`test` split, `12` bridges + `6` cuts)\n")
md.append("| Mode / Run | Clean FA | Pad/Via Anchors | Bridge P / R / F1 | Cut P / R / F1 | Overall P / R / F1 |")
md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
for label, tr, _ in tamper_rows:
    anc = f"{tr['anchors']:.1f}" if tr["anchors"] is not None else "N/A"
    b, c, o = tr["bridge"], tr["cut"], tr["overall"]
    md.append(
        f"| {label} | {tr['clean_fa']} | {anc} | "
        f"{b['p']:.3f} / {b['r']:.3f} / {b['f1']:.3f} | "
        f"{c['p']:.3f} / {c['r']:.3f} / {c['f1']:.3f} | "
        f"{o['p']:.3f} / {o['r']:.3f} / {o['f1']:.3f} |"
    )

md.append("\n### Scope & Diagnostic Notes\n")
md.append("- **Intra-board scope:** All splits are contiguous non-overlapping regions of one 4-layer SegPCBX board (`pcb9`), not cross-board generalization.\n")
md.append("- **Negative finding on `soft-clDice`:** Across `K=1, 5, 10` (both tiled and untiled), `soft-clDice` provides no consistent improvement over plain LoRA on `pcb9`.\n")
md.append("- **RQ3 predicted-mask caveat:** Oracle graph diff achieves `1.000` F1 (`18/18`, `0/3` clean FA), whereas predicted masks exhibit cut-blindness (`1/6` to `2/6` recall) and `3/3` clean-board false alarms when diffed against human ground-truth masks.\n")
md.append("- **Class-preserving `--repair` ablation:** Morphological closing bridges small foreground gaps as trace pixels (`class=1`) while keeping original pad (`2`) and via (`3`) anchors intact.\n")

(OUT_DIR / "BENCHMARK_SUMMARY.md").write_text("\n".join(md))


# ---------------- Helper for Clean Axes ----------------
def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)


# ---------------- Figure 1: Headline IoU vs Broken & Merged ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=220)

# Panel-specific explicit data-space label positions to avoid any collisions
fig1_layout = {
    "broken": {
        "k_traj": {"K=1": ((0.679, 7.6), "center"), "K=5": ((0.855, 5.5), "right")},
        "otsu": ((0.185, 0.7), "left", False),
        "unet__K10_bce_dice": ((0.445, 11.2), "left", True),
        "unet__K10_bce_dice_cldice": ((0.34, 13.0), "right", False),
        "prompt__K10_prompt_only": ((0.572, 1.0), "center", False),
        "lora_K10__K10_lora_plain": ((0.97, 9.6), "right", True),
        "lora_K10__K10_lora_cldice": ((0.97, 13.0), "right", True),
    },
    "merged": {
        "k_traj": {"K=1": ((0.679, 10.5), "center"), "K=5": ((0.84, 10.5), "right")},
        "otsu": ((0.19, 98.5), "left", False),
        "unet__K10_bce_dice": ((0.43, 35.0), "center", True),
        "unet__K10_bce_dice_cldice": ((0.34, 21.0), "right", True),
        "prompt__K10_prompt_only": ((0.572, 23.0), "center", True),
        "lora_K10__K10_lora_plain": ((0.97, 27.0), "right", True),
        "lora_K10__K10_lora_cldice": ((0.97, 40.0), "right", True),
    },
}

k10_points = [
    ("Otsu (K=0)", "otsu", COLORS["otsu"], "X"),
    ("U-Net plain (K=10)", "unet__K10_bce_dice", COLORS["unet_plain"], "s"),
    ("U-Net +clDice (K=10)", "unet__K10_bce_dice_cldice", COLORS["unet_cldice"], "D"),
    ("Prompt-only SAM 3 (K=10)", "prompt__K10_prompt_only", COLORS["prompt"], "^"),
    ("SAM 3 + LoRA plain (K=10)", "lora_K10__K10_lora_plain", COLORS["lora_plain"], "o"),
    ("SAM 3 + LoRA +clDice (K=10)", "lora_K10__K10_lora_cldice", COLORS["lora_cldice"], "P"),
]

for ax, metric, ylabel, title in [
    (axes[0], "broken", "Broken Nets (%) — Lower is Better", "A. Foreground IoU vs. Broken Nets (K=10)"),
    (axes[1], "merged", "Falsely Merged Nets (%) — Lower is Better", "B. Foreground IoU vs. Merged Nets (K=10)"),
]:
    style_ax(ax)
    lay = fig1_layout[metric]
    traj_keys = ["lora_K1__K1_lora_plain", "lora_K5__K5_lora_plain", "lora_K10__K10_lora_plain"]
    tx = [stats[k]["iou_mean"] for k in traj_keys]
    ty = [stats[k][f"{metric}_mean"] for k in traj_keys]
    ax.plot(tx, ty, linestyle=":", color=COLORS["lora_plain"], linewidth=1.3, alpha=0.8)
    for k_lbl, x0, y0 in zip(["K=1", "K=5"], tx[:2], ty[:2]):
        ax.scatter([x0], [y0], color=COLORS["lora_plain"], s=42, alpha=0.45, edgecolors="#111111", linewidths=0.7)
        k_xy, k_ha = lay["k_traj"][k_lbl]
        ax.annotate(f"LoRA {k_lbl}", (x0, y0), xytext=k_xy, textcoords="data", ha=k_ha, fontsize=7.5, color="#1E3A8A")

    all_y = list(ty)
    for name, key, col, mk in k10_points:
        s = stats[key]
        x, y = s["iou_mean"], s[f"{metric}_mean"]
        xerr = s["iou_std"] if s["n_seeds"] > 1 else 0.0
        yerr = s[f"{metric}_std"] if s["n_seeds"] > 1 else 0.0
        all_y.append(y + (yerr or 0.0))
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt=mk, color=col, markersize=7.5,
                    markeredgecolor="#111111", markeredgewidth=0.7, elinewidth=1.0, capsize=2.5, zorder=4)
        xytext, ha, use_arrow = lay[key]
        ap = dict(arrowstyle="-", color="#64748B", lw=0.8, shrinkA=2, shrinkB=4) if use_arrow else None
        ax.annotate(
            name, (x, y), xytext=xytext, textcoords="data", ha=ha, fontsize=7.8,
            fontweight="semibold" if "LoRA plain" in name else "normal", color="#111111", arrowprops=ap,
        )

    max_y = max(all_y)
    pad_y = max(3.5, 0.14 * max_y)
    ax.set_xlabel("Foreground IoU — Higher is Better", fontsize=9.5, fontweight="semibold")
    ax.set_ylabel(ylabel, fontsize=9.5, fontweight="semibold")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlim(0.05, 1.00)
    ax.set_ylim(-0.06 * max(max_y, 10.0), max_y + pad_y)

fig.suptitle("SegPCBX (pcb9) Test Regions: Overlap vs. Circuit Connectivity", fontsize=12, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig1_iou_vs_connectivity.png", dpi=220, bbox_inches="tight")
plt.close(fig)


# ---------------- Figure 2: Few-Shot Scaling (IoU & Copper-Plane Leakage) ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=220)
ks = [1, 5, 10]
series = [
    ("SAM 3 + LoRA (plain)", ["lora_K1__K1_lora_plain", "lora_K5__K5_lora_plain", "lora_K10__K10_lora_plain"], COLORS["lora_plain"], "o", "-"),
    ("SAM 3 + LoRA (+clDice)", ["lora_K1__K1_lora_cldice", "lora_K5__K5_lora_cldice", "lora_K10__K10_lora_cldice"], COLORS["lora_cldice"], "s", "--"),
    ("Prompt-only SAM 3", ["prompt__K1_prompt_only", "prompt__K5_prompt_only", "prompt__K10_prompt_only"], COLORS["prompt"], "^", "-."),
    ("U-Net 4-class (plain)", ["unet__K1_bce_dice", "unet__K5_bce_dice", "unet__K10_bce_dice"], COLORS["unet_plain"], "D", ":"),
    ("U-Net 4-class (+clDice)", ["unet__K1_bce_dice_cldice", "unet__K5_bce_dice_cldice", "unet__K10_bce_dice_cldice"], COLORS["unet_cldice"], "v", ":"),
]

ax = axes[0]
style_ax(ax)
for label, keys, col, mk, ls in series:
    ys = [stats[k]["iou_mean"] for k in keys]
    es = [stats[k]["iou_std"] or 0.0 for k in keys]
    ax.errorbar(ks, ys, yerr=es, label=label, color=col, marker=mk, linestyle=ls,
                linewidth=1.8, markersize=6.5, markeredgecolor="#111111", markeredgewidth=0.6, capsize=3)
ax.axhline(stats["otsu"]["iou_mean"], color=COLORS["otsu"], linestyle="--", linewidth=1.1, label=f"Otsu ({stats['otsu']['iou_mean']:.3f})")
ax.set_xticks(ks)
ax.set_xticklabels(["K=1", "K=5", "K=10"])
ax.set_ylabel("Foreground IoU (mean ± std)", fontsize=9.5, fontweight="semibold")
ax.set_xlabel("Labeled Support Shots (K)", fontsize=9.5, fontweight="semibold")
ax.set_title("A. Few-Shot Segmentation Scaling", fontsize=10.5, fontweight="bold", pad=8)
ax.set_ylim(0.0, 1.02)
ax.legend(loc="lower right")

ax = axes[1]
style_ax(ax)
plotted_cp = False
for label, keys, col, mk, ls in series:
    ys = [stats[k]["cp_leak_mean"] for k in keys]
    if any(v is None for v in ys):
        continue
    es = [stats[k]["cp_leak_std"] or 0.0 for k in keys]
    ax.errorbar(ks, ys, yerr=es, label=label, color=col, marker=mk, linestyle=ls,
                linewidth=1.8, markersize=6.5, markeredgecolor="#111111", markeredgewidth=0.6, capsize=3)
    plotted_cp = True
if otsu_stats["cp_leak_mean"] is not None:
    ax.text(0.03, 0.94, f"Otsu copper-plane leakage: {otsu_stats['cp_leak_mean']:.1f}% (off-scale)",
            transform=ax.transAxes, fontsize=7.8, va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F9FAFB", edgecolor="#9CA3AF", linewidth=0.7))
ax.set_xticks(ks)
ax.set_xticklabels(["K=1", "K=5", "K=10"])
ax.set_ylabel("Copper-Plane Leakage (%) — Lower is Better", fontsize=9.5, fontweight="semibold")
ax.set_xlabel("Labeled Support Shots (K)", fontsize=9.5, fontweight="semibold")
ax.set_title("B. Copper-Plane Rejection Across Shots", fontsize=10.5, fontweight="bold", pad=8)
if plotted_cp:
    ax.legend(loc="center right")

fig.suptitle("Few-Shot Scaling on SegPCBX (pcb9) Test Regions (3 Seeds)", fontsize=12, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig2_few_shot_scaling.png", dpi=220, bbox_inches="tight")
plt.close(fig)


# ---------------- Figure 3: Per-Class IoU & Tiling Ablation ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=220)

ax = axes[0]
style_ax(ax)
classes = ["trace", "pad", "via", "macro"]
clabels = ["Trace\n(3.8% px)", "Pad\n(1.4% px)", "Via\n(5.8% px)", "Macro\nAvg"]
bar_specs = [
    ("U-Net K=10", "unet__K10_bce_dice", "#9CA3AF"),
    ("LoRA K=1", "lora_K1__K1_lora_plain", "#93C5FD"),
    ("LoRA K=5", "lora_K5__K5_lora_plain", "#3B82F6"),
    ("LoRA K=10", "lora_K10__K10_lora_plain", "#1E3A8A"),
]
x = np.arange(len(classes))
w = 0.19
for idx, (blbl, key, col) in enumerate(bar_specs):
    vals = [stats[key][f"{c}_mean"] or 0.0 for c in classes]
    errs = [stats[key][f"{c}_std"] or 0.0 for c in classes]
    bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, yerr=errs, label=blbl, color=col,
                  edgecolor="#111111", linewidth=0.6, capsize=2, error_kw={"linewidth": 0.9})
    if blbl == "LoRA K=10":
        for bx, v in zip(bars, vals):
            ax.text(bx.get_x() + bx.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(clabels)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Per-Class IoU (mean ± std)", fontsize=9.5, fontweight="semibold")
ax.set_title("A. Per-Class IoU (Pad Bottleneck vs. Via/Trace)", fontsize=10.5, fontweight="bold", pad=8)
ax.legend(loc="upper left", ncol=2)

ax = axes[1]
style_ax(ax)
t_metrics = [("iou", "FG IoU\n(×100)", 100.0), ("broken", "Broken\n(%)", 1.0), ("merged", "Merged\n(%)", 1.0), ("cp_leak", "CP Leak\n(%)", 1.0)]
t_specs = [
    ("Plain (tile=0)", "lora_K5_notile__K5_lora_plain", "#C4B5FD"),
    ("Plain (tile=288)", "lora_K5__K5_lora_plain", "#1D4ED8"),
    ("+clDice (tile=0)", "lora_K5_notile__K5_lora_cldice", "#99F6E4"),
    ("+clDice (tile=288)", "lora_K5__K5_lora_cldice", "#0F766E"),
]
x = np.arange(len(t_metrics))
for idx, (tlbl, key, col) in enumerate(t_specs):
    vals = [(stats[key][f"{m}_mean"] or 0.0) * sc for m, _, sc in t_metrics]
    errs = [(stats[key][f"{m}_std"] or 0.0) * sc for m, _, sc in t_metrics]
    bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, yerr=errs, label=tlbl, color=col,
                  edgecolor="#111111", linewidth=0.6, capsize=2, error_kw={"linewidth": 0.9})
    for bx, v in zip(bars, vals):
        ax.text(bx.get_x() + bx.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6)
ax.set_xticks(x)
ax.set_xticklabels([m[1] for m in t_metrics])
ax.set_ylim(0, 108)
ax.set_ylabel("Score / Rate (%)", fontsize=9.5, fontweight="semibold")
ax.set_title("B. K=5 Inference Tiling Ablation (tile=0 vs. 288)", fontsize=10.5, fontweight="bold", pad=8)
ax.legend(loc="upper right", ncol=2, fontsize=7.8)

fig.suptitle("Diagnostic Breakdown: Class Imbalance & Spatial Tiling Impact", fontsize=12, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig3_per_class_and_tiling.png", dpi=220, bbox_inches="tight")
plt.close(fig)


# ---------------- Figure 4: RQ3 Tamper F1 & Topology Scaling ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=220)

ax = axes[0]
style_ax(ax)
norep = [(lbl, tr) for lbl, tr, is_rep in tamper_rows if not is_rep]
xlbls = [lbl.replace(" (GT Masks)", "\n(GT)").replace(" LoRA ", "\n") for lbl, _ in norep]
x = np.arange(len(norep))
w = 0.25
b_f1 = [tr["bridge"]["f1"] for _, tr in norep]
c_f1 = [tr["cut"]["f1"] for _, tr in norep]
o_f1 = [tr["overall"]["f1"] for _, tr in norep]

b1 = ax.bar(x - w, b_f1, width=w, label="Bridge F1 (n=12)", color="#1D4ED8", edgecolor="#111111", linewidth=0.6)
b2 = ax.bar(x, c_f1, width=w, label="Cut F1 (n=6)", color="#DC2626", edgecolor="#111111", linewidth=0.6)
b3 = ax.bar(x + w, o_f1, width=w, label="Overall F1 (n=18)", color="#374151", edgecolor="#111111", linewidth=0.6)
for bars in (b1, b2, b3):
    for bx in bars:
        h = bx.get_height()
        ax.text(bx.get_x() + bx.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=5.8, rotation=90)
ax.set_xticks(x)
ax.set_xticklabels(xlbls, fontsize=7.6)
ax.set_ylim(0, 1.22)
ax.set_ylabel("F1 Score", fontsize=9.5, fontweight="semibold")
ax.set_title("A. RQ3 Tamper Detection (Oracle vs. Predicted Masks)", fontsize=10.5, fontweight="bold", pad=8)
ax.legend(loc="upper right", fontsize=8.0)

ax = axes[1]
style_ax(ax)
p_tags = ["K1_lora_plain_seed0", "K5_lora_plain_seed0", "K10_lora_plain_seed0"]
c_tags = ["K1_lora_cldice_seed0", "K5_lora_cldice_seed0", "K10_lora_cldice_seed0"]
ax.plot(ks, [extra_topo[t]["dice"] for t in p_tags], marker="o", color="#1D4ED8", linewidth=1.8, label="Dice (plain)")
ax.plot(ks, [extra_topo[t]["cldice"] for t in p_tags], marker="s", color="#0F766E", linewidth=1.8, label="clDice (plain)")
ax.plot(ks, [extra_topo[t]["cldice"] for t in c_tags], marker="^", linestyle="--", color="#0F766E", linewidth=1.3, alpha=0.75, label="clDice (+clDice)")
ax.set_xticks(ks)
ax.set_xticklabels(["K=1", "K=5", "K=10"])
ax.set_ylim(0.84, 1.00)
ax.set_xlabel("Labeled Support Shots (K)", fontsize=9.5, fontweight="semibold")
ax.set_ylabel("Dice / clDice (Higher is Better)", fontsize=9.5, fontweight="semibold")

ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.plot(ks, [extra_topo[t]["betti0_mae"] for t in p_tags], marker="D", linestyle="-.", color="#DC2626", linewidth=1.8, label="Betti-0 MAE (plain)")
ax2.set_ylabel("Betti-0 MAE (Lower is Better)", fontsize=9.5, fontweight="semibold", color="#DC2626")
ax2.tick_params(axis="y", colors="#DC2626")
ax2.set_ylim(0, 5.0)

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.8)
ax.set_title("B. Topology Metrics Scaling (seed=0 Test Clean)", fontsize=10.5, fontweight="bold", pad=8)

fig.suptitle("Downstream Tamper Detection & Topological Accuracy", fontsize=12, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig4_rq3_tamper_and_topology.png", dpi=220, bbox_inches="tight")
plt.close(fig)


# ---------------- Visual Failure-Case Overlays ----------------
PRED_K10 = Path(_args.pred_dir)
if meta is None or not PRED_K10.exists():
    print("data_root or pred_dir not found; skipping visual overlays.")
    raise SystemExit(0)


def colorize_4class(mask, xray_gray=None, alpha=0.78):
    h, w = mask.shape
    base = (np.stack([xray_gray, xray_gray, xray_gray], axis=-1).astype(np.float32) * 0.55) if xray_gray is not None else np.zeros((h, w, 3), dtype=np.float32)
    palette = {
        1: np.array([37, 99, 235], dtype=np.float32),   # Trace: Blue
        2: np.array([245, 158, 11], dtype=np.float32),  # Pad: Amber
        3: np.array([16, 185, 129], dtype=np.float32),  # Via: Emerald
    }
    out = base.copy()
    for cid, col in palette.items():
        m = (mask == cid)
        if m.any():
            out[m] = alpha * col + (1.0 - alpha) * base[m]
    return np.clip(out, 0, 255).astype(np.uint8)


def colorize_binary(mask_bool, xray_gray, col=(220, 38, 38), alpha=0.65):
    base = np.stack([xray_gray, xray_gray, xray_gray], axis=-1).astype(np.float32) * 0.60
    out = base.copy()
    out[mask_bool] = alpha * np.array(col, dtype=np.float32) + (1.0 - alpha) * base[mask_bool]
    return np.clip(out, 0, 255).astype(np.uint8)


def load_gray_and_mask(info, pred_dir=None):
    img = cv2.imread(str(DATA_ROOT / info["image"]), cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(str(DATA_ROOT / info["mask"]), cv2.IMREAD_UNCHANGED)
    if gt.ndim == 3:
        gt = gt[:, :, 0]
    pr = None
    if pred_dir is not None:
        pr = cv2.imread(str(Path(pred_dir) / Path(info["mask"]).name), cv2.IMREAD_UNCHANGED)
        if pr is not None and pr.ndim == 3:
            pr = pr[:, :, 0]
    return img, gt, pr


# Overlay 1: Copper-Plane Rejection
best_cp_rec = sorted(otsu_layers, key=lambda r: (r["cp_area"], r["otsu_fp"]), reverse=True)[0]
img1, gt1, pr1 = load_gray_and_mask(best_cp_rec["info"], PRED_K10)
_, otsu1_u8 = cv2.threshold(img1, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
otsu1 = otsu1_u8 > 0
lora1_iou = float(((gt1 > 0) & (pr1 > 0)).sum()) / (float(((gt1 > 0) | (pr1 > 0)).sum()) + 1e-8)

fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.8), dpi=220)
for ax, (im, cmap, ttl) in zip(axes, [
    (img1, "gray", f"X-ray ({best_cp_rec['board_id']} {best_cp_rec['lname']})"),
    (colorize_4class(gt1, img1), None, "Ground Truth (4-Class)"),
    (colorize_binary(otsu1, img1, (220, 38, 38), 0.60), None, f"Otsu Baseline (IoU {best_cp_rec['otsu_iou']:.2f})"),
    (colorize_4class(pr1, img1), None, f"SAM 3 + LoRA K=10 (IoU {lora1_iou:.3f})"),
]):
    ax.imshow(im, cmap=cmap)
    ax.set_title(ttl, fontsize=9.2, fontweight="bold", pad=6)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#222222"); sp.set_linewidth(0.9)

fig.legend(handles=[
    mpatches.Patch(color="#2563EB", label="Trace"),
    mpatches.Patch(color="#F59E0B", label="Pad"),
    mpatches.Patch(color="#10B981", label="Via"),
    mpatches.Patch(color="#DC2626", label="Otsu Foreground / Copper-Plane Bleed"),
], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
fig.suptitle("Failure Mode Contrast 1: Copper-Plane Rejection (Otsu Bleed vs. SAM 3 + LoRA)", fontsize=11.5, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(OUT_DIR / "overlay1_copper_plane_rejection.png", dpi=220, bbox_inches="tight")
plt.close(fig)


# Overlay 2: Pad Bottleneck
best_pad = None
for rec in otsu_layers:
    img, gt, pr = load_gray_and_mask(rec["info"], PRED_K10)
    gt_p = (gt == 2)
    pr_p = (pr == 2)
    if gt_p.sum() < 80:
        continue
    pad_iou = float((gt_p & pr_p).sum()) / (float((gt_p | pr_p).sum()) + 1e-8)
    err = (gt_p ^ pr_p).astype(np.float32)
    h, w = err.shape
    cs = min(220, h, w)
    score_map = cv2.boxFilter(err + 0.5 * gt_p.astype(np.float32), -1, (cs, cs), normalize=False)
    half = cs // 2
    sub = score_map[half:h - half, half:w - half]
    if sub.size == 0:
        continue
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    cy, cx = iy + half, ix + half
    cand = (float(sub[iy, ix]), pad_iou, rec, img, gt, pr, (cy - half, cy + half, cx - half, cx + half))
    if best_pad is None or cand[0] > best_pad[0]:
        best_pad = cand

if best_pad is not None:
    _, pad_iou_l, rec_p, img_p, gt_p_full, pr_p_full, (y0, y1, x0, x1) = best_pad
    img_c = img_p[y0:y1, x0:x1]
    gt_c = gt_p_full[y0:y1, x0:x1]
    pr_c = pr_p_full[y0:y1, x0:x1]

    err_vis = np.stack([img_c, img_c, img_c], axis=-1).astype(np.float32) * 0.45
    err_vis[(gt_c == 2) & (pr_c == 2)] = [22, 163, 74]
    err_vis[(gt_c == 2) & (pr_c != 2)] = [220, 38, 38]
    err_vis[(gt_c != 2) & (pr_c == 2)] = [37, 99, 235]
    err_vis = np.clip(err_vis, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.8), dpi=220)
    for ax, (im, cmap, ttl) in zip(axes, [
        (img_c, "gray", f"Zoomed X-ray ({rec_p['board_id']} {rec_p['lname']})"),
        (colorize_4class(gt_c, img_c), None, "Ground Truth (Pad = Amber)"),
        (colorize_4class(pr_c, img_c), None, f"SAM 3 + LoRA K=10 (Layer Pad IoU {pad_iou_l:.2f})"),
        (err_vis, None, "Pad Error Map (TP / FN / FP)"),
    ]):
        ax.imshow(im, cmap=cmap)
        ax.set_title(ttl, fontsize=9.0, fontweight="bold", pad=6)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#222222"); sp.set_linewidth(0.9)

    fig.legend(handles=[
        mpatches.Patch(color="#16A34A", label="Pad TP (Correct)"),
        mpatches.Patch(color="#DC2626", label="Pad FN (Missed / Labeled Trace or BG)"),
        mpatches.Patch(color="#2563EB", label="Pad FP (Over-predicted Pad)"),
    ], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
    fig.suptitle("Failure Mode 2: Pad Class Bottleneck (~0.50 IoU on 1.35% Pixel Share)", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "overlay2_pad_bottleneck.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# Overlay 3: Cut-Blindness vs. Caught Bridge
def locate_tamper_patch(meta, ttype):
    candidates = []
    for b in meta["boards"]:
        if b["split"] != "test":
            continue
        for t in b.get("tampers", []):
            if t.get("type") != ttype:
                continue
            lid = t["layer"]
            img_cl, gt_cl, _ = load_gray_and_mask(b["layers"][f"L{lid}_clean"])
            img_tp, gt_tp, pr_tp = load_gray_and_mask(b["layers"][f"L{lid}_tampered"], PRED_K10)
            diff = ((gt_cl > 0) & (gt_tp == 0)) if ttype == "cut" else ((gt_tp > 0) & (gt_cl == 0))
            if diff.sum() < 8:
                continue
            c0, c1 = int(round(t["center"][0])), int(round(t["center"][1]))
            h, w = diff.shape
            best_pt, best_hits = None, -1
            for py, px in [(c0, c1), (c1, c0)]:
                if 0 <= py < h and 0 <= px < w:
                    y0, y1 = max(0, py - 24), min(h, py + 24)
                    x0, x1 = max(0, px - 24), min(w, px + 24)
                    hits = int(diff[y0:y1, x0:x1].sum())
                    if hits > best_hits:
                        best_hits = hits
                        best_pt = (py, px)
            if best_pt is None or best_hits < 5:
                continue
            py, px = best_pt
            y0, y1 = max(0, py - 24), min(h, py + 24)
            x0, x1 = max(0, px - 24), min(w, px + 24)
            local_diff = np.zeros_like(diff)
            local_diff[y0:y1, x0:x1] = diff[y0:y1, x0:x1]
            ys, xs = np.where(local_diff)
            cy, cx = int(np.mean(ys)), int(np.mean(xs))
            fg_ratio = float((pr_tp > 0)[local_diff].mean())
            candidates.append({
                "board_id": b["board_id"], "layer": lid, "cy": cy, "cx": cx,
                "fg_ratio": fg_ratio, "n_px": int(local_diff.sum()),
                "img_cl": img_cl, "img_tp": img_tp, "gt_tp": gt_tp, "pr_tp": pr_tp,
            })
    return candidates


cuts = locate_tamper_patch(meta, "cut")
bridges = locate_tamper_patch(meta, "bridge")

if cuts and bridges:
    worst_cut = max(cuts, key=lambda d: d["fg_ratio"])
    best_bridge = max(bridges, key=lambda d: (d["fg_ratio"], d["n_px"]))

    fig, axes = plt.subplots(2, 4, figsize=(14.0, 7.2), dpi=220)
    for row_idx, (rec, tag) in enumerate([(worst_cut, "MISSED CUT"), (best_bridge, "CAUGHT BRIDGE")]):
        h, w = rec["img_tp"].shape
        half = 80
        cy = min(max(rec["cy"], half), h - half)
        cx = min(max(rec["cx"], half), w - half)
        sy, sx = slice(cy - half, cy + half), slice(cx - half, cx + half)
        ry, rx = rec["cy"] - (cy - half), rec["cx"] - (cx - half)

        sub_cl = rec["img_cl"][sy, sx]
        sub_tp = rec["img_tp"][sy, sx]
        sub_gt = colorize_4class(rec["gt_tp"][sy, sx], sub_tp)
        sub_pr = colorize_4class(rec["pr_tp"][sy, sx], sub_tp)

        if tag == "MISSED CUT":
            pred_title = f"SAM 3 + LoRA K=10 ({rec['fg_ratio']*100:.0f}% Cut Filled)"
            col_ring = "#DC2626"
        else:
            pred_title = f"SAM 3 + LoRA K=10 ({rec['fg_ratio']*100:.0f}% Bridge Captured)"
            col_ring = "#16A34A"

        for col_idx, (im, cmap, ttl) in enumerate([
            (sub_cl, "gray", f"{tag}: Clean X-ray ({rec['board_id']} L{rec['layer']})"),
            (sub_tp, "gray", "Tampered X-ray (Edit Highlighted)"),
            (sub_gt, None, "Ground Truth Tampered Mask"),
            (sub_pr, None, pred_title),
        ]):
            ax = axes[row_idx, col_idx]
            ax.imshow(im, cmap=cmap)
            ax.set_title(ttl, fontsize=9.0, fontweight="bold", pad=5)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#222222"); sp.set_linewidth(0.9)
            if col_idx >= 1:
                ax.add_patch(mpatches.Circle((rx, ry), radius=18, fill=False, edgecolor=col_ring, linewidth=1.6, linestyle="--"))

    fig.suptitle("Failure Mode 3: Single-Image Cut-Blindness vs. Bridge Visibility (SAM 3 + LoRA K=10)", fontsize=11.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "overlay3_tamper_cut_vs_bridge.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Cut overlay: {worst_cut['board_id']} L{worst_cut['layer']} ({worst_cut['fg_ratio']*100:.1f}% cut filled)")
    print(f"Bridge overlay: {best_bridge['board_id']} L{best_bridge['layer']} ({best_bridge['fg_ratio']*100:.1f}% bridge captured)")

print("\nAll benchmarks and overlays generated under:", OUT_DIR)
