"""
build_site_assets.py - Build crisp static images and verified benchmark JSON/JS
payload (`site/data.js` + `site/img/`) directly from local SegPCBX (`pcb9`) and
synthetic (`data_v2`) results.

Usage:
  python3 site/build_site_assets.py
"""
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from eval_protocol import comp_counts, iou

REPO = Path(__file__).resolve().parent.parent
SITE = REPO / "site"
IMG_DIR = SITE / "img"
SEG_ROOT = REPO / "data_segpcbx"
RESULTS_SEG = REPO / "results" / "segpcbx_v2_1"
RESULTS_V2 = REPO / "results" / "data_v2"
FIG_SEG = REPO / "figures_segpcbx"
FIG_V2 = REPO / "figures_v2"

# Color palette for masks (RGB -> stored as BGR for OpenCV)
# Background stays transparent/dark-substrate tinted from normalized X-ray
RGB_TRACE = np.array([37, 125, 224], dtype=np.float32)   # #257de0 blue
RGB_PAD = np.array([217, 119, 6], dtype=np.float32)      # #d97706 amber
RGB_VIA = np.array([13, 148, 136], dtype=np.float32)     # #0d9488 teal
RGB_PLANE = np.array([100, 100, 94], dtype=np.float32)   # #64645e warm slate
RGB_OTSU = np.array([163, 58, 29], dtype=np.float32)     # #a33a1d rust bleed

SELECTED_SCENES = [
    {
        "id": "c20_L1",
        "board_id": "pcb9_c20",
        "layer": 1,
        "title": "pcb9_c20 · Layer 1 (Traces, Cut & Bridge)",
        "focus_label": "Simulated trace cut & nearby bridge",
        "zoom_xy": (453, 141),
        "zoom_half": 56,
        "has_tamper": True,
    },
    {
        "id": "c30_L3",
        "board_id": "pcb9_c30",
        "layer": 3,
        "title": "pcb9_c30 · Layer 3 (Pads, Cut & Bridge)",
        "focus_label": "Pad corner, cut gap & bridging strip",
        "zoom_xy": (458, 88),
        "zoom_half": 68,
        "has_tamper": True,
    },
    {
        "id": "c31_L3",
        "board_id": "pcb9_c31",
        "layer": 3,
        "title": "pcb9_c31 · Layer 3 (Dense Routing, Cut & Bridge)",
        "focus_label": "Dense traces, pads & simulated defects",
        "zoom_xy": (438, 122),
        "zoom_half": 68,
        "has_tamper": True,
    },
    {
        "id": "c20_L3",
        "board_id": "pcb9_c20",
        "layer": 3,
        "title": "pcb9_c20 · Layer 3 (Pad Bottleneck Region)",
        "focus_label": "Rectangular solder pad (0.499 class IoU bottleneck)",
        "zoom_xy": (380, 347),
        "zoom_half": 60,
        "has_tamper": False,
    },
    {
        "id": "c20_L2",
        "board_id": "pcb9_c20",
        "layer": 2,
        "title": "pcb9_c20 · Layer 2 (Heavy Copper Pour & Hollow Vias)",
        "focus_label": "Hollow via rings inside bright copper pour",
        "zoom_xy": (289, 121),
        "zoom_half": 64,
        "has_tamper": False,
    },
]


def to_rgb_bg(gray: np.ndarray) -> np.ndarray:
    """Dark subtle X-ray substrate canvas locked to [0..255] fixed contrast."""
    g3 = np.repeat(gray[:, :, None].astype(np.float32), 3, axis=2)
    return g3 * 0.36


def render_4class(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = to_rgb_bg(gray)
    for cid, col in ((1, RGB_TRACE), (2, RGB_PAD), (3, RGB_VIA)):
        m = mask == cid
        if m.any():
            out[m] = 0.15 * out[m] + 0.85 * col
    return np.clip(out, 0, 255).astype(np.uint8)


def render_6class(gray: np.ndarray, full6: np.ndarray, mask4: np.ndarray) -> np.ndarray:
    out = to_rgb_bg(gray)
    cp = full6 == 4
    if cp.any():
        out[cp] = 0.28 * out[cp] + 0.72 * RGB_PLANE
    for cid, col in ((1, RGB_TRACE), (2, RGB_PAD), (3, RGB_VIA)):
        m = mask4 == cid
        if m.any():
            out[m] = 0.15 * out[m] + 0.85 * col
    return np.clip(out, 0, 255).astype(np.uint8)


def render_otsu(gray: np.ndarray, otsu: np.ndarray, diff_mask: np.ndarray | None = None) -> np.ndarray:
    out = to_rgb_bg(gray)
    m = otsu > 0
    if m.any():
        out[m] = 0.25 * out[m] + 0.75 * RGB_OTSU
    if diff_mask is not None and diff_mask.any():
        # Subtle bright white hairline outline around ground-truth tamper pixels in zoom clarity
        contours, _ = cv2.findContours(diff_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 255, 255), 1)
    return np.clip(out, 0, 255).astype(np.uint8)


def save_rgb(path: Path, rgb: np.ndarray, max_dim: int | None = None):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if max_dim is not None:
        h, w = bgr.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            bgr = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 9])


def save_gray(path: Path, gray: np.ndarray, max_dim: int | None = None):
    out = gray
    if max_dim is not None:
        h, w = out.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            out = cv2.resize(out, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_PNG_COMPRESSION, 9])


def crop_box(img: np.ndarray, cx: int, cy: int, half: int) -> np.ndarray:
    h, w = img.shape[:2]
    x0 = max(0, min(w - 2 * half, cx - half))
    y0 = max(0, min(h - 2 * half, cy - half))
    return img[y0 : y0 + 2 * half, x0 : x0 + 2 * half]


def export_segpcbx_scenes() -> list[dict]:
    meta = json.loads((SEG_ROOT / "meta.json").read_text())
    boards = {b["board_id"]: b for b in meta["boards"]}
    scenes_out = []

    for sc in SELECTED_SCENES:
        b = boards[sc["board_id"]]
        l = sc["layer"]
        variants_list = ("clean", "tampered") if sc["has_tamper"] else ("clean",)
        clean_mask = cv2.imread(str(SEG_ROOT / b["layers"][f"L{l}_clean"]["mask"]), cv2.IMREAD_UNCHANGED)
        t_events = [t for t in b.get("tampers", []) if t.get("layer") == l]
        cx, cy = sc["zoom_xy"]
        half = sc["zoom_half"]

        variants_data = {}
        for var in variants_list:
            info = b["layers"][f"L{l}_{var}"]
            gray = cv2.imread(str(SEG_ROOT / info["image"]), cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(str(SEG_ROOT / info["mask"]), cv2.IMREAD_UNCHANGED)
            f6_p = SEG_ROOT / "masks_6class" / Path(b["layers"][f"L{l}_clean"]["mask"]).name
            full6 = cv2.imread(str(f6_p), cv2.IMREAD_UNCHANGED) if f6_p.exists() else clean_mask.copy()
            _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            diff_mask = None
            if var == "tampered":
                diff_mask = (clean_mask > 0) ^ (mask > 0)

            stem = f"{sc['id']}-{var}"
            # Full panels at 320px width for crisp fast load; zoom panels at native pixel crop
            xray_rgb = np.repeat(gray[:, :, None], 3, axis=2)
            # Mark zoom ROI subtly on full X-ray & save clean zoom without box
            H, W = gray.shape
            x0 = max(0, min(W - 2 * half, cx - half))
            y0 = max(0, min(H - 2 * half, cy - half))

            save_gray(IMG_DIR / f"{stem}-xray.png", gray, max_dim=360)
            save_rgb(IMG_DIR / f"{stem}-planes.png", render_6class(gray, full6, mask), max_dim=360)
            save_rgb(IMG_DIR / f"{stem}-gt.png", render_4class(gray, mask), max_dim=360)
            save_rgb(IMG_DIR / f"{stem}-otsu.png", render_otsu(gray, otsu), max_dim=360)

            save_gray(IMG_DIR / f"{stem}-xray-zoom.png", crop_box(gray, cx, cy, half))
            save_rgb(IMG_DIR / f"{stem}-planes-zoom.png", crop_box(render_6class(gray, full6, mask), cx, cy, half))
            save_rgb(IMG_DIR / f"{stem}-gt-zoom.png", crop_box(render_4class(gray, mask), cx, cy, half))
            save_rgb(
                IMG_DIR / f"{stem}-otsu-zoom.png",
                crop_box(render_otsu(gray, otsu, diff_mask=diff_mask), cx, cy, half),
            )

            cp = full6 == 4
            cp_leak = float(((otsu > 0) & cp).sum() / max(int(cp.sum()), 1))
            brk, mrg, n_gt = comp_counts(otsu, mask, min_px=15)
            n_clean_nets = comp_counts(clean_mask, clean_mask, min_px=15)[2]

            variants_data[var] = {
                "width": int(W),
                "height": int(H),
                "crop_box": [int(x0), int(y0), int(2 * half), int(2 * half)],
                "otsu_iou": round(float(iou(otsu, mask)), 3),
                "otsu_cp_leak": round(cp_leak, 3),
                "otsu_broken": int(brk),
                "otsu_merged": int(mrg),
                "gt_nets": int(n_gt),
                "clean_nets": int(n_clean_nets),
                "px_trace": int((mask == 1).sum()),
                "px_pad": int((mask == 2).sum()),
                "px_via": int((mask == 3).sum()),
                "px_plane": int(cp.sum()),
                "cut_px": int(((clean_mask > 0) & (mask == 0)).sum()) if var == "tampered" else 0,
                "bridge_px": int(((mask > 0) & (clean_mask == 0)).sum()) if var == "tampered" else 0,
                "tamper_events": t_events if var == "tampered" else [],
            }

        scenes_out.append({
            "id": sc["id"],
            "board_id": sc["board_id"],
            "layer": l,
            "title": sc["title"],
            "focus_label": sc["focus_label"],
            "has_tamper": sc["has_tamper"],
            "variants": variants_data,
        })
    return scenes_out


def load_segpcbx_benchmarks() -> dict:
    csv_rows = []
    with (FIG_SEG / "master_benchmark_table.csv").open() as f:
        for row in csv.DictReader(f):
            def fnum(k):
                v = row.get(k, "")
                return round(float(v), 4) if v not in ("", None) else None
            csv_rows.append({
                "shots": int(row["shots"]),
                "method": row["method"],
                "seeds": int(row["seeds"]),
                "iou_mean": fnum("iou_mean"),
                "iou_std": fnum("iou_std"),
                "broken_pct_mean": fnum("broken_pct_mean"),
                "broken_pct_std": fnum("broken_pct_std"),
                "merged_pct_mean": fnum("merged_pct_mean"),
                "merged_pct_std": fnum("merged_pct_std"),
                "cp_leak_pct_mean": fnum("cp_leak_pct_mean"),
                "cp_leak_pct_std": fnum("cp_leak_pct_std"),
                "trace_iou": fnum("trace_iou"),
                "pad_iou": fnum("pad_iou"),
                "via_iou": fnum("via_iou"),
                "macro_iou": fnum("macro_iou"),
            })

    # Tamper detection rows from results/segpcbx_v2_1/tamper/
    tamper_defs = [
        ("Oracle (GT Masks)", "tamper_oracle.json", False),
        ("K=1 SAM 3 + LoRA (plain)", "tamper_K1_lora_plain_seed0_norepair.json", False),
        ("K=1 SAM 3 + LoRA (plain + repair)", "tamper_K1_lora_plain_seed0_repair.json", True),
        ("K=1 SAM 3 + LoRA (+clDice)", "tamper_K1_lora_cldice_seed0_norepair.json", False),
        ("K=1 SAM 3 + LoRA (+clDice + repair)", "tamper_K1_lora_cldice_seed0_repair.json", True),
        ("K=5 SAM 3 + LoRA (plain)", "tamper_K5_lora_plain_seed0_norepair.json", False),
        ("K=5 SAM 3 + LoRA (plain + repair)", "tamper_K5_lora_plain_seed0_repair.json", True),
        ("K=5 SAM 3 + LoRA (+clDice)", "tamper_K5_lora_cldice_seed0_norepair.json", False),
        ("K=5 SAM 3 + LoRA (+clDice + repair)", "tamper_K5_lora_cldice_seed0_repair.json", True),
        ("K=10 SAM 3 + LoRA (plain)", "tamper_K10_lora_plain_seed0_norepair.json", False),
        ("K=10 SAM 3 + LoRA (plain + repair)", "tamper_K10_lora_plain_seed0_repair.json", True),
        ("K=10 SAM 3 + LoRA (+clDice)", "tamper_K10_lora_cldice_seed0_norepair.json", False),
        ("K=10 SAM 3 + LoRA (+clDice + repair)", "tamper_K10_lora_cldice_seed0_repair.json", True),
    ]
    tamper_rows = []
    for label, fname, is_rep in tamper_defs:
        d = json.loads((RESULTS_SEG / "tamper" / fname).read_text())
        tamper_rows.append({
            "label": label,
            "is_repair": is_rep,
            "clean_fa_boards": d["clean_fa_boards"],
            "clean_boards_total": d["clean_boards_total"],
            "anchors": round(d["graph_stats"]["avg_pad_via_anchors"], 1),
            "nodes": round(d["graph_stats"]["avg_nodes"], 1),
            "edges": round(d["graph_stats"]["avg_edges"], 1),
            "bridge": d["metrics"]["bridge"],
            "cut": d["metrics"]["cut"],
            "overall": d["metrics"]["overall"],
        })

    extra_topo = json.loads((RESULTS_SEG / "tamper" / "extra_topology_metrics.json").read_text())
    v2_summary = json.loads((RESULTS_V2 / "metrics_summary.json").read_text())

    return {
        "segpcbx_table": csv_rows,
        "segpcbx_tamper": tamper_rows,
        "segpcbx_extra_topo": extra_topo,
        "synthetic_v2": v2_summary,
    }


def copy_diagnostic_images():
    copies = [
        (FIG_SEG / "overlay1_copper_plane_rejection.png", IMG_DIR / "diag-copper-plane.png"),
        (FIG_SEG / "overlay2_pad_bottleneck.png", IMG_DIR / "diag-pad-bottleneck.png"),
        (FIG_SEG / "overlay3_tamper_cut_vs_bridge.png", IMG_DIR / "diag-cut-vs-bridge.png"),
        (FIG_V2 / "fig3_v2_networkx_tamper_overlay.png", IMG_DIR / "v2-networkx-overlay.png"),
    ]
    for src, dst in copies:
        if src.exists():
            shutil.copy2(src, dst)


def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    scenes = export_segpcbx_scenes()
    benchmarks = load_segpcbx_benchmarks()
    copy_diagnostic_images()

    payload = {
        "scenes": scenes,
        **benchmarks,
    }
    out_js = SITE / "data.js"
    out_js.write_text("window.CONNECTSAM = " + json.dumps(payload, indent=2) + ";\n")
    total_kb = sum(p.stat().st_size for p in IMG_DIR.glob("*.png")) / 1024.0
    print(f"Generated {len(list(IMG_DIR.glob('*.png')))} PNGs ({total_kb:.1f} KB) and {out_js}")


if __name__ == "__main__":
    main()
