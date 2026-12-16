import argparse
import json
from pathlib import Path

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

# Clean light-theme styling (#ffffff canvas, crisp sans-serif typography)
plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.8,
})


def load_json_if_exists(name: str, results_dir: Path | None = None) -> dict | None:
    candidates = []
    if results_dir is not None:
        candidates.append(results_dir / name)
    candidates.extend([Path("results/data_v2") / name, Path(name)])
    for p in candidates:
        if p.exists():
            return json.loads(p.read_text())
    return None


def summarize_runs(runs_dict: dict, prefix: str) -> tuple[float, float, float, float]:
    """Return (mean_iou, std_iou, mean_broken_pct, std_broken_pct) across seeds."""
    entries = runs_dict.get(prefix, [])
    if not entries:
        return np.nan, 0.0, np.nan, 0.0
    ious = [e["iou"]["est"] for e in entries]
    brokens = [e["broken_rate"]["est"] * 100.0 for e in entries]
    return float(np.mean(ious)), float(np.std(ious)), float(np.mean(brokens)), float(np.std(brokens))


def find_unet_keys(unet_runs: dict, K: int) -> tuple[str | None, str | None]:
    plain_k, cl_k = None, None
    for k in unet_runs:
        if k.startswith(f"K{K}_"):
            if "cldice" in k.lower():
                cl_k = k
            else:
                plain_k = k
    return plain_k, cl_k


# =====================================================================
# Figure 1: RQ1 Pixel IoU vs. Broken-Net Rate + Shot Scaling
# =====================================================================
def plot_fig1_rq1(out_dir: Path, results_dir: Path | None = None):
    unet = load_json_if_exists("results_test_unet.json", results_dir)
    prompt = load_json_if_exists("results_test_sam3_prompt.json", results_dir)
    lora = load_json_if_exists("results_test_sam3_lora.json", results_dir)
    tiled = load_json_if_exists("results_test_sam3_tiled.json", results_dir)

    shots = [1, 5, 10]
    series = {}

    if prompt and "runs" in prompt:
        series["Prompt-Only SAM 3"] = {
            "color": "#94a3b8", "marker": "X", "ls": ":",
            "data": [summarize_runs(prompt["runs"], f"K{K}_prompt_only") for K in shots],
        }
    if unet and "runs" in unet:
        u_plain, u_cl = [], []
        for K in shots:
            pk, ck = find_unet_keys(unet["runs"], K)
            u_plain.append(summarize_runs(unet["runs"], pk) if pk else (np.nan, 0, np.nan, 0))
            u_cl.append(summarize_runs(unet["runs"], ck) if ck else (np.nan, 0, np.nan, 0))
        series["Few-Shot U-Net (BCE+Dice)"] = {
            "color": "#ea580c", "marker": "s", "ls": "--", "data": u_plain,
        }
        if any(not np.isnan(d[0]) for d in u_cl):
            series["Few-Shot U-Net (+clDice)"] = {
                "color": "#f59e0b", "marker": "D", "ls": "--", "data": u_cl,
            }
    if lora and "runs" in lora:
        series["SAM 3 + LoRA (Full-Board, plain)"] = {
            "color": "#2563eb", "marker": "o", "ls": "-",
            "data": [summarize_runs(lora["runs"], f"K{K}_lora_plain") for K in shots],
        }
        series["SAM 3 + LoRA (Full-Board, +clDice)"] = {
            "color": "#0d9488", "marker": "^", "ls": "-",
            "data": [summarize_runs(lora["runs"], f"K{K}_lora_cldice") for K in shots],
        }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=300)

    # Panel A: Pixel IoU vs Broken-Net Rate
    ax1.axvspan(0.84, 1.0, ymin=0.0, ymax=0.145, color="#ecfdf5", alpha=0.85, zorder=0)
    ax1.text(0.922, -0.58, "Target Zone\n(High IoU, ~0% Broken)", color="#047857", fontsize=8.0, ha="center", va="center")

    for label, cfg in series.items():
        ious = [d[0] for d in cfg["data"]]
        brks = [d[2] for d in cfg["data"]]
        ax1.plot(ious, brks, color=cfg["color"], linestyle=cfg["ls"], linewidth=1.7, alpha=0.85)
        for idx, K in enumerate(shots):
            if np.isnan(ious[idx]):
                continue
            ax1.scatter(ious[idx], brks[idx], color=cfg["color"], marker=cfg["marker"], s=65, edgecolor="#ffffff", linewidth=0.8, zorder=4)
            # Annotate shot counts cleanly without colliding across paired sibling curves
            if label == "Prompt-Only SAM 3":
                offsets = {1: (6, 4), 5: (8, 3), 10: (8, -9)}
                ax1.annotate(f"K={K}", (ious[idx], brks[idx]), textcoords="offset points", xytext=offsets[K], fontsize=7.8, color=cfg["color"])
            elif label == "Few-Shot U-Net (BCE+Dice)":
                offsets = {1: (-8, 2), 5: (-8, 2), 10: (-8, 3)}
                ax1.annotate(f"K={K}", (ious[idx], brks[idx]), textcoords="offset points", xytext=offsets[K], ha="right", fontsize=7.8, color=cfg["color"])
            elif label == "SAM 3 + LoRA (Full-Board, plain)":
                offsets = {1: (0, 8), 5: (-6, 8), 10: (4, 8)}
                ax1.annotate(f"K={K}", (ious[idx], brks[idx]), textcoords="offset points", xytext=offsets[K], ha="center", fontsize=7.8, color=cfg["color"])

    if tiled and "runs" in tiled:
        t_iou, _, t_brk, _ = summarize_runs(tiled["runs"], "K5_lora_plain")
        if not np.isnan(t_iou):
            ax1.scatter([t_iou], [t_brk], color="#7c3aed", marker="*", s=190, edgecolor="#ffffff", linewidth=0.9, zorder=6, label="SAM 3 + LoRA (256x256 Tiled, K=5)")
            ax1.annotate(
                f"Tiled K=5\n({t_iou:.3f} IoU, 0.0% broken)",
                (t_iou, t_brk),
                textcoords="offset points",
                xytext=(-210, 56),
                fontsize=8.3,
                fontweight="bold",
                color="#6d28d9",
                arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.0, connectionstyle="arc3,rad=-0.12"),
            )

    ax1.set_title("A. Pixel IoU vs. Broken-Net Paradox (data_v2 Test)")
    ax1.set_xlabel("Mean Pixel IoU (Higher is Better)")
    ax1.set_ylabel("Broken Nets % (Lower is Better)")
    ax1.set_xlim(0.22, 1.01)
    ax1.set_ylim(-1.15, 12.2)
    ax1.grid(True)

    # Panel B: Broken-Net Rate vs Few-Shot Count K
    x = np.arange(len(shots))
    for label, cfg in series.items():
        brks = [d[2] for d in cfg["data"]]
        stds = [d[3] for d in cfg["data"]]
        ax2.errorbar(x, brks, yerr=stds, label=label, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["ls"], linewidth=1.8, markersize=6.5, capsize=3.5)

    if tiled and "runs" in tiled:
        t_iou, _, t_brk, _ = summarize_runs(tiled["runs"], "K5_lora_plain")
        if not np.isnan(t_iou):
            ax2.scatter([1], [t_brk], color="#7c3aed", marker="*", s=180, edgecolor="#ffffff", linewidth=0.9, zorder=6, label="SAM 3 + LoRA (256x256 Tiled, K=5)")

    ax2.set_title("B. Circuit Connectivity Across Few-Shot Regimes")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["1-Shot (K=1)", "5-Shot (K=5)", "10-Shot (K=10)"])
    ax2.set_ylabel("Broken Nets % (Mean ± SD across Seeds)")
    ax2.set_ylim(-0.8, 16.5)
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    plt.tight_layout(pad=1.6)
    out_path = out_dir / "fig1_rq1_iou_vs_broken.png"
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


# =====================================================================
# Figure 2: RQ3 End-to-End Hardware Tamper Detection
# =====================================================================
def plot_fig2_rq3(out_dir: Path):
    methods = [
        "Otsu Thresholding\n(no repair)",
        "Otsu Thresholding\n(+ repair)",
        "SAM 3 + LoRA K=5\n(+clDice + repair)",
        "SAM 3 + LoRA K=1\n(+clDice, no repair)",
        "SAM 3 + LoRA K=5\n(plain / +clDice)",
        "SAM 3 + LoRA K=1\n(plain, no repair)",
        "Ground-Truth\nOracle Ceiling",
    ]
    bridge_f1 = [0.095, 0.095, 1.000, 0.974, 1.000, 1.000, 1.000]
    cut_f1 = [0.261, 0.182, 0.919, 1.000, 0.976, 1.000, 1.000]
    overall_f1 = [0.182, 0.140, 0.961, 0.987, 0.988, 1.000, 1.000]
    clean_fa = ["0.0% FA", "0.0% FA", "0.0% FA", "0.0% FA", "5.0% FA", "0.0% FA", "0.0% FA"]

    y = np.arange(len(methods))
    h = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    ax.barh(y - h, bridge_f1, height=h, color="#3b82f6", label="Bridge Tamper F1 (Short-Circuit)")
    ax.barh(y, cut_f1, height=h, color="#0d9488", label="Cut Tamper F1 (Open-Circuit)")
    bars_ov = ax.barh(y + h, overall_f1, height=h, color="#1e293b", label="Overall Tamper F1")

    for idx, bar in enumerate(bars_ov):
        w = bar.get_width()
        ax.text(w + 0.015, bar.get_y() + bar.get_height() / 2.0, f"F1={w:.3f}  ({clean_fa[idx]})", va="center", fontsize=8.5, fontweight="bold", color="#1e293b")

    ax.annotate(
        "Post-hoc --repair closes 3 real cuts\n(Cut Recall 1.000 -> 0.850)",
        xy=(0.919, 2), xytext=(0.48, 1.25),
        fontsize=8.3, color="#b45309", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#f59e0b", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.1),
    )

    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    ax.set_xlim(0.0, 1.24)
    ax.set_xlabel("Tamper Detection F1 Score on Held-Out Test Split (40 Tampers: 20 Bridges + 20 Cuts)")
    ax.set_title("End-to-End RQ3 Graph Tamper Detection on data_v2 Test Boards")
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    plt.tight_layout(pad=1.5)
    out_path = out_dir / "fig2_rq3_tamper_detection.png"
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


# =====================================================================
# Figure 3: NetworkX Circuit Graph Overlay (Clean vs. Tampered)
# =====================================================================
def mask_to_nx_graph(mask_bin: np.ndarray) -> tuple[nx.Graph, np.ndarray]:
    """Extract skeleton and topological NetworkX graph (terminals, junctions, trace edges)."""
    skel = skeletonize(mask_bin > 0)
    skel_u8 = skel.astype(np.uint8)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = ndimage.convolve(skel_u8, kernel, mode="constant", cval=0) * skel_u8

    G = nx.Graph()
    node_map = np.full(skel.shape, -1, dtype=np.int32)
    nid = 0

    # Cluster junction pixels (deg >= 3) into single junction centroids
    junc_mask = deg >= 3
    lbl, n_junc = ndimage.label(junc_mask, structure=np.ones((3, 3)))
    for j in range(1, n_junc + 1):
        ys, xs = np.where(lbl == j)
        cy, cx = float(np.mean(ys)), float(np.mean(xs))
        G.add_node(nid, pos=(cx, cy), kind="junction")
        node_map[ys, xs] = nid
        nid += 1

    # Terminal / endpoint pixels (deg == 1)
    term_ys, term_xs = np.where(deg == 1)
    for y, x in zip(term_ys, term_xs):
        if node_map[y, x] == -1:
            G.add_node(nid, pos=(float(x), float(y)), kind="terminal")
            node_map[y, x] = nid
            nid += 1

    # Trace edges along degree-2 skeleton paths
    visited_edge_px = set()
    H, W = skel.shape
    node_coords = np.argwhere(node_map >= 0)
    for y0, x0 in node_coords:
        u = int(node_map[y0, x0])
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx_ = y0 + dy, x0 + dx
                if not (0 <= ny < H and 0 <= nx_ < W) or not skel[ny, nx_]:
                    continue
                if node_map[ny, nx_] >= 0:
                    v = int(node_map[ny, nx_])
                    if u < v and not G.has_edge(u, v):
                        p1, p2 = G.nodes[u]["pos"], G.nodes[v]["pos"]
                        G.add_edge(u, v, path=[p1, p2])
                    continue
                if (ny, nx_) in visited_edge_px:
                    continue
                path = [(float(x0), float(y0)), (float(nx_), float(ny))]
                visited_edge_px.add((ny, nx_))
                py, px = y0, x0
                cy, cx = ny, nx_
                while True:
                    nbrs = []
                    for ddy in (-1, 0, 1):
                        for ddx in (-1, 0, 1):
                            if ddy == 0 and ddx == 0:
                                continue
                            ty, tx = cy + ddy, cx + ddx
                            if 0 <= ty < H and 0 <= tx < W and skel[ty, tx] and (ty, tx) != (py, px):
                                nbrs.append((ty, tx))
                    if not nbrs:
                        break
                    # Prefer unvisited or node pixel
                    nxt = None
                    for ty, tx in nbrs:
                        if node_map[ty, tx] >= 0:
                            nxt = (ty, tx)
                            break
                        if (ty, tx) not in visited_edge_px:
                            nxt = (ty, tx)
                            break
                    if nxt is None:
                        break
                    ty, tx = nxt
                    if node_map[ty, tx] >= 0:
                        v = int(node_map[ty, tx])
                        path.append(G.nodes[v]["pos"])
                        if u != v:
                            G.add_edge(u, v, path=path)
                        break
                    visited_edge_px.add((ty, tx))
                    path.append((float(tx), float(ty)))
                    py, px = cy, cx
                    cy, cx = ty, tx

    return G, skel


def resolve_pred_dir(pred_dir: str | None) -> Path:
    if pred_dir is not None:
        return Path(pred_dir)
    for cand in (
        Path("colab_artifacts/preds_sam3_test/K1_lora_plain_seed0"),
        Path("preds_sam3_test/K1_lora_plain_seed0"),
    ):
        if cand.exists():
            return cand
    return Path("preds_sam3_test/K1_lora_plain_seed0")


def find_sample_test_pair(root: str = "data_v2", pred_dir: str | None = None):
    root_p = Path(root)
    pred_p = resolve_pred_dir(pred_dir)
    meta = json.loads((root_p / "meta.json").read_text())

    for b in meta["boards"]:
        if b.get("split") != "test":
            continue
        layers = b["layers"]
        # Case 1: L0_clean & L0_tampered inside b["layers"]
        for base in ("L0", "L1"):
            ck, tk = f"{base}_clean", f"{base}_tampered"
            if ck in layers and tk in layers:
                c_pred_file = pred_p / Path(layers[ck]["mask"]).name
                t_pred_file = pred_p / Path(layers[tk]["mask"]).name
                if c_pred_file.exists() and t_pred_file.exists():
                    return {
                        "board_id": b.get("id", b.get("board_id", "test_board")),
                        "layer": base,
                        "clean_img": cv2.imread(str(root_p / layers[ck]["image"]), cv2.IMREAD_GRAYSCALE),
                        "tamp_img": cv2.imread(str(root_p / layers[tk]["image"]), cv2.IMREAD_GRAYSCALE),
                        "clean_pred": cv2.imread(str(c_pred_file), cv2.IMREAD_GRAYSCALE) > 127,
                        "tamp_pred": cv2.imread(str(t_pred_file), cv2.IMREAD_GRAYSCALE) > 127,
                        "tampers": b.get("tampers", []),
                    }
    raise RuntimeError("Could not find paired clean/tampered test predictions in pred_dir.")


def draw_graph_on_ax(ax, img: np.ndarray, mask: np.ndarray, G: nx.Graph, title: str):
    H, W = img.shape
    rgb = np.stack([img, img, img], axis=-1).astype(np.float32) / 255.0
    # Subtle soft-blue tint on SAM 3 predicted copper mask
    tint = np.array([0.82, 0.91, 1.0], dtype=np.float32)
    rgb[mask] = 0.55 * rgb[mask] + 0.45 * tint
    ax.imshow(rgb)

    # Draw traced skeleton edges
    for _, _, edata in G.edges(data=True):
        pts = np.asarray(edata.get("path", []))
        if len(pts) >= 2:
            ax.plot(pts[:, 0], pts[:, 1], color="#2563eb", linewidth=1.35, alpha=0.92, zorder=3)

    # Draw terminal and junction nodes
    terms = [d["pos"] for _, d in G.nodes(data=True) if d.get("kind") == "terminal"]
    juncs = [d["pos"] for _, d in G.nodes(data=True) if d.get("kind") == "junction"]
    if terms:
        tx, ty = zip(*terms)
        ax.scatter(tx, ty, s=22, color="#0d9488", edgecolor="#ffffff", linewidth=0.6, zorder=4)
    if juncs:
        jx, jy = zip(*juncs)
        ax.scatter(jx, jy, s=30, marker="s", color="#4f46e5", edgecolor="#ffffff", linewidth=0.6, zorder=5)

    ax.set_title(title)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_fig3_networkx_overlay(out_dir: Path, data_root: str = "data_v2", pred_dir: str | None = None):
    sample = find_sample_test_pair(root=data_root, pred_dir=pred_dir)
    G_clean, skel_clean = mask_to_nx_graph(sample["clean_pred"])
    G_tamp, skel_tamp = mask_to_nx_graph(sample["tamp_pred"])

    # Locate topological differences (cuts = lost skeleton pixels, bridges = added skeleton pixels)
    dist_to_tamp = ndimage.distance_transform_edt(~skel_tamp)
    dist_to_clean = ndimage.distance_transform_edt(~skel_clean)
    cut_px = skel_clean & (dist_to_tamp > 2.5)
    bridge_px = skel_tamp & (dist_to_clean > 2.5)

    anomalies = []
    for kind, px_mask, color in (("CUT", cut_px, "#d97706"), ("BRIDGE", bridge_px, "#dc2626")):
        lbl, n_obj = ndimage.label(px_mask, structure=np.ones((3, 3)))
        best_area, best_xy = 0, None
        for i in range(1, n_obj + 1):
            ys, xs = np.where(lbl == i)
            if len(ys) > best_area:
                best_area = len(ys)
                best_xy = (float(np.mean(xs)), float(np.mean(ys)))
        if best_xy is not None and best_area >= 3:
            anomalies.append((kind, best_xy[0], best_xy[1], color))

    fig = plt.figure(figsize=(14.2, 5.2), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 0.95], wspace=0.14)

    ax_c = fig.add_subplot(gs[0])
    draw_graph_on_ax(
        ax_c, sample["clean_img"], sample["clean_pred"], G_clean,
        f"A. Clean X-Ray + NetworkX Graph\n({sample['board_id']} {sample['layer']} | {G_clean.number_of_nodes()} nodes, {G_clean.number_of_edges()} edges)",
    )

    ax_t = fig.add_subplot(gs[1])
    draw_graph_on_ax(
        ax_t, sample["tamp_img"], sample["tamp_pred"], G_tamp,
        f"B. Tampered X-Ray + Graph Diff\n({G_tamp.number_of_nodes()} nodes, {G_tamp.number_of_edges()} edges)",
    )

    for kind, cx, cy, col in anomalies:
        circ = mpatches.Circle((cx, cy), radius=24, fill=False, edgecolor=col, linestyle="--", linewidth=2.0, zorder=7)
        ax_t.add_patch(circ)
        ax_t.text(
            cx, max(18, cy - 29), f"{kind} DETECTED",
            color="#ffffff", fontsize=8.0, fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=col, edgecolor="none"), zorder=8,
        )

    # Panel C: Stacked zoomed crops around detected anomaly (or board center)
    gs_sub = gs[2].subgridspec(2, 1, hspace=0.24)
    ax_z1 = fig.add_subplot(gs_sub[0])
    ax_z2 = fig.add_subplot(gs_sub[1])

    H, W = sample["clean_img"].shape
    if anomalies:
        akind, zx, zy, acol = anomalies[0]
    else:
        akind, zx, zy, acol = "REGION", W / 2.0, H / 2.0, "#2563eb"
    half = 48
    x0, x1 = int(np.clip(zx - half, 0, W - 2 * half)), int(np.clip(zx + half, 2 * half, W))
    y0, y1 = int(np.clip(zy - half, 0, H - 2 * half)), int(np.clip(zy + half, 2 * half, H))

    draw_graph_on_ax(ax_z1, sample["clean_img"], sample["clean_pred"], G_clean, f"C1. Zoomed Clean Reference ({akind} Site)")
    ax_z1.set_xlim(x0, x1)
    ax_z1.set_ylim(y1, y0)

    draw_graph_on_ax(ax_z2, sample["tamp_img"], sample["tamp_pred"], G_tamp, f"C2. Zoomed Tampered Graph ({akind} Site)")
    ax_z2.set_xlim(x0, x1)
    ax_z2.set_ylim(y1, y0)
    if anomalies:
        ax_z2.add_patch(mpatches.Circle((zx, zy), radius=18, fill=False, edgecolor=acol, linestyle="--", linewidth=1.8, zorder=7))

    legend_handles = [
        plt.Line2D([0], [0], color="#2563eb", lw=1.8, label="Traced Net Edge"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0d9488", markersize=7, label="Terminal Node (deg=1)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#4f46e5", markersize=7, label="Junction Node (deg>=3)"),
        mpatches.Patch(facecolor="none", edgecolor="#d97706", linestyle="--", lw=1.5, label="Cut Tamper"),
        mpatches.Patch(facecolor="none", edgecolor="#dc2626", linestyle="--", lw=1.5, label="Bridge Tamper"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", bbox_to_anchor=(0.5, -0.02))

    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.10)
    out_path = out_dir / "fig3_networkx_tamper_overlay.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate data_v2 benchmark figures for README / paper.")
    ap.add_argument("--results-dir", type=Path, default=Path("results/data_v2"))
    ap.add_argument("--out-dir", type=Path, default=Path("figures"))
    ap.add_argument("--data-root", default="data_v2")
    ap.add_argument("--pred-dir", default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_rq1(args.out_dir, results_dir=args.results_dir)
    plot_fig2_rq3(args.out_dir)
    plot_fig3_networkx_overlay(args.out_dir, data_root=args.data_root, pred_dir=args.pred_dir)
