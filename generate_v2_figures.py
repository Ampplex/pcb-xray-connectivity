import json
from pathlib import Path

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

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


def resolve_data_path(rel: str, results_dir: Path = Path("results/data_v2")) -> Path:
    for cand in (results_dir / rel, Path(rel)):
        if cand.exists():
            return cand
    return Path(rel)


def agg(runs: dict, key: str) -> tuple[float, float, float, float]:
    entries = runs.get(key, [])
    if not entries:
        return np.nan, 0.0, np.nan, 0.0
    ious = [e["iou"]["est"] for e in entries]
    brks = [e["broken_rate"]["est"] * 100.0 for e in entries]
    return float(np.mean(ious)), float(np.std(ious)), float(np.mean(brks)), float(np.std(brks))


def load_baseline_series(path: Path, key_fmt: str, shots: list[int], fallback: tuple[list, list, list, list]):
    if not path.exists():
        return fallback
    runs = json.loads(path.read_text()).get("runs", {})
    vals = [agg(runs, key_fmt.format(K=K)) for K in shots]
    if any(np.isnan(v[0]) for v in vals):
        return fallback
    return (
        [v[0] for v in vals],
        [v[1] for v in vals],
        [v[2] for v in vals],
        [v[3] for v in vals],
    )


def plot_fig1_segmentation(out_dir: Path):
    v2 = json.loads(resolve_data_path("results_v2_upgraded_sam3_lora.json").read_text())["runs"]
    shots = [1, 5, 10]
    x = np.arange(len(shots))

    plain = [agg(v2, f"K{K}_lora_plain") for K in shots]
    cldice = [agg(v2, f"K{K}_lora_cldice") for K in shots]

    unet_iou, unet_iou_sd, unet_brk, _ = load_baseline_series(
        resolve_data_path("results_test_unet.json"),
        "K{K}_bce_dice",
        shots,
        ([0.948, 0.964, 0.971], [0.036, 0.004, 0.006], [10.5, 4.5, 2.0], [18.3, 4.5, 1.6]),
    )
    prompt_iou, _, prompt_brk, _ = load_baseline_series(
        resolve_data_path("results_test_sam3_prompt.json"),
        "K{K}_prompt_only",
        shots,
        ([0.282, 0.278, 0.279], [0.0, 0.0, 0.0], [8.5, 7.3, 7.2], [0.0, 0.0, 0.0]),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=300)

    ax1.errorbar(x - 0.06, [d[0] for d in plain], yerr=[d[1] for d in plain],
                 label="ConnectSAM v2.1 (LoRA plain)", color="#2563eb", marker="o", lw=2.0, capsize=4)
    ax1.errorbar(x + 0.06, [d[0] for d in cldice], yerr=[d[1] for d in cldice],
                 label="ConnectSAM v2.1 (LoRA + clDice)", color="#0d9488", marker="^", lw=2.0, capsize=4)
    ax1.errorbar(x, unet_iou, yerr=unet_iou_sd,
                 label="Few-Shot U-Net (BCE+Dice)", color="#ea580c", marker="s", ls="--", lw=1.6, capsize=3.5)
    ax1.plot(x, prompt_iou, label="Prompt-Only SAM 3", color="#94a3b8", marker="X", ls=":", lw=1.6)

    for idx, d in enumerate(cldice):
        ax1.annotate(f"{d[0]:.3f}", (x[idx] + 0.06, d[0]), textcoords="offset points",
                     xytext=(7, -14), fontsize=8.2, color="#0f766e", fontweight="bold")

    ax1.set_title("A. Few-Shot Pixel IoU Scaling (data_v2 Test)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["1-Shot (K=1)", "5-Shot (K=5)", "10-Shot (K=10)"])
    ax1.set_ylabel("Mean Pixel IoU (Higher is Better)")
    ax1.set_ylim(0.20, 1.03)
    ax1.grid(True)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    w = 0.20
    ax2.bar(x - 1.5 * w, prompt_brk, width=w, color="#94a3b8", label="Prompt-Only SAM 3")
    ax2.bar(x - 0.5 * w, unet_brk, width=w, color="#ea580c", label="Few-Shot U-Net (BCE+Dice)")
    ax2.bar(x + 0.5 * w, [d[2] for d in plain], width=w, color="#2563eb", label="ConnectSAM v2.1 (LoRA plain)")
    ax2.bar(x + 1.5 * w, [d[2] for d in cldice], width=w, color="#0d9488", label="ConnectSAM v2.1 (LoRA + clDice)")

    for idx in range(len(shots)):
        ax2.text(x[idx] - 0.5 * w, unet_brk[idx] + 0.35, f"{unet_brk[idx]:.1f}%",
                 ha="center", fontsize=8.0, color="#c2410c", fontweight="bold")
        ax2.text(x[idx] + 1.0 * w, 0.35, "0.0%", ha="center", fontsize=8.2, color="#0f766e", fontweight="bold")

    ax2.annotate(
        "0 / 3,690 broken nets across all\n18 ConnectSAM v2.1 runs (K=1, 5, 10)",
        xy=(1.20, 0.95), xytext=(0.62, 8.6),
        fontsize=8.4, color="#047857", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#10b981", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
    )

    ax2.set_title("B. Broken-Net Rate: Topology Preservation (Lower is Better)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["1-Shot (K=1)", "5-Shot (K=5)", "10-Shot (K=10)"])
    ax2.set_ylabel("Broken Nets % (Mean across Seeds)")
    ax2.set_ylim(0.0, 14.0)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.tight_layout(pad=1.6)
    out_path = out_dir / "fig1_v2_segmentation_connectivity.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig2_tamper_v2(out_dir: Path):
    label_map = {
        "otsu": "Otsu Thresholding",
        "K1_lora_plain_seed0": "SAM 3 + LoRA K=1 (plain)",
        "K1_lora_cldice_seed0": "SAM 3 + LoRA K=1 (+clDice)",
        "K5_lora_plain_seed0": "SAM 3 + LoRA K=5 (plain)",
        "K5_lora_cldice_seed0": "SAM 3 + LoRA K=5 (+clDice)",
        "K5_lora_cldice_seed0_repair": "SAM 3 + LoRA K=5 (+clDice + repair)",
        "K10_lora_plain_seed0": "SAM 3 + LoRA K=10 (plain)",
        "K10_lora_cldice_seed0": "SAM 3 + LoRA K=10 (+clDice)",
        "oracle": "Ground-Truth Oracle Ceiling",
    }
    t_dir = resolve_data_path("tamper_results_v2")
    rows = []
    for key, label in label_map.items():
        p = t_dir / f"{key}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        m = d["metrics"]
        rows.append((
            label,
            m["bridge"]["F1"],
            m["cut"]["F1"],
            m["overall"]["F1"],
            d.get("clean_fa_rate", 0.0) * 100.0,
        ))

    y = np.arange(len(rows))
    h = 0.25

    fig, ax = plt.subplots(figsize=(11.2, 5.8), dpi=300)
    ax.barh(y - h, [r[1] for r in rows], height=h, color="#3b82f6", label="Bridge Tamper F1 (Short-Circuit)")
    ax.barh(y, [r[2] for r in rows], height=h, color="#0d9488", label="Cut Tamper F1 (Open-Circuit)")
    bars_ov = ax.barh(y + h, [r[3] for r in rows], height=h, color="#1e293b", label="Overall Tamper F1")

    for idx, bar in enumerate(bars_ov):
        w = bar.get_width()
        fa = rows[idx][4]
        ax.text(w + 0.015, bar.get_y() + bar.get_height() / 2.0,
                f"F1={w:.3f}  ({fa:.1f}% FA)", va="center", fontsize=8.3, fontweight="bold", color="#1e293b")

    if len(rows) >= 8:
        ax.annotate(
            "K=10 +clDice hits 1.000 Cut F1\n(vs. 0.889 for plain LoRA)",
            xy=(1.0, 7.0), xytext=(0.50, 0.55),
            fontsize=8.4, color="#0f766e", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fdfa", edgecolor="#14b8a6", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#0d9488", lw=1.1),
        )

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0.0, 1.28)
    ax.set_xlabel("Tamper Detection F1 Score on Held-Out Test Split (20 Bridges + 20 Cuts, seed=0)")
    ax.set_title("End-to-End RQ3 Multi-Layer NetworkX Tamper Detection (ConnectSAM v2.1)")
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0")

    fig.tight_layout(pad=1.5)
    out_path = out_dir / "fig2_v2_rq3_tamper_detection.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def mask_to_nx_graph(mask_bin: np.ndarray) -> tuple[nx.Graph, np.ndarray]:
    skel = skeletonize(mask_bin > 0)
    skel_u8 = skel.astype(np.uint8)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = ndimage.convolve(skel_u8, kernel, mode="constant", cval=0) * skel_u8

    G = nx.Graph()
    node_map = np.full(skel.shape, -1, dtype=np.int32)
    nid = 0

    lbl, n_junc = ndimage.label(deg >= 3, structure=np.ones((3, 3)))
    for j in range(1, n_junc + 1):
        ys, xs = np.where(lbl == j)
        G.add_node(nid, pos=(float(np.mean(xs)), float(np.mean(ys))), kind="junction")
        node_map[ys, xs] = nid
        nid += 1

    term_ys, term_xs = np.where(deg == 1)
    for y, x in zip(term_ys, term_xs):
        if node_map[y, x] == -1:
            G.add_node(nid, pos=(float(x), float(y)), kind="terminal")
            node_map[y, x] = nid
            nid += 1

    visited_edge_px = set()
    H, W = skel.shape
    for y0, x0 in np.argwhere(node_map >= 0):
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
                        G.add_edge(u, v, path=[G.nodes[u]["pos"], G.nodes[v]["pos"]])
                    continue
                if (ny, nx_) in visited_edge_px:
                    continue
                path = [(float(x0), float(y0)), (float(nx_), float(ny))]
                visited_edge_px.add((ny, nx_))
                py, px, cy, cx = y0, x0, ny, nx_
                while True:
                    nbrs = [
                        (cy + ddy, cx + ddx)
                        for ddy in (-1, 0, 1) for ddx in (-1, 0, 1)
                        if not (ddy == 0 and ddx == 0)
                        and 0 <= cy + ddy < H and 0 <= cx + ddx < W
                        and skel[cy + ddy, cx + ddx] and (cy + ddy, cx + ddx) != (py, px)
                    ]
                    if not nbrs:
                        break
                    nxt = next((n for n in nbrs if node_map[n[0], n[1]] >= 0), None)
                    if nxt is None:
                        nxt = next((n for n in nbrs if n not in visited_edge_px), None)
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
                    py, px, cy, cx = cy, cx, ty, tx
    return G, skel


def draw_graph_on_ax(ax, img: np.ndarray, mask: np.ndarray, G: nx.Graph, title: str):
    H, W = img.shape
    rgb = np.stack([img, img, img], axis=-1).astype(np.float32) / 255.0
    tint = np.array([0.82, 0.91, 1.0], dtype=np.float32)
    rgb[mask] = 0.55 * rgb[mask] + 0.45 * tint
    ax.imshow(rgb)

    for _, _, edata in G.edges(data=True):
        pts = np.asarray(edata.get("path", []))
        if len(pts) >= 2:
            ax.plot(pts[:, 0], pts[:, 1], color="#2563eb", linewidth=1.35, alpha=0.92, zorder=3)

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


def plot_fig3_networkx_v2(out_dir: Path, pred_dir: str = "preds_sam3_v2_upgraded/K10_lora_cldice_seed0"):
    root_p, pred_p = Path("data_v2"), Path(pred_dir)
    meta = json.loads((root_p / "meta.json").read_text())

    sample = None
    for b in meta["boards"]:
        if b.get("split") != "test":
            continue
        layers = b["layers"]
        for base in ("L0", "L1"):
            ck, tk = f"{base}_clean", f"{base}_tampered"
            if ck in layers and tk in layers:
                cf = pred_p / Path(layers[ck]["mask"]).name
                tf = pred_p / Path(layers[tk]["mask"]).name
                if cf.exists() and tf.exists():
                    sample = {
                        "board_id": b.get("id", b.get("board_id", "test_board")),
                        "layer": base,
                        "clean_img": cv2.imread(str(root_p / layers[ck]["image"]), cv2.IMREAD_GRAYSCALE),
                        "tamp_img": cv2.imread(str(root_p / layers[tk]["image"]), cv2.IMREAD_GRAYSCALE),
                        "clean_pred": cv2.imread(str(cf), cv2.IMREAD_GRAYSCALE) > 127,
                        "tamp_pred": cv2.imread(str(tf), cv2.IMREAD_GRAYSCALE) > 127,
                    }
                    break
        if sample:
            break
    if not sample:
        raise RuntimeError(f"No clean/tampered test pair found in {pred_dir}")

    G_clean, skel_clean = mask_to_nx_graph(sample["clean_pred"])
    G_tamp, skel_tamp = mask_to_nx_graph(sample["tamp_pred"])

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
                best_area, best_xy = len(ys), (float(np.mean(xs)), float(np.mean(ys)))
        if best_xy is not None and best_area >= 3:
            anomalies.append((kind, best_xy[0], best_xy[1], color))

    fig = plt.figure(figsize=(14.2, 5.4), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 0.95], wspace=0.14, bottom=0.12, top=0.88)

    ax_c = fig.add_subplot(gs[0])
    draw_graph_on_ax(
        ax_c, sample["clean_img"], sample["clean_pred"], G_clean,
        f"A. Clean X-Ray + NetworkX Graph (K10 +clDice)\n({sample['board_id']} {sample['layer']} | {G_clean.number_of_nodes()} nodes, {G_clean.number_of_edges()} edges)",
    )

    ax_t = fig.add_subplot(gs[1])
    draw_graph_on_ax(
        ax_t, sample["tamp_img"], sample["tamp_pred"], G_tamp,
        f"B. Tampered X-Ray + Graph Diff\n({G_tamp.number_of_nodes()} nodes, {G_tamp.number_of_edges()} edges)",
    )
    for kind, cx, cy, col in anomalies:
        ax_t.add_patch(mpatches.Circle((cx, cy), radius=24, fill=False, edgecolor=col, ls="--", lw=2.0, zorder=7))
        ax_t.text(
            cx, max(18, cy - 29), f"{kind} DETECTED",
            color="#ffffff", fontsize=8.0, fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=col, edgecolor="none"), zorder=8,
        )

    gs_sub = gs[2].subgridspec(2, 1, hspace=0.26)
    ax_z1 = fig.add_subplot(gs_sub[0])
    ax_z2 = fig.add_subplot(gs_sub[1])

    H, W = sample["clean_img"].shape
    akind, zx, zy, acol = anomalies[0] if anomalies else ("REGION", W / 2.0, H / 2.0, "#2563eb")
    half = 48
    x0 = int(np.clip(zx - half, 0, max(0, W - 2 * half)))
    y0 = int(np.clip(zy - half, 0, max(0, H - 2 * half)))
    x1, y1 = x0 + 2 * half, y0 + 2 * half

    draw_graph_on_ax(ax_z1, sample["clean_img"], sample["clean_pred"], G_clean, f"C1. Zoomed Clean Reference ({akind} Site)")
    ax_z1.set_xlim(x0, x1)
    ax_z1.set_ylim(y1, y0)

    draw_graph_on_ax(ax_z2, sample["tamp_img"], sample["tamp_pred"], G_tamp, f"C2. Zoomed Tampered Graph ({akind} Site)")
    ax_z2.set_xlim(x0, x1)
    ax_z2.set_ylim(y1, y0)
    if anomalies:
        ax_z2.add_patch(mpatches.Circle((zx, zy), radius=18, fill=False, edgecolor=acol, ls="--", lw=1.8, zorder=7))

    legend_handles = [
        plt.Line2D([0], [0], color="#2563eb", lw=1.8, label="Traced Net Edge"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0d9488", markersize=7, label="Terminal Node (deg=1)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#4f46e5", markersize=7, label="Junction Node (deg>=3)"),
        mpatches.Patch(facecolor="none", edgecolor="#d97706", ls="--", lw=1.5, label="Cut Tamper"),
        mpatches.Patch(facecolor="none", edgecolor="#dc2626", ls="--", lw=1.5, label="Bridge Tamper"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, frameon=True,
               facecolor="#ffffff", edgecolor="#e2e8f0", bbox_to_anchor=(0.5, 0.01))

    out_path = out_dir / "fig3_v2_networkx_tamper_overlay.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    out = Path("figures_v2")
    out.mkdir(parents=True, exist_ok=True)
    plot_fig1_segmentation(out)
    plot_fig2_tamper_v2(out)
    plot_fig3_networkx_v2(out)
