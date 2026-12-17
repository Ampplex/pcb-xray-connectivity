"""
graph_tamper_pipeline.py (v2) - Component-Aware Multi-Layer NetworkX Graph & Selective Tamper Detector:
  - Supports binary masks (data_v2) and multi-class masks (SegPCBX: 1=trace, 2=pad, 3=via, 4=plane)
  - Anchors NetworkX nodes at via/pad centroids, cross-layer vias, trace junctions, and endpoints
  - Selective net-split / net-merge + endpoint-aware diffing (avoids blind morphological closing)
  - Optional --repair flag retained strictly for ablation comparison
  - Calibrates (match_radius, min_edge_len) on clean val boards and saves metrics via --out
"""
import argparse
import json
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def apply_morph_repair(obs_raw: np.ndarray, morph_k: np.ndarray) -> np.ndarray:
    """Close small foreground gaps while preserving multi-class IDs (1=trace, 2=pad, 3=via)."""
    closed = cv2.morphologyEx((obs_raw > 0).astype(np.uint8) * 255, cv2.MORPH_CLOSE, morph_k)
    max_val = int(obs_raw.max()) if obs_raw.size else 0
    if max_val <= 10 and np.any((obs_raw == 2) | (obs_raw == 3)):
        out = obs_raw.copy()
        out[(closed > 0) & (obs_raw == 0)] = 1  # fill closed gaps as trace
        return out
    return closed


# =====================================================================
# 1. Mask Helpers & Speck Filtering
# =====================================================================
def is_multiclass_mask(mask: np.ndarray) -> bool:
    vals = np.unique(mask)
    return bool(np.any((vals > 0) & (vals < 10)))


def remove_small_specks(bin_mask: np.ndarray, min_px: int = 15) -> np.ndarray:
    if not bin_mask.any():
        return bin_mask
    lbl, n = ndimage.label(bin_mask, structure=np.ones((3, 3), dtype=np.uint8))
    if n == 0:
        return bin_mask
    counts = np.bincount(lbl.ravel())
    keep = counts >= min_px
    keep[0] = False
    return keep[lbl]


def safe_edt(mask_bin: np.ndarray) -> np.ndarray:
    if not mask_bin.any():
        return np.full(mask_bin.shape, 1e6, dtype=np.float32)
    return ndimage.distance_transform_edt(~mask_bin).astype(np.float32)


def get_pred_mask(
    root_p: Path,
    layer_info: dict,
    pred_mode: str,
    pred_dir: Path | None,
) -> np.ndarray:
    if pred_mode == "oracle":
        return cv2.imread(str(root_p / layer_info["mask"]), cv2.IMREAD_GRAYSCALE)
    if pred_mode == "otsu":
        img = cv2.imread(str(root_p / layer_info["image"]), cv2.IMREAD_GRAYSCALE)
        _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return th
    if pred_mode == "dir":
        assert pred_dir is not None, "--pred_dir is required for --pred_mode dir"
        p = pred_dir / Path(layer_info["mask"]).name
        if not p.exists():
            raise FileNotFoundError(f"Missing predicted mask: {p}")
        return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    raise ValueError(f"Unsupported pred_mode: {pred_mode}")


# =====================================================================
# 2. Component-Aware NetworkX Circuit Graph Extraction
# =====================================================================
def extract_layer_graph(mask_raw: np.ndarray, layer_name: str, min_speck_px: int = 15) -> dict:
    """
    Build a NetworkX graph for one PCB layer.
    Multi-class masks (SegPCBX): class 1=trace, 2=pad, 3=via, 4=copper plane.
    Binary masks (data_v2): foreground (>0) skeletonized into terminals & junctions.
    """
    multiclass = is_multiclass_mask(mask_raw)
    if multiclass:
        fg_bin = remove_small_specks(mask_raw > 0, min_px=min_speck_px)
        trace_bin = remove_small_specks((mask_raw == 1) | (mask_raw == 2) | (mask_raw == 3), min_px=min_speck_px)
        pad_bin = mask_raw == 2
        via_bin = mask_raw == 3
    else:
        fg_bin = remove_small_specks(mask_raw > 0, min_px=min_speck_px)
        trace_bin = fg_bin
        pad_bin = np.zeros_like(fg_bin, dtype=bool)
        via_bin = np.zeros_like(fg_bin, dtype=bool)

    skel = skeletonize(trace_bin) if trace_bin.any() else np.zeros_like(trace_bin, dtype=bool)
    skel_u8 = skel.astype(np.uint8)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = ndimage.convolve(skel_u8, kernel, mode="constant", cval=0) * skel_u8

    G = nx.Graph()
    nid = 0
    anchors = []

    # 1. Explicit via and pad anchor centroids (SegPCBX multi-class mode)
    anchor_pts: list[tuple[float, float]] = []
    for kind, cmask in (("via", via_bin), ("pad", pad_bin)):
        if not cmask.any():
            continue
        n_obj, _, stats, cents = cv2.connectedComponentsWithStats(cmask.astype(np.uint8), connectivity=8)
        for idx in range(1, n_obj):
            if int(stats[idx, cv2.CC_STAT_AREA]) < 3:
                continue
            cx, cy = float(cents[idx, 0]), float(cents[idx, 1])
            G.add_node((layer_name, nid), pos=(cx, cy), kind=kind, layer=layer_name)
            anchors.append(((layer_name, nid), cx, cy, kind))
            anchor_pts.append((cx, cy))
            nid += 1

    # 2. Junction nodes (deg >= 3)
    junc_u8 = (deg >= 3).astype(np.uint8)
    if junc_u8.any():
        n_junc, _, _, j_cents = cv2.connectedComponentsWithStats(junc_u8, connectivity=8)
        for idx in range(1, n_junc):
            cx, cy = float(j_cents[idx, 0]), float(j_cents[idx, 1])
            G.add_node((layer_name, nid), pos=(cx, cy), kind="junction", layer=layer_name)
            nid += 1

    # 3. Terminal / endpoint nodes (deg == 1)
    term_ys, term_xs = np.where(deg == 1)
    for y, x in zip(term_ys, term_xs):
        fx, fy = float(x), float(y)
        G.add_node((layer_name, nid), pos=(fx, fy), kind="terminal", layer=layer_name)
        anchor_pts.append((fx, fy))
        nid += 1

    endpoint_xy = np.asarray(anchor_pts, dtype=np.float32) if anchor_pts else np.zeros((0, 2), dtype=np.float32)

    # 4. Connect nodes belonging to the same connected copper net (lightweight net-level edges)
    comp_lbl, n_comp = ndimage.label(fg_bin, structure=np.ones((3, 3)))
    nodes_by_comp: dict[int, list] = {}
    for node_id, data in G.nodes(data=True):
        cx, cy = data["pos"]
        yi, xi = int(np.clip(round(cy), 0, fg_bin.shape[0] - 1)), int(np.clip(round(cx), 0, fg_bin.shape[1] - 1))
        cid = int(comp_lbl[yi, xi])
        if cid > 0:
            nodes_by_comp.setdefault(cid, []).append(node_id)

    for cid, nlist in nodes_by_comp.items():
        if len(nlist) < 2:
            continue
        # Connect sequentially by x+y order to form a spanning net representation without O(N^2) blowup
        nlist_sorted = sorted(nlist, key=lambda n: (G.nodes[n]["pos"][0], G.nodes[n]["pos"][1]))
        for u, v in zip(nlist_sorted[:-1], nlist_sorted[1:]):
            p1, p2 = G.nodes[u]["pos"], G.nodes[v]["pos"]
            G.add_edge(u, v, length=float(np.hypot(p1[0] - p2[0], p1[1] - p2[1])), layer=layer_name, net_id=cid)

    return {
        "graph": G,
        "fg_bin": fg_bin,
        "skel": skel,
        "comp_lbl": comp_lbl,
        "comp_slices": ndimage.find_objects(comp_lbl),
        "n_comp": int(n_comp),
        "multiclass": multiclass,
        "anchors": anchors,
        "endpoint_xy": endpoint_xy,
        "edt": safe_edt(fg_bin),
    }


def merge_multilayer_graph(layer_structs: dict[str, dict], via_tol: float = 6.0) -> nx.Graph:
    """Combine per-layer graphs and link co-located via/terminal anchors across adjacent layers."""
    G_all = nx.Graph()
    for lname, st in layer_structs.items():
        G_all = nx.compose(G_all, st["graph"])

    layer_names = sorted(layer_structs.keys())
    for i in range(len(layer_names) - 1):
        a_nodes = layer_structs[layer_names[i]]["anchors"]
        b_nodes = layer_structs[layer_names[i + 1]]["anchors"]
        for na, xa, ya, ka in a_nodes:
            if ka != "via":
                continue
            for nb, xb, yb, kb in b_nodes:
                if kb == "via" and np.hypot(xa - xb, ya - yb) <= via_tol:
                    G_all.add_edge(na, nb, kind="inter_layer_via", length=0.0)
    return G_all


# =====================================================================
# 3. Selective Endpoint & Net-Aware Tamper Detection
# =====================================================================
def _endpoints_within(obs_struct: dict, xy: tuple[float, float], radius: float) -> bool:
    ep = obs_struct.get("endpoint_xy")
    if ep is None or len(ep) == 0:
        return False
    d2 = (ep[:, 0] - xy[0]) ** 2 + (ep[:, 1] - xy[1]) ** 2
    return bool(np.any(d2 <= radius * radius))


def detect_layer_tampers(
    ref_raw: np.ndarray,
    obs_raw: np.ndarray,
    layer_name: str,
    match_radius: float = 6.0,
    min_edge_len: float = 8.0,
    repair: bool = False,
    min_speck_px: int = 15,
    ref_struct: dict | None = None,
    obs_struct: dict | None = None,
) -> tuple[list[dict], dict]:
    """
    Compare observed predicted mask against golden reference mask using:
      1) Net-split / net-merge topological checks (immune to trace-width jitter)
      2) Selective unmatched-endpoint branch checks (replaces blind gap closing)
    """
    if obs_struct is None:
        if repair:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            obs_proc = apply_morph_repair(obs_raw, k)
        else:
            obs_proc = obs_raw
        obs = extract_layer_graph(obs_proc, layer_name, min_speck_px=min_speck_px)
    else:
        obs = obs_struct

    ref = ref_struct if ref_struct is not None else extract_layer_graph(ref_raw, layer_name, min_speck_px=min_speck_px)

    ref_bin, obs_bin = ref["fg_bin"], obs["fg_bin"]
    ref_lbl, obs_lbl = ref["comp_lbl"], obs["comp_lbl"]
    ref_slices, obs_slices = ref["comp_slices"], obs["comp_slices"]
    skel_ref, skel_obs = ref["skel"], obs["skel"]

    detections: list[dict] = []
    used_cut_pts: list[tuple[float, float]] = []
    used_bridge_pts: list[tuple[float, float]] = []

    min_frag_px = max(12, int(min_edge_len * 1.5))

    # ------------------------------------------------------------------
    # A. CUT DETECTION (Open-Circuit)
    # ------------------------------------------------------------------
    # A1. Topological net-split: one reference net fragmented into >=2 observed pieces
    obs_dil = obs.get("_dil5")
    for g in range(1, ref["n_comp"] + 1):
        sl = ref_slices[g - 1]
        if sl is None:
            continue
        g_mask = ref_lbl[sl] == g
        overlap_ids, overlap_counts = np.unique(obs_lbl[sl][g_mask], return_counts=True)
        valid_obs = [int(oid) for oid, cnt in zip(overlap_ids, overlap_counts) if oid > 0 and cnt >= min_frag_px]
        if len(valid_obs) < 2:
            continue

        if obs_dil is None:
            obs_dil = ndimage.grey_dilation(obs_lbl, size=(5, 5))
            obs["_dil5"] = obs_dil
        missing_skel = skel_ref[sl] & g_mask & (~obs_bin[sl])
        n_m, mlbl, m_stats, m_cents = cv2.connectedComponentsWithStats(missing_skel.astype(np.uint8), connectivity=8)
        y_off, x_off = sl[0].start, sl[1].start
        min_gap_area = max(3, int(min_edge_len * 0.5))
        for m_id in range(1, n_m):
            if int(m_stats[m_id, cv2.CC_STAT_AREA]) < min_gap_area:
                continue
            ys, xs = np.where(mlbl == m_id)
            touched = set(int(v) for v in np.unique(obs_dil[sl][ys, xs]) if v in valid_obs)
            if len(touched) >= 2:
                cx, cy = float(m_cents[m_id, 0] + x_off), float(m_cents[m_id, 1] + y_off)
                detections.append({"type": "cut", "layer": layer_name, "x": cx, "y": cy, "evidence": "net_split"})
                used_cut_pts.append((cx, cy))

    # A2. Selective severed-branch check: long missing ref skeleton segment with no nearby obs endpoint
    dist_to_obs = obs["edt"]
    severed_skel = skel_ref & (dist_to_obs > max(1.5, match_radius * 0.35))
    n_s, _, s_stats, s_cents = cv2.connectedComponentsWithStats(severed_skel.astype(np.uint8), connectivity=8)
    for s_id in range(1, n_s):
        if int(s_stats[s_id, cv2.CC_STAT_AREA]) < min_edge_len:
            continue
        cx, cy = float(s_cents[s_id, 0]), float(s_cents[s_id, 1])
        if any(np.hypot(cx - ux, cy - uy) <= max(14.0, match_radius * 2.5) for ux, uy in used_cut_pts):
            continue
        if not _endpoints_within(obs, (cx, cy), radius=match_radius * 0.75):
            detections.append({"type": "cut", "layer": layer_name, "x": cx, "y": cy, "evidence": "severed_branch"})
            used_cut_pts.append((cx, cy))

    # ------------------------------------------------------------------
    # B. BRIDGE DETECTION (Short-Circuit)
    # ------------------------------------------------------------------
    # B1. Topological net-merge: one observed component fuses >=2 distinct reference nets
    ref_dil = ref.get("_dil5")
    for c in range(1, obs["n_comp"] + 1):
        sl = obs_slices[c - 1]
        if sl is None:
            continue
        c_mask = obs_lbl[sl] == c
        overlap_ids, overlap_counts = np.unique(ref_lbl[sl][c_mask], return_counts=True)
        valid_ref = [int(rid) for rid, cnt in zip(overlap_ids, overlap_counts) if rid > 0 and cnt >= min_frag_px]
        if len(valid_ref) < 2:
            continue

        if ref_dil is None:
            ref_dil = ndimage.grey_dilation(ref_lbl, size=(5, 5))
            ref["_dil5"] = ref_dil
        extra_skel = skel_obs[sl] & c_mask & (~ref_bin[sl])
        n_e, elbl, e_stats, e_cents = cv2.connectedComponentsWithStats(extra_skel.astype(np.uint8), connectivity=8)
        y_off, x_off = sl[0].start, sl[1].start
        min_bridge_area = max(3, int(min_edge_len * 0.5))
        found_exact = False
        for e_id in range(1, n_e):
            if int(e_stats[e_id, cv2.CC_STAT_AREA]) < min_bridge_area:
                continue
            ys, xs = np.where(elbl == e_id)
            touched = set(int(v) for v in np.unique(ref_dil[sl][ys, xs]) if v in valid_ref)
            if len(touched) >= 2:
                cx, cy = float(e_cents[e_id, 0] + x_off), float(e_cents[e_id, 1] + y_off)
                detections.append({"type": "bridge", "layer": layer_name, "x": cx, "y": cy, "evidence": "net_merge"})
                used_bridge_pts.append((cx, cy))
                found_exact = True

        # Fallback if bridge is very short (<3px skeleton) yet merged two nets
        if not found_exact:
            extra_px = c_mask & (~ref_bin[sl])
            if extra_px.any():
                ys, xs = np.where(extra_px)
                cx, cy = float(np.mean(xs) + x_off), float(np.mean(ys) + y_off)
                detections.append({"type": "bridge", "layer": layer_name, "x": cx, "y": cy, "evidence": "net_merge_short"})
                used_bridge_pts.append((cx, cy))

    # B2. Extra spurious trace / intra-net loop bridge
    dist_to_ref = ref["edt"]
    extra_branch = skel_obs & (dist_to_ref > max(2.0, match_radius * 0.5))
    n_b, _, b_stats, b_cents = cv2.connectedComponentsWithStats(extra_branch.astype(np.uint8), connectivity=8)
    for b_id in range(1, n_b):
        if int(b_stats[b_id, cv2.CC_STAT_AREA]) < min_edge_len:
            continue
        cx, cy = float(b_cents[b_id, 0]), float(b_cents[b_id, 1])
        if any(np.hypot(cx - ux, cy - uy) <= max(14.0, match_radius * 2.5) for ux, uy in used_bridge_pts):
            continue
        detections.append({"type": "bridge", "layer": layer_name, "x": cx, "y": cy, "evidence": "extra_branch"})
        used_bridge_pts.append((cx, cy))

    return detections, obs


# =====================================================================
# 4. Ground-Truth Tampers, Val Calibration & Evaluation
# =====================================================================
def get_gt_tampers_from_masks(clean_gt: np.ndarray, tamp_gt: np.ndarray, layer_name: str) -> list[dict]:
    """Derive exact ground-truth cut/bridge locations directly from (clean_gt, tampered_gt)."""
    c_bin = clean_gt > 0
    t_bin = tamp_gt > 0
    gt_events = []
    for ttype, diff in (("cut", c_bin & (~t_bin)), ("bridge", t_bin & (~c_bin))):
        lbl, n = ndimage.label(diff, structure=np.ones((3, 3)))
        for idx in range(1, n + 1):
            ys, xs = np.where(lbl == idx)
            if len(ys) < 4:
                continue
            gt_events.append({"type": ttype, "layer": layer_name, "x": float(np.mean(xs)), "y": float(np.mean(ys))})
    return gt_events


def layer_prefixes(layers: dict) -> list[str]:
    prefixes = sorted({k.rsplit("_", 1)[0] for k in layers if k.endswith("_clean")})
    return prefixes


def match_detections(preds: list[dict], gts: list[dict], spatial_tol: float = 25.0) -> dict[str, dict[str, int]]:
    stats = {
        "bridge": {"TP": 0, "FP": 0, "FN": 0},
        "cut": {"TP": 0, "FP": 0, "FN": 0},
    }
    for ttype in ("bridge", "cut"):
        p_list = [p for p in preds if p["type"] == ttype]
        g_list = [g for g in gts if g["type"] == ttype]
        pairs = []
        for pi, p in enumerate(p_list):
            for gi, g in enumerate(g_list):
                if p["layer"] != g["layer"]:
                    continue
                d = float(np.hypot(p["x"] - g["x"], p["y"] - g["y"]))
                if d <= spatial_tol:
                    pairs.append((d, pi, gi))
        pairs.sort(key=lambda t: t[0])
        matched_p, matched_g = set(), set()
        for _, pi, gi in pairs:
            if pi not in matched_p and gi not in matched_g:
                matched_p.add(pi)
                matched_g.add(gi)
        stats[ttype]["TP"] += len(matched_p)
        stats[ttype]["FP"] += len(p_list) - len(matched_p)
        stats[ttype]["FN"] += len(g_list) - len(matched_g)
    return stats


def calibrate_on_val(
    root_p: Path,
    val_boards: list[dict],
    pred_mode: str,
    pred_dir: Path | None,
    repair: bool,
) -> dict:
    # Pre-extract clean val reference & observed structures once instead of 12x per layer
    cached_layers = []
    morph_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)) if repair else None
    for b in val_boards:
        for lp in layer_prefixes(b["layers"]):
            ck = f"{lp}_clean"
            ref_raw = cv2.imread(str(root_p / b["layers"][ck]["mask"]), cv2.IMREAD_GRAYSCALE)
            obs_raw = get_pred_mask(root_p, b["layers"][ck], pred_mode, pred_dir)
            obs_proc = (
                apply_morph_repair(obs_raw, morph_k)
                if morph_k is not None
                else obs_raw
            )
            cached_layers.append((
                ref_raw,
                obs_raw,
                lp,
                extract_layer_graph(ref_raw, lp),
                extract_layer_graph(obs_proc, lp),
            ))

    best = None
    for mr in (6.0, 8.0, 10.0):
        for ml in (8.0, 10.0, 12.0, 16.0):
            total_fp = 0
            for ref_raw, obs_raw, lp, ref_s, obs_s in cached_layers:
                dets, _ = detect_layer_tampers(
                    ref_raw, obs_raw, lp, match_radius=mr, min_edge_len=ml, repair=repair,
                    ref_struct=ref_s, obs_struct=obs_s,
                )
                total_fp += len(dets)
            fp_per_board = total_fp / max(1, len(val_boards))
            cand = (fp_per_board, mr, ml)
            if best is None or cand < best:
                best = cand
            if fp_per_board == 0.0:
                return {"match_radius": mr, "min_edge_len": ml, "val_fp_per_board": 0.0}
    return {"match_radius": best[1], "min_edge_len": best[2], "val_fp_per_board": round(best[0], 4)}


def prf1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / max(1, tp + fp) if (tp + fp) > 0 else 1.0
    r = tp / max(1, tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2 * p * r / max(1e-9, p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_v2")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--pred_mode", choices=["oracle", "otsu", "dir"], default="dir")
    ap.add_argument("--pred_dir", default=None)
    ap.add_argument("--repair", action="store_true", help="Legacy ablation: apply morphological closing before graph diff")
    ap.add_argument("--spatial_tol", type=float, default=25.0)
    ap.add_argument("--out", default=None, help="Optional JSON path to save tamper & graph metrics")
    a = ap.parse_args()

    root_p = Path(a.root)
    pred_p = Path(a.pred_dir) if a.pred_dir else None
    meta = json.loads((root_p / "meta.json").read_text())

    val_boards = [b for b in meta["boards"] if b.get("split") == "val"]
    eval_boards = [b for b in meta["boards"] if b.get("split") == a.split]

    cal = calibrate_on_val(root_p, val_boards, a.pred_mode, pred_p, repair=a.repair)
    print(f"Calibrated on {len(val_boards)} val clean boards: {cal}")

    clean_fa_boards = 0
    totals = {"bridge": {"TP": 0, "FP": 0, "FN": 0}, "cut": {"TP": 0, "FP": 0, "FN": 0}}
    graph_nodes, graph_edges, anchor_counts = [], [], []

    for b in eval_boards:
        prefixes = layer_prefixes(b["layers"])
        board_clean_dets = []
        board_tamp_dets = []
        board_gt_tampers = []
        clean_layer_structs = {}

        for lp in prefixes:
            ck, tk = f"{lp}_clean", f"{lp}_tampered"
            ref_raw = cv2.imread(str(root_p / b["layers"][ck]["mask"]), cv2.IMREAD_GRAYSCALE)
            obs_clean = get_pred_mask(root_p, b["layers"][ck], a.pred_mode, pred_p)
            c_dets, c_struct = detect_layer_tampers(
                ref_raw, obs_clean, lp,
                match_radius=cal["match_radius"], min_edge_len=cal["min_edge_len"], repair=a.repair,
            )
            board_clean_dets.extend(c_dets)
            clean_layer_structs[lp] = c_struct

            if tk in b["layers"]:
                tamp_gt = cv2.imread(str(root_p / b["layers"][tk]["mask"]), cv2.IMREAD_GRAYSCALE)
                obs_tamp = get_pred_mask(root_p, b["layers"][tk], a.pred_mode, pred_p)
                t_dets, _ = detect_layer_tampers(
                    ref_raw, obs_tamp, lp,
                    match_radius=cal["match_radius"], min_edge_len=cal["min_edge_len"], repair=a.repair,
                )
                board_tamp_dets.extend(t_dets)
                board_gt_tampers.extend(get_gt_tampers_from_masks(ref_raw, tamp_gt, lp))

        G_board = merge_multilayer_graph(clean_layer_structs)
        graph_nodes.append(G_board.number_of_nodes())
        graph_edges.append(G_board.number_of_edges())
        anchor_counts.append(sum(len(s["anchors"]) for s in clean_layer_structs.values()))

        if len(board_clean_dets) > 0:
            clean_fa_boards += 1

        if board_gt_tampers:
            b_stats = match_detections(board_tamp_dets, board_gt_tampers, spatial_tol=a.spatial_tol)
            for ttype in ("bridge", "cut"):
                for k in ("TP", "FP", "FN"):
                    totals[ttype][k] += b_stats[ttype][k]

    n_eval = max(1, len(eval_boards))
    fa_rate = clean_fa_boards / n_eval
    print(f"\n=== Tamper Detection ({a.root} | split={a.split} | mode={a.pred_mode} | repair={a.repair}) ===")
    print(
        f"Multi-layer NetworkX graph avg: {np.mean(graph_nodes):.1f} nodes, "
        f"{np.mean(graph_edges):.1f} edges, {np.mean(anchor_counts):.1f} pad/via anchors"
    )
    print(f"Clean-board false-alarm rate: {clean_fa_boards}/{len(eval_boards)} ({100*fa_rate:.1f}%)")

    summary = {
        "config": vars(a),
        "calibration": cal,
        "graph_stats": {
            "avg_nodes": float(np.mean(graph_nodes)),
            "avg_edges": float(np.mean(graph_edges)),
            "avg_pad_via_anchors": float(np.mean(anchor_counts)),
        },
        "clean_fa_boards": clean_fa_boards,
        "clean_boards_total": len(eval_boards),
        "clean_fa_rate": fa_rate,
        "metrics": {},
    }

    ov_tp = ov_fp = ov_fn = 0
    for ttype in ("bridge", "cut"):
        tp, fp, fn = totals[ttype]["TP"], totals[ttype]["FP"], totals[ttype]["FN"]
        ov_tp += tp
        ov_fp += fp
        ov_fn += fn
        p, r, f1 = prf1(tp, fp, fn)
        summary["metrics"][ttype] = {"TP": tp, "FP": fp, "FN": fn, "P": p, "R": r, "F1": f1}
        print(f"  {ttype:12s}: TP={tp:3d} FP={fp:3d} FN={fn:3d} | P={p:.3f} R={r:.3f} F1={f1:.3f}")

    p, r, f1 = prf1(ov_tp, ov_fp, ov_fn)
    summary["metrics"]["overall"] = {"TP": ov_tp, "FP": ov_fp, "FN": ov_fn, "P": p, "R": r, "F1": f1}
    print(f"  {'OVERALL':12s}: TP={ov_tp:3d} FP={ov_fp:3d} FN={ov_fn:3d} | P={p:.3f} R={r:.3f} F1={f1:.3f}")

    if a.out:
        Path(a.out).write_text(json.dumps(summary, indent=2))
        print(f"Saved tamper summary to {a.out}")


if __name__ == "__main__":
    main()
