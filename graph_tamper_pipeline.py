"""
graph_tamper_pipeline.py - Topology repair, multi-layer NetworkX graph extraction,
clean-vs-clean threshold calibration, and tamper detection benchmark (RQ3).

Works on both synthetic data_v2 and converted data_segpcbx without code changes.

Usage:
  python3 graph_tamper_pipeline.py --root data_v2 --split test --pred_mode oracle
  python3 graph_tamper_pipeline.py --root data_v2 --split test --pred_mode otsu
  python3 graph_tamper_pipeline.py --root data_v2 --split test --pred_mode otsu --repair
"""
import argparse
import json
import math
from pathlib import Path
import cv2
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize


# =====================================================================
# 1. Noise Filtering & Skeleton Repair
# =====================================================================
def filter_small_components(mask_uint8: np.ndarray, min_area: int = 15) -> np.ndarray:
    """Remove isolated foreground specks smaller than `min_area` pixels."""
    cu = (mask_uint8 > 0).astype(np.uint8)
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(cu, connectivity=8)
    if n_cc <= 1:
        return np.zeros_like(mask_uint8)
    keep = np.zeros(n_cc, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[lab], mask_uint8, 0).astype(np.uint8)


def _skeleton_neighbors(skel: np.ndarray) -> tuple[np.ndarray, dict[tuple[int, int], list[tuple[int, int]]]]:
    ys, xs = np.where(skel > 0)
    pts = set(zip(ys.tolist(), xs.tolist()))
    adj = {}
    for y, x in pts:
        nbrs = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                q = (y + dy, x + dx)
                if q in pts:
                    nbrs.append(q)
        adj[(y, x)] = nbrs
    return np.column_stack([ys, xs]) if len(ys) else np.zeros((0, 2), int), adj


def _trace_branch(start: tuple[int, int], adj: dict, max_steps: int = 12) -> list[tuple[int, int]]:
    """Walk from a degree-1 endpoint along degree-2 pixels up to `max_steps`."""
    path = [start]
    prev = None
    cur = start
    for _ in range(max_steps):
        nbrs = [n for n in adj.get(cur, ()) if n != prev]
        if len(nbrs) != 1:
            break
        prev, cur = cur, nbrs[0]
        path.append(cur)
        if len(adj.get(cur, ())) != 2:
            break
    return path


def repair_mask(
    mask_uint8: np.ndarray,
    max_spur_len: int = 6,
    max_gap_px: float = 12.0,
    max_angle_deg: float = 30.0,
    bridge_thickness: int = 3,
    min_comp_area: int = 15,
) -> np.ndarray:
    """
    Clean topological artifacts on predicted masks:
      0. Remove tiny background speckles (< min_comp_area px).
      1. Prune short dead-end skeleton spurs not anchored inside a pad/via.
      2. Bridge collinear gaps between free trace endpoints pointing at each other.
    Supports both multi-class {0,1,2,3} and binary {0,255} masks.
    """
    repaired = filter_small_components(mask_uint8, min_area=min_comp_area)
    trace_val = 255 if int(repaired.max()) == 255 else 1

    cu = (repaired > 0).astype(np.uint8)
    terminals = ((repaired == 2) | (repaired == 3)).astype(np.uint8)
    term_dil = cv2.dilate(terminals, np.ones((5, 5), np.uint8))

    skel = skeletonize(cu > 0).astype(np.uint8)
    _, adj = _skeleton_neighbors(skel)

    # 1. Prune short dead-end spurs not anchored on a pad/via
    endpoints = [p for p, nbrs in adj.items() if len(nbrs) == 1]
    to_remove = set()
    for ep in endpoints:
        if term_dil[ep[0], ep[1]] > 0:
            continue
        branch = _trace_branch(ep, adj, max_steps=max_spur_len + 1)
        if len(branch) <= max_spur_len and len(adj.get(branch[-1], ())) >= 3:
            to_remove.update(branch[:-1])

    for y, x in to_remove:
        skel[y, x] = 0

    # 2. Collinear gap bridging between remaining free endpoints
    _, adj = _skeleton_neighbors(skel)
    free_eps = []
    for ep, nbrs in adj.items():
        if len(nbrs) != 1 or term_dil[ep[0], ep[1]] > 0:
            continue
        branch = _trace_branch(ep, adj, max_steps=5)
        if len(branch) < 2:
            continue
        dy = float(branch[0][0] - branch[-1][0])
        dx = float(branch[0][1] - branch[-1][1])
        norm = math.hypot(dy, dx)
        if norm > 1e-6:
            free_eps.append((ep, (dy / norm, dx / norm)))

    cos_thresh = math.cos(math.radians(max_angle_deg))
    used = set()
    for i in range(len(free_eps)):
        if i in used:
            continue
        (y1, x1), (vy1, vx1) = free_eps[i]
        best_j = None
        best_dist = max_gap_px + 1.0
        for j in range(i + 1, len(free_eps)):
            if j in used:
                continue
            (y2, x2), (vy2, vx2) = free_eps[j]
            dy, dx = float(y2 - y1), float(x2 - x1)
            dist = math.hypot(dy, dx)
            if dist < 1.5 or dist > max_gap_px:
                continue
            uy, ux = dy / dist, dx / dist
            align1 = vy1 * uy + vx1 * ux
            align2 = -(vy2 * uy + vx2 * ux)
            if align1 >= cos_thresh and align2 >= cos_thresh and dist < best_dist:
                best_dist = dist
                best_j = j
        if best_j is not None:
            (y2, x2), _ = free_eps[best_j]
            cv2.line(repaired, (x1, y1), (x2, y2), trace_val, thickness=bridge_thickness)
            used.add(i)
            used.add(best_j)

    return repaired


# =====================================================================
# 2. Multi-Layer Connectivity Graph Construction
# =====================================================================
def _cap_points(pts_xy: list[tuple[float, float]], max_pts: int = 16) -> list[tuple[float, float]]:
    """Deterministically keep up to `max_pts` well-spaced extreme points via farthest-point sampling."""
    if len(pts_xy) <= max_pts:
        return pts_xy
    arr = np.asarray(pts_xy, dtype=np.float32)
    # Start from the lexicographically smallest point (deterministic)
    start_idx = int(np.lexsort((arr[:, 1], arr[:, 0]))[0])
    chosen = [start_idx]
    min_d2 = np.sum((arr - arr[start_idx]) ** 2, axis=1)
    for _ in range(max_pts - 1):
        nxt = int(np.argmax(min_d2))
        chosen.append(nxt)
        d2 = np.sum((arr - arr[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return [pts_xy[i] for i in chosen]


def build_multilayer_graph(
    layer_masks: dict[int, np.ndarray],
    via_link_radius: float = 10.0,
    min_node_area: int = 8,
    min_comp_area: int = 15,
    max_nodes_per_comp: int = 16,
) -> nx.Graph:
    """
    Convert {layer_idx: mask_uint8} into a sparse multi-layer NetworkX connectivity graph.
    Also caches per-component copper pixel coordinates for exact cut/bridge localization.
    """
    G = nx.Graph()
    G.graph["comp_pixels"] = {}  # (layer, comp_id) -> (N, 2) float32 [x, y]
    G.graph["layer_cu"] = {}     # layer -> uint8 binary mask
    via_nodes_by_layer: dict[int, list[tuple[str, float, float]]] = {}

    for l in sorted(layer_masks):
        m = filter_small_components(layer_masks[l], min_area=min_comp_area)
        cu = (m > 0).astype(np.uint8)
        G.graph["layer_cu"][l] = cu
        n_cu, cu_lab = cv2.connectedComponents(cu, connectivity=8)

        for cid in range(1, n_cu):
            ys, xs = np.where(cu_lab == cid)
            if len(xs) > 0:
                G.graph["comp_pixels"][(l, cid)] = np.column_stack([xs, ys]).astype(np.float32)

        has_semantic_nodes = bool(((m == 2) | (m == 3)).any())
        via_nodes_by_layer[l] = []
        comp_nodes: dict[int, list[tuple[str, float, float]]] = {}

        if has_semantic_nodes:
            for ntype, cid_cls in (("pad", 2), ("via", 3)):
                binary = (m == cid_cls).astype(np.uint8)
                n_cc, lab, stats, cents = cv2.connectedComponentsWithStats(binary, connectivity=8)
                for idx in range(1, n_cc):
                    area = int(stats[idx, cv2.CC_STAT_AREA])
                    if area < min_node_area:
                        continue
                    cx, cy = float(cents[idx, 0]), float(cents[idx, 1])
                    ix = int(np.clip(round(cx), 0, cu.shape[1] - 1))
                    iy = int(np.clip(round(cy), 0, cu.shape[0] - 1))
                    comp_id = int(cu_lab[iy, ix])
                    if comp_id == 0:
                        nmask = cv2.dilate((lab == idx).astype(np.uint8), np.ones((5, 5), np.uint8))
                        nz = cu_lab[nmask > 0]
                        nz = nz[nz > 0]
                        if len(nz) == 0:
                            continue
                        comp_id = int(nz[0])

                    nid = f"L{l}_{ntype}_{idx}"
                    G.add_node(nid, layer=l, comp_id=comp_id, node_type=ntype, x=cx, y=cy, area=area)
                    comp_nodes.setdefault(comp_id, []).append((nid, cx, cy))
                    if ntype == "via":
                        via_nodes_by_layer[l].append((nid, cx, cy))

            # Also anchor free trace endpoints so open-ended traces can be checked for cuts
            term_dil = cv2.dilate(((m == 2) | (m == 3)).astype(np.uint8), np.ones((7, 7), np.uint8))
            skel = skeletonize(cu > 0).astype(np.uint8)
            _, adj = _skeleton_neighbors(skel)
            ep_by_comp: dict[int, list[tuple[float, float]]] = {}
            for (py, px), nbrs in adj.items():
                if len(nbrs) == 1 and term_dil[py, px] == 0:
                    c_id = int(cu_lab[py, px])
                    if c_id > 0:
                        ep_by_comp.setdefault(c_id, []).append((float(px), float(py)))
            ep_counter = 0
            for c_id, pts in ep_by_comp.items():
                for px, py in _cap_points(pts, max_pts=max_nodes_per_comp):
                    ep_counter += 1
                    nid = f"L{l}_endpoint_{ep_counter}"
                    G.add_node(nid, layer=l, comp_id=c_id, node_type="endpoint", x=px, y=py, area=1)
                    comp_nodes.setdefault(c_id, []).append((nid, px, py))
        else:
            # Binary mask mode (e.g. data_v2 or Otsu): extract capped skeleton endpoints per component
            skel = skeletonize(cu > 0).astype(np.uint8)
            _, adj = _skeleton_neighbors(skel)
            ep_by_comp: dict[int, list[tuple[float, float]]] = {}
            any_skel_by_comp: dict[int, list[tuple[float, float]]] = {}
            for (py, px), nbrs in adj.items():
                c_id = int(cu_lab[py, px])
                if c_id == 0:
                    continue
                any_skel_by_comp.setdefault(c_id, []).append((float(px), float(py)))
                if len(nbrs) == 1:
                    ep_by_comp.setdefault(c_id, []).append((float(px), float(py)))

            term_counter = 0
            for c_id in range(1, n_cu):
                pts = ep_by_comp.get(c_id) or any_skel_by_comp.get(c_id, [])
                if not pts:
                    continue
                for px, py in _cap_points(pts, max_pts=max_nodes_per_comp):
                    term_counter += 1
                    nid = f"L{l}_term_{term_counter}"
                    G.add_node(nid, layer=l, comp_id=c_id, node_type="term", x=px, y=py, area=1)
                    comp_nodes.setdefault(c_id, []).append((nid, px, py))

        # Connect nodes inside each component with a sparse O(k) chain
        for comp_id, members in comp_nodes.items():
            if len(members) < 2:
                continue
            members_sorted = sorted(members, key=lambda t: (t[1], t[2]))
            for (u, x1, y1), (v, x2, y2) in zip(members_sorted[:-1], members_sorted[1:]):
                G.add_edge(u, v, edge_type="trace", layer=l, length=round(math.hypot(x1 - x2, y1 - y2), 2))

    # Stitch adjacent layers via aligned via centroids
    sorted_layers = sorted(layer_masks)
    for l0, l1 in zip(sorted_layers[:-1], sorted_layers[1:]):
        v0 = via_nodes_by_layer.get(l0, [])
        v1 = via_nodes_by_layer.get(l1, [])
        if not v0 or not v1:
            continue
        tree = cKDTree([(x, y) for _, x, y in v1])
        dists, idxs = tree.query([(x, y) for _, x, y in v0], distance_upper_bound=via_link_radius)
        for i, (d, j) in enumerate(zip(dists, idxs)):
            if np.isfinite(d) and j < len(v1):
                G.add_edge(v0[i][0], v1[int(j)][0], edge_type="inter_layer_via", layer=l0, length=round(float(d), 2))

    return G


# =====================================================================
# 3. Calibrated Graph-Based Tamper Detection
# =====================================================================
def _match_nodes(G_ref: nx.Graph, G_test: nx.Graph, radius: float) -> tuple[dict[str, str], list[str], list[str]]:
    ref_to_test: dict[str, str] = {}
    matched_test: set[str] = set()

    groups = {(d["layer"], d["node_type"]) for _, d in G_ref.nodes(data=True)}
    groups |= {(d["layer"], d["node_type"]) for _, d in G_test.nodes(data=True)}

    for layer, ntype in sorted(groups):
        r_nodes = [(n, d["x"], d["y"]) for n, d in G_ref.nodes(data=True) if d["layer"] == layer and d["node_type"] == ntype]
        t_nodes = [(n, d["x"], d["y"]) for n, d in G_test.nodes(data=True) if d["layer"] == layer and d["node_type"] == ntype]
        if not r_nodes or not t_nodes:
            continue
        tree = cKDTree([(x, y) for _, x, y in t_nodes])
        pairs = []
        for rn, rx, ry in r_nodes:
            idxs = tree.query_ball_point([rx, ry], r=radius)
            for ti in idxs:
                tn, tx, ty = t_nodes[ti]
                pairs.append((math.hypot(rx - tx, ry - ty), rn, tn))
        pairs.sort(key=lambda t: t[0])
        for _, rn, tn in pairs:
            if rn not in ref_to_test and tn not in matched_test:
                ref_to_test[rn] = tn
                matched_test.add(tn)

    missing_ref = [n for n in G_ref.nodes if n not in ref_to_test]
    extra_test = [n for n in G_test.nodes if n not in matched_test]
    return ref_to_test, missing_ref, extra_test


def _closest_midpoint(pts_a: np.ndarray | None, pts_b: np.ndarray | None, fallback: list[float]) -> list[float]:
    """Return [x, y] midpoint of the closest pixel pair between two component point clouds."""
    if pts_a is None or pts_b is None or len(pts_a) == 0 or len(pts_b) == 0:
        return fallback
    tree = cKDTree(pts_b)
    dists, idxs = tree.query(pts_a, k=1)
    best_i = int(np.argmin(dists))
    pa = pts_a[best_i]
    pb = pts_b[int(idxs[best_i])]
    return [round(float(0.5 * (pa[0] + pb[0])), 1), round(float(0.5 * (pa[1] + pb[1])), 1)]


def _gather_group_pixels(G: nx.Graph, group_nodes: list[str], layer: int) -> np.ndarray | None:
    comp_pix = G.graph.get("comp_pixels", {})
    cids = {G.nodes[n]["comp_id"] for n in group_nodes if G.nodes[n]["layer"] == layer and "comp_id" in G.nodes[n]}
    arrays = [comp_pix[(layer, c)] for c in sorted(cids) if (layer, c) in comp_pix]
    if not arrays:
        return None
    return arrays[0] if len(arrays) == 1 else np.vstack(arrays)


def detect_tampers(
    G_ref: nx.Graph,
    G_test: nx.Graph,
    match_radius: float = 8.0,
    min_edge_len: float = 12.0,
) -> list[dict]:
    events = []
    ref_to_test, missing_ref, extra_test = _match_nodes(G_ref, G_test, radius=match_radius)
    test_to_ref = {v: k for k, v in ref_to_test.items()}

    # 1. Semantic node removals & additions (pads / vias only)
    for rn in missing_ref:
        d = G_ref.nodes[rn]
        if d["node_type"] in ("pad", "via"):
            events.append({
                "type": f"remove_{d['node_type']}",
                "layer": int(d["layer"]),
                "center": [round(d["x"], 1), round(d["y"], 1)],
            })
    for tn in extra_test:
        d = G_test.nodes[tn]
        if d["node_type"] in ("pad", "via"):
            events.append({
                "type": f"add_{d['node_type']}",
                "layer": int(d["layer"]),
                "center": [round(d["x"], 1), round(d["y"], 1)],
            })

    ref_comp = {}
    ref_comp_members: dict[int, list[str]] = {}
    for cid, comp in enumerate(nx.connected_components(G_ref)):
        members = list(comp)
        ref_comp_members[cid] = members
        for n in members:
            ref_comp[n] = cid

    test_comp = {}
    test_comp_members: dict[int, list[str]] = {}
    for cid, comp in enumerate(nx.connected_components(G_test)):
        members = list(comp)
        test_comp_members[cid] = members
        for n in members:
            test_comp[n] = cid

    # 2. Trace cuts: edge in G_ref whose matched endpoints lie in disconnected G_test components
    reported_cuts = set()
    for u, v, data in G_ref.edges(data=True):
        if data.get("edge_type") != "trace" or data.get("length", 0.0) < min_edge_len:
            continue
        if u not in ref_to_test or v not in ref_to_test:
            continue
        tu, tv = ref_to_test[u], ref_to_test[v]
        ca, cb = test_comp.get(tu), test_comp.get(tv)
        if ca is not None and cb is not None and ca != cb:
            layer = int(data["layer"])
            pair_key = (layer, min(ca, cb), max(ca, cb))
            if pair_key in reported_cuts:
                continue
            reported_cuts.add(pair_key)
            du, dv = G_ref.nodes[u], G_ref.nodes[v]
            fallback = [round(0.5 * (du["x"] + dv["x"]), 1), round(0.5 * (du["y"] + dv["y"]), 1)]
            pts_a = _gather_group_pixels(G_test, test_comp_members[ca], layer)
            pts_b = _gather_group_pixels(G_test, test_comp_members[cb], layer)
            center = _closest_midpoint(pts_a, pts_b, fallback)
            events.append({"type": "cut", "layer": layer, "center": center})

    # 3. Bridges: edge in G_test linking two distinct G_ref connected components
    reported_bridges = set()
    for tu, tv, data in G_test.edges(data=True):
        if data.get("edge_type") != "trace" or data.get("length", 0.0) < min_edge_len:
            continue
        if tu not in test_to_ref or tv not in test_to_ref:
            continue
        ru, rv = test_to_ref[tu], test_to_ref[tv]
        ca, cb = ref_comp.get(ru), ref_comp.get(rv)
        if ca is not None and cb is not None and ca != cb:
            layer = int(data["layer"])
            pair_key = (layer, min(ca, cb), max(ca, cb))
            if pair_key in reported_bridges:
                continue
            reported_bridges.add(pair_key)
            du, dv = G_test.nodes[tu], G_test.nodes[tv]
            fallback = [round(0.5 * (du["x"] + dv["x"]), 1), round(0.5 * (du["y"] + dv["y"]), 1)]
            pts_a = _gather_group_pixels(G_ref, ref_comp_members[ca], layer)
            pts_b = _gather_group_pixels(G_ref, ref_comp_members[cb], layer)
            center = _closest_midpoint(pts_a, pts_b, fallback)
            events.append({"type": "bridge", "layer": layer, "center": center})

    return events


def calibrate_on_clean(
    clean_pairs: list[tuple[nx.Graph, nx.Graph]],
    target_fp_per_board: float = 0.05,
) -> dict:
    best = {"match_radius": 8.0, "min_edge_len": 12.0, "val_fp_per_board": 1e9}
    for rad in (6.0, 8.0, 10.0, 12.0, 15.0):
        for elen in (8.0, 12.0, 16.0, 20.0):
            fps = sum(len(detect_tampers(gr, gt, match_radius=rad, min_edge_len=elen)) for gr, gt in clean_pairs)
            fp_rate = fps / max(len(clean_pairs), 1)
            if fp_rate <= target_fp_per_board:
                return {"match_radius": rad, "min_edge_len": elen, "val_fp_per_board": round(fp_rate, 4)}
            if fp_rate < best["val_fp_per_board"]:
                best = {"match_radius": rad, "min_edge_len": elen, "val_fp_per_board": round(fp_rate, 4)}
    return best


def _gt_tamper_center(t: dict) -> tuple[float, float]:
    if "center" in t:
        return float(t["center"][0]), float(t["center"][1])
    if "p1" in t and "p2" in t:
        return 0.5 * (t["p1"][0] + t["p2"][0]), 0.5 * (t["p1"][1] + t["p2"][1])
    if "bbox" in t:
        x1, y1, x2, y2 = t["bbox"]
        return 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    return 0.0, 0.0


def _load_board_masks(
    root_p: Path, board_entry: dict, variant: str, pred_mode: str, pred_dir: Path | None, do_repair: bool
) -> dict[int, np.ndarray]:
    layer_keys = sorted(k for k in board_entry["layers"] if k.endswith(f"_{variant}"))
    out = {}
    for lk in layer_keys:
        l_num = int(lk.split("_")[0][1:])
        info = board_entry["layers"][lk]
        if pred_mode == "oracle":
            m = cv2.imread(str(root_p / info["mask"]), cv2.IMREAD_GRAYSCALE)
        elif pred_mode == "otsu":
            img = cv2.imread(str(root_p / info["image"]), cv2.IMREAD_GRAYSCALE)
            _, m = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif pred_mode == "dir":
            assert pred_dir is not None, "--pred_dir is required when --pred_mode dir"
            fname = Path(info["mask"]).name
            m = cv2.imread(str(pred_dir / fname), cv2.IMREAD_GRAYSCALE)
        else:
            raise ValueError(pred_mode)
        assert m is not None, f"Failed loading mask for {board_entry['board_id']} {lk}"
        if do_repair:
            m = repair_mask(m)
        out[l_num] = m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_v2")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--pred_mode", choices=["oracle", "otsu", "dir"], default="oracle")
    ap.add_argument("--pred_dir", default=None)
    ap.add_argument("--repair", action="store_true")
    ap.add_argument("--spatial_tol", type=float, default=25.0)
    args = ap.parse_args()

    root_p = Path(args.root)
    pred_dir = Path(args.pred_dir) if args.pred_dir else None
    meta = json.loads((root_p / "meta.json").read_text())

    # 1. Calibrate detector thresholds on clean-vs-clean validation boards
    val_boards = [b for b in meta["boards"] if b.get("split") == "val"]
    clean_pairs = []
    for b in val_boards:
        gt_clean = _load_board_masks(root_p, b, "clean", "oracle", None, do_repair=False)
        pr_clean = _load_board_masks(root_p, b, "clean", args.pred_mode, pred_dir, do_repair=args.repair)
        clean_pairs.append((build_multilayer_graph(gt_clean), build_multilayer_graph(pr_clean)))

    cal = calibrate_on_clean(clean_pairs)
    print(f"Calibrated on {len(clean_pairs)} val clean boards: {cal}")

    # 2. Evaluate tamper detection + clean false alarms on target split
    eval_boards = [b for b in meta["boards"] if b.get("split") == args.split]
    stats = {}
    clean_fp_boards = 0

    for b in eval_boards:
        gt_clean = _load_board_masks(root_p, b, "clean", "oracle", None, do_repair=False)
        G_ref = build_multilayer_graph(gt_clean)

        pr_clean = _load_board_masks(root_p, b, "clean", args.pred_mode, pred_dir, do_repair=args.repair)
        fp_clean = detect_tampers(G_ref, build_multilayer_graph(pr_clean), cal["match_radius"], cal["min_edge_len"])
        if len(fp_clean) > 0:
            clean_fp_boards += 1

        pr_tamp = _load_board_masks(root_p, b, "tampered", args.pred_mode, pred_dir, do_repair=args.repair)
        preds = detect_tampers(G_ref, build_multilayer_graph(pr_tamp), cal["match_radius"], cal["min_edge_len"])
        gts = b.get("tampers", [])

        matched_gt = set()
        for p in preds:
            ptype = p["type"]
            stats.setdefault(ptype, {"tp": 0, "fp": 0, "fn": 0})
            best_i = None
            best_d = args.spatial_tol + 1.0
            for i, g in enumerate(gts):
                if i in matched_gt or g["type"] != ptype or int(g["layer"]) != int(p["layer"]):
                    continue
                gx, gy = _gt_tamper_center(g)
                d = math.hypot(p["center"][0] - gx, p["center"][1] - gy)
                if d <= args.spatial_tol and d < best_d:
                    best_d = d
                    best_i = i
            if best_i is not None:
                matched_gt.add(best_i)
                stats[ptype]["tp"] += 1
            else:
                stats[ptype]["fp"] += 1

        for i, g in enumerate(gts):
            if i not in matched_gt:
                stats.setdefault(g["type"], {"tp": 0, "fp": 0, "fn": 0})
                stats[g["type"]]["fn"] += 1

    print(f"\n=== Tamper Detection ({args.root} | split={args.split} | mode={args.pred_mode} | repair={args.repair}) ===")
    print(f"Clean-board false-alarm rate: {clean_fp_boards}/{len(eval_boards)} ({100*clean_fp_boards/max(len(eval_boards),1):.1f}%)")
    tot_tp = tot_fp = tot_fn = 0
    for k, s in sorted(stats.items()):
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec) / max(prec + rec, 1e-8)
        print(f"  {k:12s}: TP={tp:3d} FP={fp:3d} FN={fn:3d} | P={prec:.3f} R={rec:.3f} F1={f1:.3f}")
    prec = tot_tp / max(tot_tp + tot_fp, 1)
    rec = tot_tp / max(tot_tp + tot_fn, 1)
    f1 = (2 * prec * rec) / max(prec + rec, 1e-8)
    print(f"  {'OVERALL':12s}: TP={tot_tp:3d} FP={tot_fp:3d} FN={tot_fn:3d} | P={prec:.3f} R={rec:.3f} F1={f1:.3f}")


if __name__ == "__main__":
    main()
