#!/usr/bin/env python3
"""Synthetic 2-layer PCB X-ray generator with exact connectivity ground truth.

Generates procedural 2-layer PCBs containing pads, through-hole vias, and routed
copper traces where distinct nets never touch. Renders X-ray/CT-style grayscale
layer images (PSF blur, noise, and cross-layer ghosting), injects logged cut
and bridge tampers, and provides exact pixel/topology metrics (`iou` and
`conn_metrics`).
"""

from __future__ import annotations

import argparse
import heapq
import json
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, label as nd_label


STRUCTURE_8 = np.ones((3, 3), dtype=np.int32)


@dataclass
class SynthConfig:
    size: int = 512
    grid_step: int = 4
    n_nets_min: int = 10
    n_nets_max: int = 15
    tw: int = 3  # Trace width in pixels (TW)
    pad_r: int = 7
    via_r: int = 5
    clearance_px: int = 7
    blur: float = 1.2
    noise: float = 0.06
    ghost: float = 0.25
    ghost_blur: float = 2.0
    bg_level: float = 0.16
    copper_level: float = 0.84
    tamper_cut: bool = True
    tamper_bridge: bool = True
    randomize: bool = False


def _to_bool_mask(mask: np.ndarray) -> np.ndarray:
    """Convert binary or 0..255 mask array into a 2D boolean mask."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype == np.bool_:
        return arr
    thresh = 127.0 if float(arr.max()) > 1.0 else 0.5
    return arr > thresh


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Compute pixel-level Intersection over Union between two binary masks."""
    p = _to_bool_mask(pred)
    g = _to_bool_mask(gt)
    inter = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def conn_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    min_frag_px: int = 4,
    merge_min_px: int = 1,
) -> dict[str, Any]:
    """Compute exact per-layer connectivity metrics comparing pred against gt.

    A GT connected component is:
      - `missed` if zero pixels of `pred` overlap it;
      - `split` if >= 2 distinct predicted components overlap it by >= `min_frag_px`
        (falling back to >= 1 px if all overlaps are smaller);
      - `broken` if it is either `missed` or `split`.

    A GT connected component is `merged` if it shares a predicted connected
    component (with overlap >= `merge_min_px`) with at least one other distinct
    GT connected component.
    """
    p = _to_bool_mask(pred)
    g = _to_bool_mask(gt)

    gt_lbl, n_gt = nd_label(g, structure=STRUCTURE_8)
    pred_lbl, n_pred = nd_label(p, structure=STRUCTURE_8)

    if n_gt == 0:
        return {
            "n_gt": 0,
            "n_pred": int(n_pred),
            "n_broken": 0,
            "n_split": 0,
            "n_missed": 0,
            "n_merged_gt": 0,
            "n_merged_pred": 0,
            "merge_events": 0,
            "broken_rate": 0.0,
            "merged_rate": 0.0,
            "merged_pred_rate": 0.0,
            "exact_topo_rate": 1.0 if n_pred == 0 else 0.0,
        }

    if n_pred == 0:
        return {
            "n_gt": int(n_gt),
            "n_pred": 0,
            "n_broken": int(n_gt),
            "n_split": 0,
            "n_missed": int(n_gt),
            "n_merged_gt": 0,
            "n_merged_pred": 0,
            "merge_events": 0,
            "broken_rate": 1.0,
            "merged_rate": 0.0,
            "merged_pred_rate": 0.0,
            "exact_topo_rate": 0.0,
        }

    # Vectorized overlap matrix via joint flat index on overlapping foreground pixels.
    both = (gt_lbl > 0) & (pred_lbl > 0)
    g_ids = gt_lbl[both].astype(np.int64)
    p_ids = pred_lbl[both].astype(np.int64)
    stride = n_pred + 1
    joint = g_ids * stride + p_ids
    uniq, counts = np.unique(joint, return_counts=True)

    gt_to_pred: dict[int, list[tuple[int, int]]] = {i: [] for i in range(1, n_gt + 1)}
    pred_to_gt: dict[int, list[tuple[int, int]]] = {j: [] for j in range(1, n_pred + 1)}
    for u, c in zip(uniq.tolist(), counts.tolist()):
        gi = u // stride
        pj = u % stride
        gt_to_pred[gi].append((pj, c))
        pred_to_gt[pj].append((gi, c))

    n_missed = 0
    n_split = 0
    broken_gt_set: set[int] = set()
    for gi in range(1, n_gt + 1):
        overlaps = gt_to_pred[gi]
        if not overlaps:
            n_missed += 1
            broken_gt_set.add(gi)
            continue
        sig = [pj for pj, c in overlaps if c >= min_frag_px]
        if len(sig) >= 2:
            n_split += 1
            broken_gt_set.add(gi)

    merged_gt_set: set[int] = set()
    n_merged_pred = 0
    merge_events = 0
    for pj in range(1, n_pred + 1):
        touched = [gi for gi, c in pred_to_gt[pj] if c >= merge_min_px]
        if len(touched) >= 2:
            n_merged_pred += 1
            merge_events += len(touched) - 1
            merged_gt_set.update(touched)

    exact_topo = sum(
        1
        for gi in range(1, n_gt + 1)
        if gi not in broken_gt_set and gi not in merged_gt_set
    )

    n_broken = n_missed + n_split
    return {
        "n_gt": int(n_gt),
        "n_pred": int(n_pred),
        "n_broken": int(n_broken),
        "n_split": int(n_split),
        "n_missed": int(n_missed),
        "n_merged_gt": int(len(merged_gt_set)),
        "n_merged_pred": int(n_merged_pred),
        "merge_events": int(merge_events),
        "broken_rate": float(n_broken) / float(n_gt),
        "merged_rate": float(len(merged_gt_set)) / float(n_gt),
        "merged_pred_rate": float(n_merged_pred) / float(n_pred),
        "exact_topo_rate": float(exact_topo) / float(n_gt),
    }


def _astar_route(
    blocked: np.ndarray,
    own_mask: np.ndarray,
    start: tuple[int, int],
    goals: set[tuple[int, int]],
    turn_penalty: float = 0.35,
) -> list[tuple[int, int]] | None:
    """Route an 8-connected path on a coarse grid avoiding `blocked` cells."""
    h, w = blocked.shape
    if start in goals:
        return [start]

    goal_arr = np.array(list(goals), dtype=np.int32)

    def heuristic(r: int, c: int) -> float:
        dr = np.abs(goal_arr[:, 0] - r)
        dc = np.abs(goal_arr[:, 1] - c)
        diag = np.minimum(dr, dc)
        return float(np.min(dr + dc - (2.0 - 1.41421356) * diag))

    # Directions: 4 cardinal + 4 diagonal
    dirs = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.41421356),
        (-1, 1, 1.41421356),
        (1, -1, 1.41421356),
        (1, 1, 1.41421356),
    ]

    # State: (r, c, dir_idx) where dir_idx = -1 at start
    pq: list[tuple[float, float, int, int, int]] = []
    heapq.heappush(pq, (heuristic(*start), 0.0, start[0], start[1], -1))
    best_g: dict[tuple[int, int, int], float] = {(start[0], start[1], -1): 0.0}
    parent: dict[tuple[int, int, int], tuple[int, int, int] | None] = {
        (start[0], start[1], -1): None
    }

    visited_cells_limit = h * w * 4
    steps = 0
    while pq and steps < visited_cells_limit:
        steps += 1
        _, g, r, c, d_prev = heapq.heappop(pq)
        state = (r, c, d_prev)
        if g > best_g.get(state, float("inf")) + 1e-9:
            continue
        if (r, c) in goals:
            path = []
            cur: tuple[int, int, int] | None = state
            while cur is not None:
                path.append((cur[0], cur[1]))
                cur = parent[cur]
            path.reverse()
            return path

        for d_idx, (dr, dc, step_cost) in enumerate(dirs):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            if blocked[nr, nc] and (nr, nc) not in goals:
                continue
            # Prevent diagonal corner-cutting across blocked cells
            if dr != 0 and dc != 0:
                if (blocked[r + dr, c] and not own_mask[r + dr, c]) or (
                    blocked[r, c + dc] and not own_mask[r, c + dc]
                ):
                    continue

            # Encourage reusing own existing trace segments slightly
            move_cost = step_cost * (0.25 if own_mask[nr, nc] else 1.0)
            if d_prev != -1 and d_idx != d_prev:
                move_cost += turn_penalty
            ng = g + move_cost
            nstate = (nr, nc, d_idx)
            if ng < best_g.get(nstate, float("inf")) - 1e-9:
                best_g[nstate] = ng
                parent[nstate] = state
                heapq.heappush(pq, (ng + heuristic(nr, nc), ng, nr, nc, d_idx))

    return None


def _draw_path(
    canvas: np.ndarray,
    path_rc: list[tuple[int, int]],
    grid_step: int,
    thickness: int,
    value: int,
) -> None:
    """Rasterize a grid path onto a pixel canvas."""
    if not path_rc:
        return
    pts = [
        (int(c * grid_step + grid_step // 2), int(r * grid_step + grid_step // 2))
        for r, c in path_rc
    ]
    if len(pts) == 1:
        cv2.circle(canvas, pts[0], max(1, thickness // 2), value, -1, lineType=cv2.LINE_8)
        return
    for p0, p1 in zip(pts[:-1], pts[1:]):
        cv2.line(canvas, p0, p1, value, thickness=thickness, lineType=cv2.LINE_8)


def _dilate_disk(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a boolean/uint8 mask with a circular structuring element."""
    if radius <= 0:
        return mask.astype(bool)
    k = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def _verify_layer_isolation(net_map: np.ndarray) -> None:
    """Assert that every 8-connected component belongs to a single net ID."""
    lbl, n_comp = nd_label(net_map > 0, structure=STRUCTURE_8)
    for cid in range(1, n_comp + 1):
        nets = np.unique(net_map[lbl == cid])
        if len(nets) != 1 or nets[0] == 0:
            raise AssertionError(
                f"Connectivity invariant violated: component {cid} spans nets {nets.tolist()}"
            )


def generate_board_geometry(
    rng: np.random.Generator,
    cfg: SynthConfig,
    net_widths: dict[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Generate clean 2-layer PCB masks, net maps, pad/via masks, and net metadata."""
    h = w = cfg.size
    gs = cfg.grid_step
    gh, gw = h // gs, w // gs
    margin_cells = max(4, (cfg.pad_r + cfg.clearance_px + gs) // gs)

    # Minimum pixel separation between different nets -> clearance in grid cells.
    max_tw = max(net_widths.values()) if net_widths else cfg.tw
    min_clear_px = max(cfg.clearance_px, max_tw + 4)
    clear_cells = max(2, int(np.ceil((min_clear_px + max_tw) / gs)))

    net_map = np.zeros((2, h, w), dtype=np.int32)
    pad_via_mask = np.zeros((2, h, w), dtype=np.uint8)
    grid_nets = np.zeros((2, gh, gw), dtype=np.int32)

    n_nets = int(rng.integers(cfg.n_nets_min, cfg.n_nets_max + 1))
    nets_meta: list[dict[str, Any]] = []

    # Track occupied terminal centers to keep pads/vias well separated.
    terminal_pts: list[tuple[int, int, int]] = []  # (r, c, net_id)
    min_term_dist_cells = max(5, int(np.ceil((2 * cfg.pad_r + min_clear_px + 4) / gs)))

    def sample_terminal(net_id: int) -> tuple[int, int] | None:
        for _ in range(120):
            r = int(rng.integers(margin_cells, gh - margin_cells))
            c = int(rng.integers(margin_cells, gw - margin_cells))
            ok = True
            for tr, tc, _ in terminal_pts:
                if (r - tr) ** 2 + (c - tc) ** 2 < min_term_dist_cells ** 2:
                    ok = False
                    break
            if ok:
                terminal_pts.append((r, c, net_id))
                return r, c
        return None

    # Create candidate net plans first (pads and optional vias), then route them.
    for net_id in range(1, n_nets + 1):
        net_tw = int(net_widths.get(net_id, cfg.tw)) if net_widths else cfg.tw
        mode = rng.choice(["L0", "L1", "2layer"], p=[0.35, 0.35, 0.30])
        n_terms = int(rng.integers(2, 4)) if mode != "2layer" else int(rng.integers(2, 5))

        layers_terms: dict[int, list[tuple[int, int]]] = {0: [], 1: []}
        vias: list[tuple[int, int]] = []
        pads: list[dict[str, Any]] = []

        if mode in ("L0", "L1"):
            layer = 0 if mode == "L0" else 1
            for _ in range(n_terms):
                pt = sample_terminal(net_id)
                if pt is not None:
                    layers_terms[layer].append(pt)
                    pads.append(
                        {
                            "layer": layer,
                            "xy": [int(pt[1] * gs + gs // 2), int(pt[0] * gs + gs // 2)],
                        }
                    )
        else:
            # 2-layer net: place 1 via connecting L0 and L1, plus >=1 pad on each layer.
            via_pt = sample_terminal(net_id)
            if via_pt is None:
                continue
            vias.append(via_pt)
            layers_terms[0].append(via_pt)
            layers_terms[1].append(via_pt)
            for layer in (0, 1):
                count = 1 if n_terms <= 3 else int(rng.integers(1, 3))
                for _ in range(count):
                    pt = sample_terminal(net_id)
                    if pt is not None:
                        layers_terms[layer].append(pt)
                        pads.append(
                            {
                                "layer": layer,
                                "xy": [int(pt[1] * gs + gs // 2), int(pt[0] * gs + gs // 2)],
                            }
                        )

        # Ensure at least 2 terminals on active layers so routing is meaningful.
        valid_layers = [l for l in (0, 1) if len(layers_terms[l]) >= 2]
        if not valid_layers:
            continue

        # Reserve terminal pads/vias on the pixel canvas & grid (with strict clearance).
        # First check pixel clearance against existing nets before committing.
        trial_net_map = net_map.copy()
        trial_pad_via = pad_via_mask.copy()
        trial_grid = grid_nets.copy()
        routed_any = False

        # Rasterize terminals for this net on temporary layers.
        for l in valid_layers:
            for idx, (r, c) in enumerate(layers_terms[l]):
                px = int(c * gs + gs // 2)
                py = int(r * gs + gs // 2)
                is_via = (r, c) in vias
                rad = cfg.via_r if is_via else cfg.pad_r
                cv2.circle(trial_net_map[l], (px, py), rad, net_id, -1, lineType=cv2.LINE_8)
                cv2.circle(trial_pad_via[l], (px, py), rad, 255, -1, lineType=cv2.LINE_8)
                # Mark grid footprint
                r_cells = max(1, int(np.ceil(rad / gs)))
                rr0, rr1 = max(0, r - r_cells), min(gh, r + r_cells + 1)
                cc0, cc1 = max(0, c - r_cells), min(gw, c + r_cells + 1)
                trial_grid[l, rr0:rr1, cc0:cc1] = net_id

        # Check that newly placed pads/vias don't violate pixel clearance to existing nets.
        pad_collision = False
        for l in valid_layers:
            other_px = net_map[l] > 0
            new_px = (trial_net_map[l] == net_id) & (~other_px)
            if np.any(_dilate_disk(other_px, min_clear_px) & new_px):
                pad_collision = True
                break
        if pad_collision:
            continue

        # Route terminals sequentially on each active layer using A*.
        active_layers_done: list[int] = []
        for l in valid_layers:
            other_grid = (grid_nets[l] > 0) & (grid_nets[l] != net_id)
            blocked = _dilate_disk(other_grid, clear_cells)
            # Keep border clear
            blocked[:1, :] = True
            blocked[-1:, :] = True
            blocked[:, :1] = True
            blocked[:, -1:] = True

            # Order terminals nearest-first from the first terminal
            pts = list(layers_terms[l])
            connected: set[tuple[int, int]] = {pts[0]}
            own_grid = np.zeros((gh, gw), dtype=bool)
            own_grid[pts[0]] = True

            layer_ok = True
            for target in pts[1:]:
                # Unblock immediate cells around target and connected own points
                local_blocked = blocked.copy()
                for pr, pc in connected | {target}:
                    local_blocked[max(0, pr - 1) : min(gh, pr + 2), max(0, pc - 1) : min(gw, pc + 2)] = False
                # Never enter cells occupied by other nets directly
                local_blocked |= other_grid

                path = _astar_route(local_blocked, own_grid, target, connected)
                if path is None:
                    layer_ok = False
                    break

                # Rasterize path onto a test canvas and verify strict pixel clearance
                seg_canvas = np.zeros((h, w), dtype=np.uint8)
                _draw_path(seg_canvas, path, gs, net_tw, 1)
                other_px = net_map[l] > 0
                if np.any(_dilate_disk(other_px, min_clear_px) & (seg_canvas > 0)):
                    layer_ok = False
                    break

                trial_net_map[l][seg_canvas > 0] = net_id
                for pr, pc in path:
                    own_grid[pr, pc] = True
                    trial_grid[l, pr, pc] = net_id
                connected.update(path)

            if layer_ok:
                active_layers_done.append(l)
                routed_any = True
            else:
                # Revert this layer for this net if routing failed
                trial_net_map[l] = net_map[l].copy()
                trial_pad_via[l] = pad_via_mask[l].copy()
                trial_grid[l] = grid_nets[l].copy()

        if routed_any and active_layers_done:
            # If a 2-layer net failed one layer, keep only if still >= 1 valid layer;
            # remove unused via if only 1 layer succeeded.
            net_map = trial_net_map
            pad_via_mask = trial_pad_via
            grid_nets = trial_grid
            nets_meta.append(
                {
                    "net_id": int(net_id),
                    "tw": int(net_tw),
                    "layers": active_layers_done,
                    "pads": [p for p in pads if p["layer"] in active_layers_done],
                    "vias": [
                        [int(vc * gs + gs // 2), int(vr * gs + gs // 2)]
                        for vr, vc in vias
                    ]
                    if len(active_layers_done) == 2
                    else [],
                }
            )

    for l in (0, 1):
        _verify_layer_isolation(net_map[l])

    clean_mask = (net_map > 0).astype(np.uint8) * 255
    return clean_mask, net_map, pad_via_mask, nets_meta


def _inject_cut_tamper(
    rng: np.random.Generator,
    mask_layer: np.ndarray,
    net_map_layer: np.ndarray,
    pad_via_layer: np.ndarray,
    layer: int,
    tw: int,
    net_widths: dict[int, int] | None = None,
) -> dict[str, Any] | None:
    """Inject a verified trace cut that splits an existing connected component into two."""
    trace_only = (mask_layer > 0) & (_dilate_disk(pad_via_layer > 0, 5) == 0)
    ys, xs = np.where(trace_only)
    if len(xs) == 0:
        return None

    base_lbl, base_n = nd_label(mask_layer > 0, structure=STRUCTURE_8)
    order = rng.permutation(len(xs))

    for idx in order[: min(160, len(order))]:
        x, y = int(xs[idx]), int(ys[idx])
        nid = int(net_map_layer[y, x])
        cid = int(base_lbl[y, x])
        if nid <= 0 or cid <= 0:
            continue

        net_tw = int(net_widths.get(nid, tw)) if net_widths else tw
        cut_r = max(4, net_tw + 2)
        test_mask = mask_layer.copy()
        cv2.circle(test_mask, (x, y), cut_r, 0, -1, lineType=cv2.LINE_8)
        _, new_n = nd_label(test_mask > 0, structure=STRUCTURE_8)
        if new_n == base_n + 1:
            _, comp_after = nd_label((base_lbl == cid) & (test_mask > 0), structure=STRUCTURE_8)
            if comp_after != 2:
                continue
            mask_layer[:] = test_mask
            net_map_layer[test_mask == 0] = 0
            return {
                "type": "cut",
                "layer": int(layer),
                "net_id": int(nid),
                "center": [x, y],
                "radius": int(cut_r),
                "bbox": [x - cut_r, y - cut_r, x + cut_r, y + cut_r],
                "delta_components": int(new_n - base_n),
            }
    return None


def _inject_bridge_tamper(
    rng: np.random.Generator,
    mask_layer: np.ndarray,
    net_map_layer: np.ndarray,
    layer: int,
    tw: int,
    net_widths: dict[int, int] | None = None,
) -> dict[str, Any] | None:
    """Inject a verified bridging trace merging exactly two distinct nets."""
    net_ids = [int(v) for v in np.unique(net_map_layer) if v > 0]
    if len(net_ids) < 2:
        return None

    # Sample candidate pairs of nets and find close points between them
    pairs = []
    for i in range(len(net_ids)):
        for j in range(i + 1, len(net_ids)):
            pairs.append((net_ids[i], net_ids[j]))
    rng.shuffle(pairs)

    best_cand: tuple[float, int, int, tuple[int, int], tuple[int, int]] | None = None

    # Subsample pixels per net for fast pairwise distance check
    net_pts: dict[int, np.ndarray] = {}
    for nid in net_ids:
        pts = np.argwhere(net_map_layer == nid)
        if len(pts) > 300:
            sel = rng.choice(len(pts), size=300, replace=False)
            pts = pts[sel]
        net_pts[nid] = pts

    for na, nb in pairs[:40]:
        pa = net_pts[na]
        pb = net_pts[nb]
        d2 = np.sum((pa[:, None, :] - pb[None, :, :]) ** 2, axis=-1)
        min_idx = int(np.argmin(d2))
        ia, ib = divmod(min_idx, len(pb))
        dist = float(np.sqrt(d2[ia, ib]))
        if 8.0 <= dist <= 65.0:
            p1 = (int(pa[ia, 1]), int(pa[ia, 0]))
            p2 = (int(pb[ib, 1]), int(pb[ib, 0]))
            if best_cand is None or dist < best_cand[0]:
                best_cand = (dist, na, nb, p1, p2)
            if dist <= 32.0:
                break

    # Test top close pairs to ensure bridge touches ONLY na and nb
    candidates = [best_cand] if best_cand is not None else []
    if not candidates:
        # Fallback: try closest pair regardless of upper threshold up to 110 px
        for na, nb in pairs[:30]:
            pa, pb = net_pts[na], net_pts[nb]
            d2 = np.sum((pa[:, None, :] - pb[None, :, :]) ** 2, axis=-1)
            min_idx = int(np.argmin(d2))
            ia, ib = divmod(min_idx, len(pb))
            dist = float(np.sqrt(d2[ia, ib]))
            if dist <= 110.0:
                candidates.append(
                    (dist, na, nb, (int(pa[ia, 1]), int(pa[ia, 0])), (int(pb[ib, 1]), int(pb[ib, 0])))
                )
        candidates.sort(key=lambda x: x[0])

    base_lbl, base_n = nd_label(mask_layer > 0, structure=STRUCTURE_8)
    for dist, na, nb, p1, p2 in candidates:
        bridge_w = max(2, min(int(net_widths.get(na, tw)), int(net_widths.get(nb, tw)))) if net_widths else max(2, tw)
        bridge_mask = np.zeros_like(mask_layer)
        cv2.line(bridge_mask, p1, p2, 255, thickness=bridge_w, lineType=cv2.LINE_8)
        # Check which existing nets touch the dilated bridge
        touched_nets = np.unique(net_map_layer[_dilate_disk(bridge_mask > 0, 2)])
        touched_nets = [int(v) for v in touched_nets if v > 0]
        if set(touched_nets) != {na, nb}:
            continue

        test_mask = np.where(bridge_mask > 0, 255, mask_layer).astype(np.uint8)
        _, new_n = nd_label(test_mask > 0, structure=STRUCTURE_8)
        if new_n == base_n - 1:
            mask_layer[:] = test_mask
            net_map_layer[bridge_mask > 0] = na
            net_map_layer[net_map_layer == nb] = na
            x0, x1 = min(p1[0], p2[0]) - bridge_w, max(p1[0], p2[0]) + bridge_w
            y0, y1 = min(p1[1], p2[1]) - bridge_w, max(p1[1], p2[1]) + bridge_w
            return {
                "type": "bridge",
                "layer": int(layer),
                "net_ids": [int(na), int(nb)],
                "p1": list(p1),
                "p2": list(p2),
                "length_px": round(dist, 2),
                "width": int(bridge_w),
                "bbox": [int(x0), int(y0), int(x1), int(y1)],
                "delta_components": int(new_n - base_n),
            }
    return None


def render_xray_layer(
    rng: np.random.Generator,
    mask_self: np.ndarray,
    mask_other: np.ndarray,
    pad_via_self: np.ndarray,
    cfg: SynthConfig,
) -> np.ndarray:
    """Render a realistic X-ray/CT slice image for one PCB layer."""
    h, w = mask_self.shape
    self_f = (mask_self > 0).astype(np.float32)
    other_f = (mask_other > 0).astype(np.float32)
    pv_f = (pad_via_self > 0).astype(np.float32)

    # Low-frequency FR4 substrate illumination + subtle weave texture
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = rng.uniform(0.25 * w, 0.75 * w)
    cy = rng.uniform(0.25 * h, 0.75 * h)
    illum = -0.045 * (((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2)
    weave = 0.012 * (np.sin(xx * 0.45 + rng.uniform(0, 3.14)) * np.cos(yy * 0.45))
    bg = np.full((h, w), cfg.bg_level, dtype=np.float32) + illum + weave

    # Copper attenuation: pads/vias slightly denser than thin traces
    trace_only = np.clip(self_f - pv_f, 0.0, 1.0)
    copper_contrast = cfg.copper_level - cfg.bg_level
    signal = bg + copper_contrast * (0.94 * trace_only + 1.05 * pv_f)

    # Ghost of opposite layer (CT partial-volume / cross-layer bleed)
    if cfg.ghost > 0.0:
        ghost_layer = gaussian_filter(other_f, sigma=cfg.ghost_blur)
        signal = signal + cfg.ghost * copper_contrast * ghost_layer

    # Optical / CT reconstruction PSF blur
    if cfg.blur > 0.0:
        signal = gaussian_filter(signal, sigma=cfg.blur)

    # Quantum shot + Gaussian readout noise
    if cfg.noise > 0.0:
        shot_std = cfg.noise * 0.45 * np.sqrt(np.clip(signal, 0.05, 1.0))
        read_noise = rng.normal(0.0, cfg.noise, size=(h, w)).astype(np.float32)
        shot_noise = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32) * shot_std
        signal = signal + read_noise + shot_noise

    img_u8 = np.clip(signal * 255.0, 0.0, 255.0).astype(np.uint8)
    return img_u8


def generate_dataset(out_dir: Path, n_boards: int, seed: int, cfg: SynthConfig) -> dict[str, Any]:
    """Generate `n_boards` clean + tampered 2-layer PCB pairs and save meta.json."""
    img_dir = out_dir / "images"
    mask_dir = out_dir / "masks"
    net_dir = out_dir / "nets"
    for d in (out_dir, img_dir, mask_dir, net_dir):
        d.mkdir(parents=True, exist_ok=True)

    master_rng = np.random.default_rng(seed)
    split_rng = np.random.default_rng(seed + 1)
    rand_rng = np.random.default_rng(seed + 2)

    # Board-level split assignment (60/20/20 train/val/test) using separate RNG
    order = split_rng.permutation(n_boards)
    board_splits: dict[int, str] = {}
    for rank, b_num in enumerate(order.tolist()):
        if rank < 0.6 * n_boards:
            board_splits[int(b_num)] = "train"
        elif rank < 0.8 * n_boards:
            board_splits[int(b_num)] = "val"
        else:
            board_splits[int(b_num)] = "test"

    boards_meta: list[dict[str, Any]] = []
    total_cuts = 0
    total_bridges = 0

    for b_idx in range(n_boards):
        board_seed = int(master_rng.integers(0, 2**31 - 1))
        rng = np.random.default_rng(board_seed)
        board_id = f"board_{b_idx:03d}"

        if cfg.randomize:
            blur_val = float(rand_rng.uniform(1.0, 1.6))
            noise_val = float(rand_rng.uniform(0.04, 0.20))
            ghost_val = float(rand_rng.uniform(0.15, 0.50))
            board_cfg = replace(
                cfg,
                blur=blur_val,
                noise=noise_val,
                ghost=ghost_val,
                ghost_blur=max(1.5, blur_val * 1.4),
            )
            net_widths: dict[int, int] | None = {
                nid: int(rand_rng.choice([2, 3, 4]))
                for nid in range(1, cfg.n_nets_max + 1)
            }
        else:
            board_cfg = cfg
            net_widths = None

        clean_mask, clean_nets, pad_via_mask, nets_meta = generate_board_geometry(
            rng, board_cfg, net_widths=net_widths
        )
        tampered_mask = clean_mask.copy()
        tampered_nets = clean_nets.copy()
        tampers: list[dict[str, Any]] = []

        # Alternate which layer receives cut vs bridge so both layers see both types
        cut_layer = b_idx % 2
        bridge_layer = 1 - cut_layer

        if board_cfg.tamper_cut:
            cut_info = _inject_cut_tamper(
                rng, tampered_mask[cut_layer], tampered_nets[cut_layer], pad_via_mask[cut_layer], cut_layer, board_cfg.tw, net_widths=net_widths
            )
            if cut_info is None:
                cut_info = _inject_cut_tamper(
                    rng, tampered_mask[bridge_layer], tampered_nets[bridge_layer], pad_via_mask[bridge_layer], bridge_layer, board_cfg.tw, net_widths=net_widths
                )
            if cut_info is not None:
                tampers.append(cut_info)
                total_cuts += 1

        if board_cfg.tamper_bridge:
            bridge_info = _inject_bridge_tamper(
                rng, tampered_mask[bridge_layer], tampered_nets[bridge_layer], bridge_layer, board_cfg.tw, net_widths=net_widths
            )
            if bridge_info is None:
                bridge_info = _inject_bridge_tamper(
                    rng, tampered_mask[cut_layer], tampered_nets[cut_layer], cut_layer, board_cfg.tw, net_widths=net_widths
                )
            if bridge_info is not None:
                tampers.append(bridge_info)
                total_bridges += 1

        # Render X-ray images for clean and tampered states using matched noise seed per layer
        layer_files: dict[str, Any] = {}
        for variant, masks_pair, nets_pair in (
            ("clean", clean_mask, clean_nets),
            ("tampered", tampered_mask, tampered_nets),
        ):
            for layer in (0, 1):
                render_rng = np.random.default_rng(board_seed + 1000 * (layer + 1))
                xray = render_xray_layer(
                    render_rng,
                    masks_pair[layer],
                    masks_pair[1 - layer],
                    pad_via_mask[layer],
                    board_cfg,
                )
                stem = f"{board_id}_L{layer}_{variant}"
                img_path = img_dir / f"{stem}.png"
                msk_path = mask_dir / f"{stem}.png"
                net_path = net_dir / f"{stem}_nets.png"

                Image.fromarray(xray, mode="L").save(img_path)
                Image.fromarray(masks_pair[layer], mode="L").save(msk_path)
                Image.fromarray(nets_pair[layer].astype(np.uint8), mode="L").save(net_path)

                _, n_comp = nd_label(masks_pair[layer] > 0, structure=STRUCTURE_8)
                layer_files[f"L{layer}_{variant}"] = {
                    "image": f"images/{stem}.png",
                    "mask": f"masks/{stem}.png",
                    "nets": f"nets/{stem}_nets.png",
                    "n_components": int(n_comp),
                    "n_nets": int(len([v for v in np.unique(nets_pair[layer]) if v > 0])),
                    "copper_frac": round(float((masks_pair[layer] > 0).mean()), 5),
                }

        logged_widths = {str(n["net_id"]): int(n["tw"]) for n in nets_meta}
        boards_meta.append(
            {
                "board_id": board_id,
                "board_seed": board_seed,
                "split": board_splits[b_idx],
                "degradation": {
                    "blur": round(float(board_cfg.blur), 6),
                    "noise": round(float(board_cfg.noise), 6),
                    "ghost": round(float(board_cfg.ghost), 6),
                    "ghost_blur": round(float(board_cfg.ghost_blur), 6),
                },
                "net_widths": logged_widths,
                "n_nets": len(nets_meta),
                "nets": nets_meta,
                "tampers": tampers,
                "layers": layer_files,
            }
        )

    split_counts = {
        s: sum(1 for v in board_splits.values() if v == s)
        for s in ("train", "val", "test")
    }
    meta = {
        "generator": "synth_pcb.py",
        "n_boards": int(n_boards),
        "seed": int(seed),
        "config": asdict(cfg),
        "summary": {
            "total_images": int(n_boards * 4),
            "total_cuts": int(total_cuts),
            "total_bridges": int(total_bridges),
            "splits": split_counts,
        },
        "boards": boards_meta,
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic 2-layer PCB X-ray images with exact connectivity ground truth."
    )
    parser.add_argument("--out", type=Path, default=Path("data_synth"), help="Output directory")
    parser.add_argument("--n", type=int, default=20, help="Number of 2-layer boards to generate")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--size", type=int, default=512, help="Image size (square H=W)")
    parser.add_argument("--tw", type=int, default=3, help="Trace width in pixels (TW)")
    parser.add_argument("--blur", type=float, default=1.2, help="PSF Gaussian blur sigma")
    parser.add_argument("--noise", type=float, default=0.06, help="X-ray noise std")
    parser.add_argument("--ghost", type=float, default=0.25, help="Other-layer ghost opacity")
    parser.add_argument("--clearance", type=int, default=7, help="Min pixel clearance between nets")
    parser.add_argument(
        "--randomize",
        action="store_true",
        help="Sample per-board blur/noise/ghost and per-net trace widths in {2,3,4}",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = SynthConfig(
        size=args.size,
        tw=args.tw,
        blur=args.blur,
        noise=args.noise,
        ghost=args.ghost,
        clearance_px=args.clearance,
        randomize=args.randomize,
    )
    meta = generate_dataset(args.out, args.n, args.seed, cfg)
    s = meta["summary"]
    print(
        f"Generated {meta['n_boards']} boards ({s['total_images']} layer images) in {args.out} "
        f"| cuts={s['total_cuts']} bridges={s['total_bridges']} | splits={s['splits']} "
        f"| randomize={cfg.randomize}"
    )
    if cfg.randomize:
        for b in meta["boards"][:5]:
            print(
                f"  sample {b['board_id']} [{b['split']}]: "
                f"deg={b['degradation']} widths={list(b['net_widths'].values())}"
            )


if __name__ == "__main__":
    main()
