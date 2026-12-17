"""
prepare_segpcbx.py - Inspect and convert PhysicalDB SegPCBX (COCO JSON) into the
unified board/layer + image-space tamper schema used by eval_protocol.py,
cldice_experiment.py, connectsam_lora.py, and graph_tamper_pipeline.py.

Usage:
  # 1. Inspect raw download structure & categories first (read-only)
  python3 prepare_segpcbx.py --raw_dir /path/to/SegPCBX --inspect

  # 2. Convert into data_segpcbx/ with leakage-free splits & simulated tampers
  python3 prepare_segpcbx.py --raw_dir /path/to/SegPCBX --out_dir data_segpcbx --seed 42
"""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from eval_protocol import load_gray_u8

try:
    from pycocotools import mask as coco_mask_utils
except ImportError:
    coco_mask_utils = None


# ----------------------------------------------------------------- COCO IO
def find_coco_jsons(raw_dir: Path) -> list[Path]:
    jsons = []
    for p in sorted(raw_dir.rglob("*.json")):
        try:
            d = json.loads(p.read_text())
            if isinstance(d, dict) and "images" in d and "annotations" in d and "categories" in d:
                jsons.append(p)
        except Exception:
            continue
    return jsons


def resolve_image_path(raw_dir: Path, json_path: Path, file_name: str, file_index: dict[str, Path]) -> Path | None:
    candidates = [
        json_path.parent / file_name,
        json_path.parent / "images" / file_name,
        raw_dir / file_name,
        raw_dir / "images" / file_name,
    ]
    for c in candidates:
        if c.exists():
            return c
    return file_index.get(Path(file_name).name)


def map_category_id(cat_name: str) -> tuple[int, int]:
    """
    Returns (conn_cls, full6_cls):
      conn_cls:  0=ignore/bg, 1=trace, 2=pad, 3=via
      full6_cls: 1=trace, 2=pad, 3=via, 4=copper_plane, 5=solder_ball, 6=pga
    """
    s = cat_name.strip().lower().replace("-", "_").replace(" ", "_")
    if "via" in s:
        return 3, 3
    if "pad" in s:
        return 2, 2
    if any(k in s for k in ("trace", "track", "wire", "line")):
        return 1, 1
    if any(k in s for k in ("plane", "copper", "pour", "ground")):
        return 0, 4
    if any(k in s for k in ("solder", "ball", "bump")):
        return 0, 5
    if "pga" in s:
        return 0, 6
    return 0, 0


def _decode_rle(seg: dict, h: int, w: int) -> np.ndarray:
    counts = seg.get("counts")
    if isinstance(counts, list):
        # Uncompressed COCO RLE (column-major / Fortran order)
        flat = np.zeros(h * w, dtype=np.uint8)
        idx = 0
        val = 0
        for run in counts:
            if val == 1:
                flat[idx : idx + run] = 1
            idx += run
            val ^= 1
        return flat.reshape((h, w), order="F")
    if coco_mask_utils is not None:
        return coco_mask_utils.decode(seg).astype(np.uint8)
    raise RuntimeError("Compressed COCO RLE found; install pycocotools (`pip install pycocotools`).")


def rasterize_annotations(
    anns: list[dict],
    cat_map: dict[int, tuple[int, int]],
    h: int,
    w: int,
    balls_as_pads: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw in z-order: plane/ball/pga -> trace (1) -> pad (2) -> via (3)."""
    conn = np.zeros((h, w), dtype=np.uint8)
    full6 = np.zeros((h, w), dtype=np.uint8)

    # Sort so traces paint before pads, and pads before vias
    priority = {4: 0, 5: 1, 6: 2, 1: 3, 2: 4, 3: 5}
    ordered = sorted(anns, key=lambda a: priority.get(cat_map.get(a["category_id"], (0, 0))[1], -1))

    for ann in ordered:
        c_cls, f_cls = cat_map.get(ann["category_id"], (0, 0))
        if balls_as_pads and f_cls == 5:
            c_cls = 2
        if c_cls == 0 and f_cls == 0:
            continue

        seg = ann.get("segmentation")
        inst = np.zeros((h, w), dtype=np.uint8)
        if isinstance(seg, list) and len(seg) > 0:
            for poly in seg:
                if len(poly) >= 6:
                    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                    cv2.fillPoly(inst, [np.round(pts).astype(np.int32)], 1)
        elif isinstance(seg, dict) and "counts" in seg:
            inst = (_decode_rle(seg, h, w) > 0).astype(np.uint8)
        elif "bbox" in ann:
            x, y, bw, bh = [int(round(v)) for v in ann["bbox"]]
            cv2.rectangle(inst, (x, y), (x + bw, y + bh), 1, -1)

        if f_cls > 0:
            full6[inst > 0] = f_cls
        if c_cls > 0:
            conn[inst > 0] = c_cls

    return conn, full6


# -------------------------------------------------- Image-Space Tampers
def _estimate_bg_and_trace_stats(
    img: np.ndarray, mask: np.ndarray, full6: np.ndarray | None = None
) -> tuple[float, float, float, float]:
    bg_ref = full6 if full6 is not None else mask
    bg_px = img[bg_ref == 0]
    tr_px = img[mask == 1] if (mask == 1).any() else img[mask > 0]
    bg_med = float(np.median(bg_px)) if len(bg_px) else 20.0
    bg_std = float(np.clip(np.std(bg_px), 2.0, 12.0)) if len(bg_px) else 6.0
    tr_med = float(np.median(tr_px)) if len(tr_px) else 90.0
    tr_std = float(np.clip(np.std(tr_px), 2.0, 15.0)) if len(tr_px) else 8.0
    return bg_med, bg_std, tr_med, tr_std


def inject_cut(
    img: np.ndarray,
    mask: np.ndarray,
    layer_idx: int,
    rng: np.random.Generator,
    radius: int = 6,
    full6: np.ndarray | None = None,
):
    H, W = mask.shape
    margin = radius + 8
    cu = (mask > 0).astype(np.uint8)
    n_before, _ = cv2.connectedComponents(cu, connectivity=8)
    term_dil = cv2.dilate(((mask == 2) | (mask == 3)).astype(np.uint8), np.ones((17, 17), np.uint8))
    skel = skeletonize(mask == 1).astype(np.uint8)
    ys, xs = np.where((skel > 0) & (term_dil == 0))
    keep = (xs >= margin) & (xs < W - margin) & (ys >= margin) & (ys < H - margin)
    xs, ys = xs[keep], ys[keep]
    if len(xs) == 0:
        return img, mask, None

    order = rng.permutation(len(xs))[:120]
    bg_ref = full6 if full6 is not None else mask
    g_bg_med, g_bg_std, _, _ = _estimate_bg_and_trace_stats(img, mask, full6=full6)

    for idx in order:
        cx, cy = int(xs[idx]), int(ys[idx])
        inpaint_m = np.zeros_like(mask, dtype=np.uint8)
        cv2.circle(inpaint_m, (cx, cy), radius, 255, -1)

        # Sample true dark substrate (full6 == 0) locally around the cut
        y0, y1 = max(0, cy - 25), min(H, cy + 26)
        x0, x1 = max(0, cx - 25), min(W, cx + 26)
        local_bg = img[y0:y1, x0:x1][bg_ref[y0:y1, x0:x1] == 0]
        if len(local_bg) >= 25:
            bg_target = min(float(np.median(local_bg)), g_bg_med + 15.0)
            bg_sigma = float(np.clip(np.std(local_bg), 2.0, 10.0))
        else:
            bg_target, bg_sigma = g_bg_med, g_bg_std

        cut_copper = (inpaint_m > 0) & (mask == 1)
        if cut_copper.sum() < 12:
            continue
        if float(np.median(img[cut_copper])) - bg_target < 20.0:
            continue

        m_new = mask.copy()
        m_new[inpaint_m > 0] = 0
        n_after, _ = cv2.connectedComponents((m_new > 0).astype(np.uint8), connectivity=8)
        if n_after == n_before + 1:
            soft = cv2.GaussianBlur((inpaint_m > 0).astype(np.float32), (3, 3), 0.7)
            fill = np.clip(rng.normal(bg_target, bg_sigma * 0.4, size=img.shape), 0, 255)
            img_out = np.clip(img.astype(np.float32) * (1.0 - soft) + fill * soft, 0, 255).astype(np.uint8)
            event = {
                "type": "cut",
                "layer": layer_idx,
                "center": [cx, cy],
                "radius": radius,
                "delta_components": int(n_after - n_before),
            }
            return img_out, m_new, event
    return img, mask, None


def inject_bridge(
    img: np.ndarray,
    mask: np.ndarray,
    layer_idx: int,
    rng: np.random.Generator,
    min_dist: float = 8.0,
    max_dist: float = 32.0,
    width: int = 3,
    full6: np.ndarray | None = None,
    avoid_center: tuple[float, float] | None = None,
    avoid_radius: float = 35.0,
):
    H, W = mask.shape
    cu = (mask > 0).astype(np.uint8)
    n_before, lab, stats, _ = cv2.connectedComponentsWithStats(cu, connectivity=8)
    valid_cids = [c for c in range(1, n_before) if stats[c, cv2.CC_STAT_AREA] >= 30]
    if len(valid_cids) < 2:
        return img, mask, None

    _, _, tr_med, tr_std = _estimate_bg_and_trace_stats(img, mask, full6=full6)
    rng.shuffle(valid_cids)
    for i in range(min(len(valid_cids), 15)):
        c1 = valid_cids[i]
        y1, x1 = np.where(lab == c1)
        pts1 = np.column_stack([x1, y1]).astype(np.float32)
        if len(pts1) > 400:
            pts1 = pts1[rng.choice(len(pts1), 400, replace=False)]
        for j in range(i + 1, min(len(valid_cids), 20)):
            c2 = valid_cids[j]
            y2, x2 = np.where(lab == c2)
            pts2 = np.column_stack([x2, y2]).astype(np.float32)
            if len(pts2) > 400:
                pts2 = pts2[rng.choice(len(pts2), 400, replace=False)]
            dists, idxs = cKDTree(pts2).query(pts1, k=1)
            k_best = int(np.argmin(dists))
            d = float(dists[k_best])
            if not (min_dist <= d <= max_dist):
                continue
            p1 = (int(round(pts1[k_best, 0])), int(round(pts1[k_best, 1])))
            p2 = (int(round(pts2[int(idxs[k_best]), 0])), int(round(pts2[int(idxs[k_best]), 1])))
            mid = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
            if avoid_center is not None and math.hypot(mid[0] - avoid_center[0], mid[1] - avoid_center[1]) < avoid_radius:
                continue
            if min(p1[0], p2[0], p1[1], p2[1]) < 6 or max(p1[0], p2[0]) >= W - 6 or max(p1[1], p2[1]) >= H - 6:
                continue

            m_new = mask.copy()
            draw = np.zeros_like(mask, dtype=np.uint8)
            cv2.line(draw, p1, p2, 255, thickness=width)
            m_new[(draw > 0) & (m_new == 0)] = 1
            n_after, _ = cv2.connectedComponents((m_new > 0).astype(np.uint8), connectivity=8)
            if n_after <= n_before - 1:
                soft = cv2.GaussianBlur(draw.astype(np.float32) / 255.0, (3, 3), 0.7)
                fill = np.clip(rng.normal(tr_med, tr_std * 0.5, size=img.shape), 0, 255)
                img_out = np.clip(img.astype(np.float32) * (1.0 - soft) + fill * soft, 0, 255).astype(np.uint8)
                event = {
                    "type": "bridge",
                    "layer": layer_idx,
                    "p1": list(p1),
                    "p2": list(p2),
                    "center": [round(mid[0], 1), round(mid[1], 1)],
                    "length_px": round(d, 2),
                    "delta_components": int(n_after - n_before),
                }
                return img_out, m_new, event
    return img, mask, None


# --------------------------------------------------------------- Grouping
def infer_board_key(file_name: str, rel_path: str | None = None) -> str:
    stem = Path(file_name).stem
    m = re.search(r"(pcb[_\-]?\d+|board[_\-]?\d+)", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower().replace("-", "_")
    if rel_path:
        m2 = re.search(r"(pcb[_\-]?\d+|board[_\-]?\d+)", rel_path, flags=re.IGNORECASE)
        if m2:
            return m2.group(1).lower().replace("-", "_")
    cleaned = re.sub(
        r"([_\-]?(layer|slice|top|bottom|bot|z|l)?[_\-]?\d+)+$",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    return cleaned if cleaned else "segpcbx_board0"


def infer_layer_num(file_name: str) -> int | None:
    m = re.search(r"(?:^|[_\-])(?:layer|l)[_\-]?(\d+)", Path(file_name).stem, flags=re.IGNORECASE)
    return int(m.group(1)) if m else None


def resolve_image_path_safe(
    raw_dir: Path,
    json_path: Path,
    file_name: str,
    rel_index: dict[str, Path],
    unique_name_index: dict[str, Path],
    fallback_index: dict[str, Path],
) -> Path | None:
    norm = Path(file_name).as_posix().lstrip("./")
    for cand in (json_path.parent / norm, raw_dir / norm, raw_dir / "layer_images" / Path(norm).name):
        if cand.is_file():
            return cand
    if norm in rel_index:
        return rel_index[norm]
    base = Path(norm).name
    if base in unique_name_index:
        return unique_name_index[base]
    return resolve_image_path(raw_dir, json_path, file_name, fallback_index)


def tile_grid(img: np.ndarray, conn: np.ndarray, full6: np.ndarray, grid: int):
    """Slice a full layer image into a non-overlapping grid x grid of native-resolution tiles."""
    H, W = img.shape
    rh, cw = H // grid, W // grid
    crops = []
    for r in range(grid):
        for c in range(grid):
            y0, y1 = r * rh, (r + 1) * rh if r < grid - 1 else H
            x0, x1 = c * cw, (c + 1) * cw if c < grid - 1 else W
            crops.append((f"c{r}{c}", r, c, img[y0:y1, x0:x1], conn[y0:y1, x0:x1], full6[y0:y1, x0:x1]))
    return crops


def contiguous_grid_splits(grid: int) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """Opposite-corner contiguous blocks for val and test to minimize shared perimeter with train."""
    if grid == 4:
        val_rc = {(0, 2), (0, 3), (1, 3)}      # 3 boards (12 layers)
        test_rc = {(2, 0), (3, 0), (3, 1)}     # 3 boards (12 layers)
    elif grid == 3:
        val_rc = {(0, 2), (1, 2)}              # 2 boards (8 layers)
        test_rc = {(2, 0), (2, 1)}             # 2 boards (8 layers)
    elif grid == 2:
        val_rc = {(0, 1)}
        test_rc = {(1, 0)}
    else:
        val_rc = {(0, grid - 1)}
        test_rc = {(grid - 1, 0)}
    return val_rc, test_rc


# -------------------------------------------------------------------- Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, help="Root folder containing extracted SegPCBX dataset")
    ap.add_argument("--out_dir", default="data_segpcbx")
    ap.add_argument("--inspect", action="store_true", help="Only inspect COCO JSONs and exit")
    ap.add_argument("--balls_as_pads", action="store_true", help="Map solder balls into pad class (2)")
    ap.add_argument("--grid", type=int, default=4, help="Intra-board spatial grid NxN (default 4 -> 16 tiles)")
    ap.add_argument("--split_mode", choices=["auto", "intra_board", "cross_board"], default="auto")
    ap.add_argument("--keep_duplicate_slices", action="store_true", help="Keep adjacent near-duplicate CT slices")
    ap.add_argument("--max_dim", type=int, default=1024, help="Auto-grid trigger threshold")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    jsons = find_coco_jsons(raw_dir)
    assert jsons, f"No COCO JSON files found under {raw_dir}"

    rel_index = {}
    by_name = defaultdict(list)
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp"):
        for p in raw_dir.rglob(ext):
            rel_index[p.relative_to(raw_dir).as_posix()] = p
            by_name[p.name].append(p)
    unique_name_index = {k: v[0] for k, v in by_name.items() if len(v) == 1}
    fallback_index = {k: v[0] for k, v in by_name.items()}

    records = []
    cat_counts = Counter()
    resolutions = Counter()

    for jp in jsons:
        coco = json.loads(jp.read_text())
        id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
        cat_map = {cid: map_category_id(name) for cid, name in id_to_name.items()}
        anns_by_img = defaultdict(list)
        for a in coco["annotations"]:
            anns_by_img[a["image_id"]].append(a)
            cat_counts[id_to_name.get(a["category_id"], str(a["category_id"]))] += 1

        for im in coco["images"]:
            ip = resolve_image_path_safe(raw_dir, jp, im["file_name"], rel_index, unique_name_index, fallback_index)
            rel_str = ip.relative_to(raw_dir).as_posix() if ip is not None else im["file_name"]
            resolutions[(im.get("height"), im.get("width"))] += 1
            records.append({
                "json": jp,
                "img_path": ip,
                "file_name": im["file_name"],
                "anns": anns_by_img[im["id"]],
                "cat_map": cat_map,
                "board_key": infer_board_key(im["file_name"], rel_str),
                "layer_num": infer_layer_num(im["file_name"]),
            })

    print(f"Found {len(jsons)} COCO JSON(s), {len(records)} image records under {raw_dir}")
    print("  JSON files:", [str(j.relative_to(raw_dir)) for j in jsons])
    print("  Resolutions (H, W):", dict(resolutions))
    print("  Annotation counts by category:", dict(cat_counts))
    missing = sum(1 for r in records if r["img_path"] is None)
    print(f"  Missing image files: {missing}/{len(records)}")

    if args.inspect:
        return

    valid = [r for r in records if r["img_path"] is not None]
    assert valid, "No matching image files could be resolved."

    out_p = Path(args.out_dir)
    for sub in ("images", "masks", "masks_6class"):
        (out_p / sub).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    boards_raw = defaultdict(list)
    for r in valid:
        boards_raw[r["board_key"]].append(r)

    # Deduplicate near-identical adjacent slices per (board_key, layer_num)
    deduped_boards = {}
    for bkey, recs in sorted(boards_raw.items()):
        if args.keep_duplicate_slices:
            kept = sorted(recs, key=lambda r: (r["layer_num"] if r["layer_num"] is not None else 10**9, r["file_name"]))
        else:
            by_layer = defaultdict(list)
            for idx, r in enumerate(recs):
                key = r["layer_num"] if r["layer_num"] is not None else f"u{idx}"
                by_layer[key].append(r)
            kept = []
            for lkey in sorted(by_layer, key=lambda x: (0, x) if isinstance(x, int) else (1, str(x))):
                cands = sorted(by_layer[lkey], key=lambda r: (-len(r["anns"]), r["file_name"]))
                kept.append(cands[0])
                for dropped in cands[1:]:
                    print(
                        f"  Deduplicated {bkey} layer={lkey}: kept {cands[0]['file_name']} "
                        f"({len(cands[0]['anns'])} anns), dropped {dropped['file_name']} ({len(dropped['anns'])} anns)"
                    )
        deduped_boards[bkey] = kept

    use_intra_grid = (
        args.split_mode == "intra_board"
        or (args.split_mode == "auto" and len(deduped_boards) < 5)
    )
    grid = args.grid if args.grid > 1 else 2

    by_board = defaultdict(list)
    grid_coords = {}

    for bkey, recs in sorted(deduped_boards.items()):
        loaded_layers = []
        shapes = set()
        for l_idx, r in enumerate(recs):
            img = load_gray_u8(r["img_path"])
            h, w = img.shape
            shapes.add((h, w))
            conn, full6 = rasterize_annotations(r["anns"], r["cat_map"], h, w, balls_as_pads=args.balls_as_pads)
            loaded_layers.append((l_idx, img, conn, full6))

        if use_intra_grid or any(max(h, w) > args.max_dim for h, w in shapes):
            assert len(shapes) == 1, f"Layer size mismatch on {bkey}: {shapes} (cannot align grid across layers)"
            for l_idx, img, conn, full6 in loaded_layers:
                for qid, rr, cc, qi, qc, qf in tile_grid(img, conn, full6, grid=grid):
                    bid = f"{bkey}_{qid}"
                    by_board[bid].append((l_idx, qi, qc, qf))
                    grid_coords[bid] = (rr, cc)
        else:
            for l_idx, img, conn, full6 in loaded_layers:
                by_board[bkey].append((l_idx, img, conn, full6))

    # Drop only completely empty multi-layer spatial boards
    by_board = {
        bid: layers
        for bid, layers in by_board.items()
        if sum(int((conn > 0).sum()) for _, _, conn, _ in layers) >= 50
    }
    board_ids = sorted(by_board)
    assert len(board_ids) >= 3, f"Need at least 3 boards for train/val/test, found {len(board_ids)}"

    split_map = {}
    if use_intra_grid and all(bid in grid_coords for bid in board_ids):
        val_rc, test_rc = contiguous_grid_splits(grid)
        for bid in board_ids:
            rc = grid_coords[bid]
            if rc in val_rc:
                split_map[bid] = "val"
            elif rc in test_rc:
                split_map[bid] = "test"
            else:
                split_map[bid] = "train"
        effective_mode = f"intra_board_{grid}x{grid}_contiguous"
    else:
        shuffled = list(board_ids)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_val = max(1, int(round(0.2 * n)))
        n_test = max(1, int(round(0.2 * n)))
        n_train = max(1, n - n_val - n_test)
        for i, bid in enumerate(shuffled):
            if i < n_train:
                split_map[bid] = "train"
            elif i < n_train + n_val:
                split_map[bid] = "val"
            else:
                split_map[bid] = "test"
        effective_mode = "cross_board"

    split_counts = Counter(split_map.values())
    assert split_counts["train"] > 0 and split_counts["val"] > 0 and split_counts["test"] > 0, (
        f"Empty split detected: {dict(split_counts)}"
    )

    meta = {
        "dataset": "SegPCBX",
        "split_mode": effective_mode,
        "dedup_layers": not args.keep_duplicate_slices,
        "class_map": {"0": "bg", "1": "trace", "2": "pad", "3": "via"},
        "boards": [],
    }
    cls_pixels = Counter()
    total_pixels = 0

    for bid in board_ids:
        split = split_map[bid]
        layers_dict = {}
        tampers = []
        for l_idx, img, conn, full6 in sorted(by_board[bid], key=lambda t: t[0]):
            stem = f"{bid}_L{l_idx}"
            ic_rel = f"images/{stem}_clean.png"
            mc_rel = f"masks/{stem}_clean.png"
            cv2.imwrite(str(out_p / ic_rel), img)
            cv2.imwrite(str(out_p / mc_rel), conn)
            cv2.imwrite(str(out_p / f"masks_6class/{stem}_clean.png"), full6)
            layers_dict[f"L{l_idx}_clean"] = {"image": ic_rel, "mask": mc_rel, "split": split}

            total_pixels += int(conn.size)
            for c_id in (0, 1, 2, 3):
                cls_pixels[c_id] += int((conn == c_id).sum())

            t_img, t_mask = img.copy(), conn.copy()
            if split in ("val", "test"):
                t_img, t_mask, ev_cut = inject_cut(t_img, t_mask, l_idx, rng, full6=full6)
                if ev_cut:
                    tampers.append(ev_cut)
                avoid = tuple(ev_cut["center"]) if ev_cut else None
                t_img, t_mask, ev_br = inject_bridge(t_img, t_mask, l_idx, rng, full6=full6, avoid_center=avoid)
                if ev_br:
                    tampers.append(ev_br)

            it_rel = f"images/{stem}_tampered.png"
            mt_rel = f"masks/{stem}_tampered.png"
            cv2.imwrite(str(out_p / it_rel), t_img)
            cv2.imwrite(str(out_p / mt_rel), t_mask)
            layers_dict[f"L{l_idx}_tampered"] = {"image": it_rel, "mask": mt_rel, "split": split}

        meta["boards"].append({
            "board_id": bid,
            "split": split,
            "layers": layers_dict,
            "tampers": tampers,
        })

    (out_p / "meta.json").write_text(json.dumps(meta, indent=2))
    counts = Counter(b["split"] for b in meta["boards"])
    layer_counts = Counter(b["split"] for b in meta["boards"] for k in b["layers"] if k.endswith("_clean"))
    n_tamp = sum(len(b["tampers"]) for b in meta["boards"])
    pct = {k: round(100.0 * cls_pixels[k] / max(total_pixels, 1), 2) for k in (0, 1, 2, 3)}
    print(
        f"Wrote {out_p}/meta.json | mode={effective_mode} | boards={dict(counts)} | "
        f"clean_layers={dict(layer_counts)} | semi_synth_tampers={n_tamp}"
    )
    print(f"  Class pixel share (%): bg={pct[0]}%, trace={pct[1]}%, pad={pct[2]}%, via={pct[3]}%")


if __name__ == "__main__":
    main()
