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
def _estimate_bg_and_trace_stats(img: np.ndarray, mask: np.ndarray) -> tuple[float, float, float, float]:
    bg_px = img[mask == 0]
    tr_px = img[mask == 1] if (mask == 1).any() else img[mask > 0]
    bg_med = float(np.median(bg_px)) if len(bg_px) else 40.0
    bg_std = float(np.clip(np.std(bg_px), 2.0, 18.0)) if len(bg_px) else 6.0
    tr_med = float(np.median(tr_px)) if len(tr_px) else 190.0
    tr_std = float(np.clip(np.std(tr_px), 2.0, 15.0)) if len(tr_px) else 8.0
    return bg_med, bg_std, tr_med, tr_std


def inject_cut(img: np.ndarray, mask: np.ndarray, layer_idx: int, rng: np.random.Generator, radius: int = 5):
    cu = (mask > 0).astype(np.uint8)
    n_before, _ = cv2.connectedComponents(cu, connectivity=8)
    term_dil = cv2.dilate(((mask == 2) | (mask == 3)).astype(np.uint8), np.ones((15, 15), np.uint8))
    skel = skeletonize(mask == 1).astype(np.uint8)
    ys, xs = np.where((skel > 0) & (term_dil == 0))
    if len(xs) == 0:
        return img, mask, None

    order = rng.permutation(len(xs))[:80]
    _, bg_std, _, _ = _estimate_bg_and_trace_stats(img, mask)
    for idx in order:
        cx, cy = int(xs[idx]), int(ys[idx])
        m_new = mask.copy()
        inpaint_m = np.zeros_like(mask, dtype=np.uint8)
        cv2.circle(inpaint_m, (cx, cy), radius, 255, -1)
        m_new[inpaint_m > 0] = 0
        n_after, _ = cv2.connectedComponents((m_new > 0).astype(np.uint8), connectivity=8)
        if n_after >= n_before + 1:
            img_new = cv2.inpaint(img, inpaint_m, inpaintRadius=radius + 1, flags=cv2.INPAINT_TELEA)
            noise = rng.normal(0.0, bg_std * 0.4, size=img.shape)
            blended = np.clip(img_new.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            img_out = np.where(inpaint_m > 0, blended, img)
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
):
    cu = (mask > 0).astype(np.uint8)
    n_before, lab, stats, _ = cv2.connectedComponentsWithStats(cu, connectivity=8)
    valid_cids = [c for c in range(1, n_before) if stats[c, cv2.CC_STAT_AREA] >= 30]
    if len(valid_cids) < 2:
        return img, mask, None

    _, _, tr_med, tr_std = _estimate_bg_and_trace_stats(img, mask)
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
                    "center": [round(0.5 * (p1[0] + p2[0]), 1), round(0.5 * (p1[1] + p2[1]), 1)],
                    "length_px": round(d, 2),
                    "delta_components": int(n_after - n_before),
                }
                return img_out, m_new, event
    return img, mask, None


# --------------------------------------------------------------- Grouping
def infer_board_key(file_name: str) -> str:
    stem = Path(file_name).stem
    # Strip trailing slice/layer numbers like _L0, _layer03, _slice_12, _004
    cleaned = re.sub(r"([_\-]?(layer|slice|z|l)?[_\-]?\d+)$", "", stem, flags=re.IGNORECASE)
    return cleaned if cleaned else "segpcbx_board0"


def tile_quadrants(img: np.ndarray, conn: np.ndarray, full6: np.ndarray, max_dim: int = 1024):
    """If the release has very few huge slices, split into non-overlapping regions to prevent leakage."""
    H, W = img.shape
    rows = max(1, math.ceil(H / max_dim))
    cols = max(1, math.ceil(W / max_dim))
    if rows == 1 and cols == 1 and H >= 512 and W >= 512:
        rows, cols = 2, 2
    crops = []
    rh, cw = H // rows, W // cols
    for r in range(rows):
        for c in range(cols):
            y0, y1 = r * rh, (r + 1) * rh if r < rows - 1 else H
            x0, x1 = c * cw, (c + 1) * cw if c < cols - 1 else W
            crops.append((f"q{r}{c}", img[y0:y1, x0:x1], conn[y0:y1, x0:x1], full6[y0:y1, x0:x1]))
    return crops


# -------------------------------------------------------------------- Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, help="Root folder containing extracted SegPCBX dataset")
    ap.add_argument("--out_dir", default="data_segpcbx")
    ap.add_argument("--inspect", action="store_true", help="Only inspect COCO JSONs and exit")
    ap.add_argument("--balls_as_pads", action="store_true", help="Map solder balls into pad class (2)")
    ap.add_argument("--max_dim", type=int, default=1024, help="Tile images larger than max_dim")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    jsons = find_coco_jsons(raw_dir)
    assert jsons, f"No COCO JSON files found under {raw_dir}"

    file_index = {}
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp"):
        for p in raw_dir.rglob(ext):
            file_index[p.name] = p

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
            ip = resolve_image_path(raw_dir, jp, im["file_name"], file_index)
            resolutions[(im.get("height"), im.get("width"))] += 1
            records.append({
                "json": jp,
                "img_path": ip,
                "file_name": im["file_name"],
                "anns": anns_by_img[im["id"]],
                "cat_map": cat_map,
                "board_key": infer_board_key(im["file_name"]),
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

    # Build board-level entries; fall back to non-overlapping region splits if < 5 boards
    boards_raw = defaultdict(list)
    for r in valid:
        boards_raw[r["board_key"]].append(r)

    samples = []
    use_quadrant_split = len(boards_raw) < 5 and len(valid) < 10
    if use_quadrant_split:
        print("Note: Few unique boards/layers detected; splitting into non-overlapping quadrants to prevent leakage.")

    for bkey, recs in sorted(boards_raw.items()):
        recs = sorted(recs, key=lambda r: r["file_name"])
        for l_idx, r in enumerate(recs):
            img = cv2.imread(str(r["img_path"]), cv2.IMREAD_GRAYSCALE)
            assert img is not None, f"Failed reading {r['img_path']}"
            h, w = img.shape
            conn, full6 = rasterize_annotations(r["anns"], r["cat_map"], h, w, balls_as_pads=args.balls_as_pads)
            if use_quadrant_split or max(h, w) > args.max_dim:
                for qid, qi, qc, qf in tile_quadrants(img, conn, full6, max_dim=args.max_dim):
                    if (qc > 0).sum() < 50:
                        continue
                    samples.append((f"{bkey}_{qid}_L{l_idx}", 0, qi, qc, qf))
            else:
                samples.append((bkey, l_idx, img, conn, full6))

    # Group back by board_id and assign train / val / test splits (50 / 25 / 25)
    by_board = defaultdict(list)
    for bid, l_idx, img, conn, full6 in samples:
        by_board[bid].append((l_idx, img, conn, full6))

    board_ids = sorted(by_board)
    rng.shuffle(board_ids)
    n = len(board_ids)
    n_train = max(1, int(round(0.5 * n)))
    n_val = max(1, int(round(0.25 * n))) if n >= 3 else 0
    split_map = {}
    for i, bid in enumerate(board_ids):
        if i < n_train:
            split_map[bid] = "train"
        elif i < n_train + n_val:
            split_map[bid] = "val"
        else:
            split_map[bid] = "test"

    meta = {"dataset": "SegPCBX", "class_map": {"0": "bg", "1": "trace", "2": "pad", "3": "via"}, "boards": []}
    for bid in sorted(board_ids):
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

            # Generate image-space tampers for val/test boards
            t_img, t_mask = img.copy(), conn.copy()
            if split in ("val", "test"):
                t_img, t_mask, ev_cut = inject_cut(t_img, t_mask, l_idx, rng)
                if ev_cut:
                    tampers.append(ev_cut)
                t_img, t_mask, ev_br = inject_bridge(t_img, t_mask, l_idx, rng)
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
    n_tamp = sum(len(b["tampers"]) for b in meta["boards"])
    print(f"Wrote {out_p}/meta.json | boards by split: {dict(counts)} | simulated tampers: {n_tamp}")


if __name__ == "__main__":
    main()
