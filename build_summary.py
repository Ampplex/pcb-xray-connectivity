import argparse
import json
import subprocess
from pathlib import Path
import numpy as np


def resolve_path(rel: str, results_dir: Path) -> Path:
    for cand in (results_dir / rel, Path(rel)):
        if cand.exists():
            return cand
    return results_dir / rel


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def agg_seeds(entries: list[dict]) -> dict:
    ious = [e["iou"]["est"] for e in entries]
    brks = [e["broken_rate"]["est"] * 100.0 for e in entries]
    mrgs = [e["merged_rate"]["est"] * 100.0 for e in entries]
    return {
        "n_seeds": len(entries),
        "iou_mean": round(float(np.mean(ious)), 4),
        "iou_std": round(float(np.std(ious)), 4),
        "broken_pct_mean": round(float(np.mean(brks)), 2),
        "broken_pct_std": round(float(np.std(brks)), 2),
        "merged_pct_mean": round(float(np.mean(mrgs)), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results/data_v2"))
    ap.add_argument("--skip-pin", action="store_true", help="Do not overwrite requirements_pinned.txt")
    args = ap.parse_args()

    summary = {"dataset": "data_v2", "segmentation": {}, "tamper_detection": {}}

    sources = {
        "sam3_prompt_only": resolve_path("results_test_sam3_prompt.json", args.results_dir),
        "unet_baseline": resolve_path("results_test_unet.json", args.results_dir),
        "sam3_lora_v1_fullboard": resolve_path("results_test_sam3_lora.json", args.results_dir),
        "sam3_lora_v2_tiled_calib": resolve_path("results_v2_upgraded_sam3_lora.json", args.results_dir),
    }
    for label, p in sources.items():
        data = load_json(p)
        if not data or "runs" not in data:
            continue
        summary["segmentation"][label] = {
            "runs": {k: agg_seeds(v) for k, v in data["runs"].items()},
            "thresholds": data.get("thresholds", {}),
        }

    t_dir = resolve_path("tamper_results_v2", args.results_dir)
    if t_dir.exists():
        for jf in sorted(t_dir.glob("*.json")):
            td = load_json(jf)
            gs = td.get("graph_stats", {})
            summary["tamper_detection"][jf.stem] = {
                "clean_fa_rate": round(td.get("clean_fa_rate", 0.0) * 100.0, 1),
                "bridge_f1": round(td["metrics"]["bridge"]["F1"], 3),
                "cut_f1": round(td["metrics"]["cut"]["F1"], 3),
                "overall_f1": round(td["metrics"]["overall"]["F1"], 3),
                "avg_nodes": round(gs.get("avg_nodes", 0.0), 1),
                "avg_edges": round(gs.get("avg_edges", 0.0), 1),
            }

    out_summary = args.results_dir / "metrics_summary.json" if args.results_dir.exists() else Path("metrics_summary.json")
    out_summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_summary}")

    if not args.skip_pin:
        pkgs = [
            "torch", "transformers", "accelerate", "huggingface-hub",
            "networkx", "scikit-image", "scipy", "opencv-python-headless",
            "numpy", "matplotlib",
        ]
        lines = []
        for pkg in pkgs:
            out = subprocess.run(["python3", "-m", "pip", "show", pkg], capture_output=True, text=True).stdout
            ver = next((l.split(": ", 1)[1].strip() for l in out.splitlines() if l.startswith("Version:")), None)
            if ver:
                lines.append(f"{pkg}=={ver}")
        Path("requirements_pinned.txt").write_text("\n".join(lines) + "\n")
        print("Wrote requirements_pinned.txt")

    md = ["# ConnectSAM Benchmark Summary (`data_v2`)\n"]
    v2 = summary["segmentation"].get("sam3_lora_v2_tiled_calib", {}).get("runs", {})
    if v2:
        md.append("## 1. Upgraded SAM 3 + LoRA (288x288 Tiled + Warmup + Val-Calibrated `tau`)\n")
        md.append("| Variant | Mean IoU | Broken Nets (%) | Merged Nets (%) |")
        md.append("| :--- | :---: | :---: | :---: |")
        for k, s in v2.items():
            md.append(
                f"| `{k}` | `{s['iou_mean']:.3f} ± {s['iou_std']:.3f}` | "
                f"`{s['broken_pct_mean']:.2f}% ± {s['broken_pct_std']:.2f}%` | "
                f"`{s['merged_pct_mean']:.2f}%` |"
            )
        md.append("")

    if summary["tamper_detection"]:
        md.append("## 2. End-to-End RQ3 Graph Tamper Detection (`test` Split)\n")
        md.append("| Model | Clean FA | Bridge F1 | Cut F1 | Overall F1 | Avg Graph (N / E) |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for k, t in summary["tamper_detection"].items():
            md.append(
                f"| `{k}` | `{t['clean_fa_rate']:.1f}%` | `{t['bridge_f1']:.3f}` | "
                f"`{t['cut_f1']:.3f}` | **`{t['overall_f1']:.3f}`** | "
                f"`{t['avg_nodes']} / {t['avg_edges']}` |"
            )
        md.append("")

    md.append("## 3. Real-World `SegPCBX` Benchmark\n- *Pending `SegPCBX` download and `prepare_segpcbx.py` run (`--num_classes 4 --alpha 0.75 --skel_iters 6`).*\n")
    Path("BENCHMARK_SUMMARY.md").write_text("\n".join(md))
    print("Wrote BENCHMARK_SUMMARY.md")


if __name__ == "__main__":
    main()
