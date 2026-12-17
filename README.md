# ConnectSAM: Topology-Aware Few-Shot PCB X-Ray Segmentation & Connectivity Benchmark

ConnectSAM adapts frozen **SAM 3 (`facebook/sam3`)** via LoRA adapters (`0.24%` trainable weights) and multi-layer NetworkX circuit-graph verification to measure **electrical connectivity preservation** (`broken_rate`, `merged_rate`, `cp_leak`) alongside **pixel IoU** on real micro-CT X-ray PCB scans from PhysicalDB **[SegPCBX](https://physicaldb.ece.ufl.edu/index.php/segpcbx-dataset/)**.

> **Companion synthetic benchmark:** Cross-board ablations on 100 procedurally routed 2-layer PCBs (`data_v2`) are documented separately in [`BENCHMARK_SYNTHETIC.md`](BENCHMARK_SYNTHETIC.md).

## Components

- `prepare_segpcbx.py`: Inspector and converter for PhysicalDB SegPCBX (COCO JSON) into the unified 4-class connectivity schema (`trace / pad / via` + separate 6-class masks with copper planes/balls/PGAs) + `4x4` intra-board split and semi-synthetic image-space tamper edits.
- `connectsam_lora.py`: ConnectSAM v2.1 — frozen SAM 3 (`facebook/sam3`) + 64 LoRA layers (`0.24%` trainable), balanced 4-class cross-entropy `[0.5, 2.0, 3.0, 1.5]`, optional `soft-clDice`, linear LR warmup + cosine schedule, Hann-blended tiled inference, val threshold calibration, prompt-only SAM 3 baseline, and mask export.
- `cldice_experiment.py`: 4-class few-shot U-Net (`UNetSmall`) baseline comparing `BCE/CE + Dice` vs. `+soft-clDice`.
- `eval_protocol.py`: Board-level evaluation computing cluster-bootstrap 95% CIs, conductor connectivity (`broken_rate`, `merged_rate`), copper-plane FP leakage (`cp_leak`), and per-class IoU (`trace`, `pad`, `via`, `macro_fg`).
- `graph_tamper_pipeline.py`: Component-aware multi-layer NetworkX connectivity graph extraction (trace junctions, endpoints, and SegPCBX pad/via anchors), net-split/merge + selective endpoint tamper detection, clean-board validation calibration, `--out` JSON export, and class-preserving `--repair`.
- `generate_benchmarks.py`: Reproduces the SegPCBX benchmark CSV/Markdown tables, charts, and visual failure overlays under [`figures_segpcbx/`](figures_segpcbx/).
- `synth_pcb.py` & `test_synth_pcb.py`: Companion procedural 2-layer PCB X-ray generator and connectivity test suite (see [`BENCHMARK_SYNTHETIC.md`](BENCHMARK_SYNTHETIC.md)).

## Real-World Benchmark: PhysicalDB SegPCBX (`pcb9` Intra-Board Split)

Evaluated on **3 held-out contiguous test regions** (`12` clean test layers, `142` ground-truth nets) from a **`4x4` intra-board spatial grid split** (`10 train / 3 val / 3 test` regions) of deduplicated 4-layer `pcb9` from PhysicalDB [SegPCBX](https://physicaldb.ece.ufl.edu/index.php/segpcbx-dataset/). Full metrics and CSV outputs live in [`BENCHMARK_SUMMARY_SEGPCBX.md`](BENCHMARK_SUMMARY_SEGPCBX.md), [`master_benchmark_table.csv`](figures_segpcbx/master_benchmark_table.csv), and [`results/segpcbx_v2_1/`](results/segpcbx_v2_1/).

> **Scope Note:** All `pcb9` results evaluate **intra-board regional few-shot adaptation** within one 4-layer PCB (`10/3/3` non-overlapping grid regions), **not** 16 distinct PCBs or cross-board generalization. Multi-seed rows report `mean ± std` across `3` seeds.

### 1. Multi-Class Segmentation, Connectivity & Copper-Plane Rejection (`test` regions)

| Shots | Method | FG IoU | Broken (%) | Merged (%) | `cp_leak` (%) | Trace / Pad / Via IoU | Macro IoU |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `K=0` | **Otsu Threshold** (binary) | `0.163` | `0.0%` | `100.0%` | `100.0%` | `N/A` | `N/A` |
| `K=1` | **U-Net 4-class** (plain, 300 steps) | `0.286 ± 0.202` | `6.3% ± 4.1%` | `10.6% ± 7.6%` | `14.9% ± 10.3%` | `0.000 / 0.000 / 0.229` | `0.076` |
| `K=1` | **Prompt-only SAM 3** (binary) | `0.527 ± 0.041` | `3.1% ± 1.8%` | `12.2% ± 0.3%` | `17.8% ± 5.1%` | `N/A` | `N/A` |
| `K=1` | **SAM 3 + LoRA** (plain, `tile=288`) | `0.679 ± 0.168` | `5.9% ± 3.4%` | `3.3% ± 0.7%` | `3.6% ± 1.7%` | `0.565 / 0.018 / 0.596` | `0.393` |
| `K=1` | **SAM 3 + LoRA** (`+clDice`, `tile=288`) | `0.677 ± 0.204` | `8.2% ± 3.7%` | `3.3% ± 0.7%` | `2.9% ± 1.5%` | `0.561 / 0.013 / 0.581` | `0.385` |
| `K=5` | **U-Net 4-class** (plain, 300 steps) | `0.391 ± 0.040` | `4.7% ± 1.8%` | `10.8% ± 2.3%` | `18.5% ± 7.4%` | `0.011 / 0.405 / 0.278` | `0.231` |
| `K=5` | **Prompt-only SAM 3** (binary) | `0.570 ± 0.018` | `3.3% ± 0.7%` | `11.7% ± 0.9%` | `13.5% ± 1.8%` | `N/A` | `N/A` |
| `K=5` | **SAM 3 + LoRA** (plain, `tile=0`) | `0.849 ± 0.021` | `3.3% ± 1.4%` | `4.7% ± 1.2%` | `3.9% ± 0.8%` | `0.676 / 0.484 / 0.875` | `0.678` |
| `K=5` | **SAM 3 + LoRA** (plain, `tile=288`) | `0.887 ± 0.011` | `3.5% ± 2.1%` | **`2.3% ± 0.3%`** | `2.3% ± 0.8%` | `0.701 / 0.495 / 0.909` | `0.702` |
| `K=5` | **SAM 3 + LoRA** (`+clDice`, `tile=288`) | `0.889 ± 0.012` | `3.8% ± 1.3%` | `3.1% ± 0.9%` | `2.2% ± 0.8%` | `0.713 / 0.480 / 0.907` | `0.700` |
| `K=10` | **U-Net 4-class** (plain, 300 steps) | `0.425 ± 0.039` | `8.5% ± 2.5%` | `8.5% ± 2.0%` | `7.3% ± 3.4%` | `0.046 / 0.127 / 0.231` | `0.135` |
| `K=10` | **U-Net 4-class** (`+clDice`, 300 steps) | `0.372 ± 0.071` | `11.5% ± 11.3%` | `8.0% ± 3.5%` | `10.7% ± 6.0%` | `0.037 / 0.192 / 0.213` | `0.148` |
| `K=10` | **Prompt-only SAM 3** (binary) | `0.572 ± 0.018` | `3.5% ± 0.6%` | `11.5% ± 0.3%` | `13.3% ± 2.0%` | `N/A` | `N/A` |
| `K=10` | **SAM 3 + LoRA** (plain, `tile=288`) | **`0.911 ± 0.013`** | **`2.6% ± 0.9%`** | **`2.3% ± 0.3%`** | `1.8% ± 0.6%` | **`0.749 / 0.499 / 0.923`** | **`0.724`** |
| `K=10` | **SAM 3 + LoRA** (`+clDice`, `tile=288`) | `0.907 ± 0.008` | `3.5% ± 1.5%` | `2.8% ± 0.0%` | **`1.4% ± 0.4%`** | `0.730 / 0.461 / 0.918` | `0.703` |

![SegPCBX Overlap vs. Circuit Connectivity](figures_segpcbx/fig1_iou_vs_connectivity.png)
![SegPCBX Few-Shot Scaling and Copper-Plane Rejection](figures_segpcbx/fig2_few_shot_scaling.png)
![SegPCBX Per-Class IoU and K=5 Tiling Ablation](figures_segpcbx/fig3_per_class_and_tiling.png)

### 2. Copper-Plane Rejection & Pad Class Bottleneck (Visual Diagnostics)

![Failure Mode 1: Copper-Plane Rejection](figures_segpcbx/overlay1_copper_plane_rejection.png)
![Failure Mode 2: Pad Class Bottleneck](figures_segpcbx/overlay2_pad_bottleneck.png)

### 3. Semi-Synthetic RQ3 Graph Tamper Detection & Topology Scaling (`pcb9` `seed=0`)

Evaluated on `12` simulated bridges and `6` simulated cuts across the `3` held-out test regions (`12` clean layers). On clean test layers at `seed=0`, `K=10` SAM 3 + LoRA plain reaches **`0.926` IoU / `0.961` Dice / `0.955` clDice / `2.08` Betti-0 MAE** (vs. `0.798` / `0.885` / `0.937` / `4.08` at `K=1`).

| Mode / Run | Clean FA | Pad/Via Anchors | Bridge (`P / R / F1`) | Cut (`P / R / F1`) | Overall (`P / R / F1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Oracle (GT Masks)** | **`0/3`** | `47.3` | **`1.000 / 1.000 / 1.000`** | **`1.000 / 1.000 / 1.000`** | **`1.000 / 1.000 / 1.000`** |
| **`K=1` LoRA plain** (`norepair` / `+repair`) | `3/3` | `57.0` | `0.333 / 0.750 / 0.462` (`0.400`) | `0.250 / 0.167 / 0.200` | `0.323 / 0.556 / 0.408` (`0.364`) |
| **`K=1` LoRA `+clDice`** (`norepair` / `+repair`) | `3/3` | `63.7` | `0.296 / 0.667 / 0.410` (`0.429`) | `0.222 / 0.333 / 0.267` (`0.250`) | `0.278 / 0.556 / 0.370` (`0.379`) |
| **`K=5` LoRA plain** (`norepair` / `+repair`) | `3/3` | `69.3` | **`0.667 / 1.000 / 0.800`** (`0.774`) | `0.400 / 0.333 / 0.364` | **`0.609 / 0.778 / 0.683`** (`0.667`) |
| **`K=5` LoRA `+clDice`** (`norepair` / `+repair`) | `3/3` | `76.3` | `0.524 / 0.917 / 0.667` (`0.629`) | `0.200 / 0.167 / 0.182` | `0.462 / 0.667 / 0.545` (`0.522`) |
| **`K=10` LoRA plain** (`norepair` / `+repair`) | `3/3` | `87.7` | `0.579 / 0.917 / 0.710` | `0.143 / 0.167 / 0.154` | `0.462 / 0.667 / 0.545` |
| **`K=10` LoRA `+clDice`** (`norepair` / `+repair`) | `3/3` | `101.7` | `0.500 / 0.750 / 0.600` (`0.621`) | `0.143 / 0.167 / 0.154` (`0.182`) | `0.400 / 0.556 / 0.465` (`0.500`) |

![SegPCBX RQ3 Tamper Detection and Topology Metrics](figures_segpcbx/fig4_rq3_tamper_and_topology.png)
![Failure Mode 3: Single-Image Cut-Blindness vs. Bridge Visibility](figures_segpcbx/overlay3_tamper_cut_vs_bridge.png)

**Honest Findings & Limitations on SegPCBX (`pcb9`):**
- **SAM 3 + LoRA beats baselines sharply on real CT scans:** Tuning only `0.24%` (`1.11M / 455.14M`) of vision-encoder parameters reaches `0.911 ± 0.013` FG IoU (`1.8%` `cp_leak`) at `K=10`, whereas Otsu (`0.163` IoU, `100.0%` `cp_leak`), 300-step 4-class U-Net (`0.425` IoU), and zero-shot Prompt-only SAM 3 (`0.572` IoU, `13.3%` `cp_leak`) struggle with copper pours and beam-hardening texture.
- **Tiled inference matters:** At `K=5`, `tile=288` improves FG IoU by `+0.038` (`0.849 → 0.887`), halves seed variance (`±0.021 → ±0.011`), and halves false merges (`4.7% → 2.3%`) relative to `tile=0`.
- **Negative finding on `soft-clDice`:** Across `K=1, 5, 10` (both `tile=288` and `tile=0`), adding `soft-clDice` gave no consistent improvement over plain balanced-CE LoRA on `pcb9`.
- **Single-image cut-blindness & clean FA in predicted-mask RQ3:** While oracle GT graph diffs score `1.000` F1 (`0/3` clean FA), single-image segmentation tends to inpaint over small simulated cuts (`1/6–2/6` cut recall) and diffing predicted masks directly against human GT triggers `3/3` clean-region false alarms; class-preserving `--repair` preserves pad/via anchors (`57.0–101.7`) without lifting tamper F1.

---

## Reproducing the SegPCBX Workflow (Google Colab GPU)

```bash
git clone https://github.com/Ampplex/pcb-xray-connectivity.git
cd pcb-xray-connectivity
pip install -q -U transformers accelerate huggingface_hub networkx scikit-image scipy opencv-python-headless
# Accept Meta terms on https://huggingface.co/facebook/sam3 and authenticate:
python3 -c "from huggingface_hub import login; login()"

# 1. Inspect & convert PhysicalDB SegPCBX into 4-class intra-board 4x4 grid splits
python3 prepare_segpcbx.py --raw_dir /path/to/SegPCBX --inspect
python3 prepare_segpcbx.py --raw_dir /path/to/SegPCBX --out_dir data_segpcbx --split_mode intra_board --grid 4 --seed 42

# 2. Evaluate U-Net 4-class and SAM 3 Prompt-only baselines on test regions
python3 cldice_experiment.py --root data_segpcbx --eval_split test --num_classes 4 --cldice_target fg --crop_size 288 --steps 300 --shots 1 5 10 --seeds 3 --out results/segpcbx_v2_1/results_segpcbx_unet_test.json
python3 connectsam_lora.py --root data_segpcbx --mode prompt_only --shots 1 5 10 --seeds 3 --eval_split test --out results/segpcbx_v2_1/results_segpcbx_prompt_only_test.json

# 3. Train ConnectSAM v2.1 (SAM 3 + LoRA, tile=288) across K=1, 5, 10 and export predictions
python3 connectsam_lora.py --root data_segpcbx --mode lora --num_classes 4 --cldice_target fg --shots 10 --seeds 3 --steps 300 --warmup_steps 25 --skel_iters 6 --crop_size 288 --tile_size 288 --eval_split test --export_pred_dir preds_segpcbx_final --out results/segpcbx_v2_1/results_segpcbx_lora_K10_test.json

# 4. Run multi-layer NetworkX tamper detection and regenerate charts/tables
python3 graph_tamper_pipeline.py --root data_segpcbx --split test --pred_mode oracle --out results/segpcbx_v2_1/tamper/tamper_oracle.json
python3 graph_tamper_pipeline.py --root data_segpcbx --split test --pred_mode dir --pred_dir preds_segpcbx_final/K10_lora_plain_seed0 --out results/segpcbx_v2_1/tamper/tamper_K10_lora_plain_seed0_norepair.json
python3 generate_benchmarks.py --data_root data_segpcbx --results_dir results/segpcbx_v2_1 --tamper_dir results/segpcbx_v2_1/tamper --out_dir figures_segpcbx
```

> Want to run without external downloads? See [`BENCHMARK_SYNTHETIC.md`](BENCHMARK_SYNTHETIC.md) for the self-contained 100-board synthetic `data_v2` generator & cross-board benchmark.

## Known Limitations (For Writeup)

- **Intra-board regional scope:** All real CT evaluations cover contiguous `4x4` grid regions (`10 train / 3 val / 3 test`) of one deduplicated 4-layer SegPCBX board (`pcb9`), not cross-board generalization across distinct commercial PCB designs.
- **Semi-synthetic SegPCBX tampers & cut-blindness:** SegPCBX RQ3 tampers (`12` bridges + `6` cuts) are image-space edits rather than physically fabricated hardware faults, and single-image predicted masks suffer from cut-blindness (`1/6–2/6` recall) plus `3/3` clean-region false alarms vs. human GT.
- **Class imbalance & `soft-clDice` scope:** Pads represent only `~1.4%` of pixels (`0.499` Pad IoU vs. `0.923` Via IoU at `K=10`), and `soft-clDice` provided no consistent improvement over balanced cross-entropy plain LoRA on `pcb9`.
- **Seed coverage:** Segmentation metrics on `pcb9` report `3` random seeds at each shot count (`K=1, 5, 10`), while downstream RQ3 tamper detection runs use `seed=0` predicted masks.
