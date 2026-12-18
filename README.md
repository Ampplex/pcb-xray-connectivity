# ConnectSAM: Connectivity-Preserving Few-Shot Segmentation of PCB X-Ray Layers for Reverse Engineering and Tamper Detection

**ConnectSAM** segments printed circuit board (PCB) **traces, vias, and pads** from 2D reconstructed X-ray CT layers using frozen **SAM 3 (`facebook/sam3`)** with only **1 to 10 labeled examples**. Rather than optimizing pixel overlap alone, ConnectSAM pairs lightweight **attention LoRA adapters** (`0.24%` trainable parameters), **Hann-blended tiled inference**, and a differentiable topology-aware **`soft-clDice`** loss so extracted circuits remain **electrically connected**—then builds a **multi-layer NetworkX connectivity graph** across vias to verify net integrity and detect simulated hardware tampering.

> **Live Interactive Benchmark:** Explore held-out SegPCBX CT slices, interactive few-shot curves, tiling/pad breakdowns, and RQ3 graph tamper checks at **[connectsam.vercel.app](https://connectsam.vercel.app)** (`site/`).
>
> **Companion synthetic benchmark:** Cross-board ablations across 100 procedurally routed 2-layer PCBs (`data_v2`, showing exact `1.000` F1 tamper detection and `0/3,690` broken nets) live separately in [`BENCHMARK_SYNTHETIC.md`](BENCHMARK_SYNTHETIC.md).

---

## 1. Why ConnectSAM? (Motivation & Research Questions)

- **The Overlap-vs-Connectivity Paradox:** Reverse engineering PCBs from X-ray CT requires recovering unbroken nets and via links, yet standard **IoU** and **Dice** metrics are circuit-blind—a **1-pixel gap** severs a trace while barely moving IoU, whereas solid copper pours cause intensity thresholding (**Otsu**) to flood `100%` of copper planes.
- **Label Scarcity in Hardware Assurance:** Annotating hundreds of traces, pads, and vias per CT slice is slow, making parameter-efficient few-shot adaptation of SAM 3 (`1`–`10` shots) essential—with **electrical connectivity preservation** as the core objective.

| Research Question | What This Repository Tests |
| :--- | :--- |
| **RQ1 — Overlap vs. Connectivity** | How often does high-IoU few-shot segmentation still break or falsely merge electrical nets, or bleed into copper planes? |
| **RQ2 — Few-Shot Topology Adaptation** | Do attention LoRA adapters, Hann-blended tiling, and `soft-clDice` reduce connectivity errors with only `1`–`10` labeled shots? |
| **RQ3 — End-to-End Tamper Verification** | Can multi-layer NetworkX graphs extracted from predicted masks detect simulated trace **cuts** and **bridges** against clean calibration? |

---

## 2. How the Pipeline Works

```text
CT Layer Image ──▶ SAM 3 (Frozen) + Attention LoRA (0.24%) + Hybrid soft-clDice + Val tau
                       │
                       ▼ (288x288 Hann-Blended Tiled Inference -> 4-Class Masks: trace/pad/via/bg)
                       │
         Multi-Layer NetworkX Circuit Graph (Pad/Via Centroids + Skeleton Edges + Cross-Layer Vias)
                       │
                       ▼ (Calibrated on Clean Val Boards -> Net-Split / Net-Merge Graph Diff)
              Cut & Bridge Tamper Detection + Broken / Merged Net Circuit Metrics
```

1. **SegPCBX Data & Splitting (`prepare_segpcbx.py`):** Converts PhysicalDB **[SegPCBX](https://physicaldb.ece.ufl.edu/index.php/segpcbx-dataset/)** 6-class COCO polygons (`trace`, `pad`, `via`, `copper_plane`, `solder_ball`, `pga`) in strict z-order (`plane -> ball -> pga -> trace -> pad -> via`) into 4 conductor classes (`{0: bg, 1: trace, 2: pad, 3: via}`, saving 6-class masks separately in `masks_6class/` so copper pours don't short-circuit nets). Deduplicates `pcb9` slices into **4 unique layers** and partitions a contiguous `4x4` grid (`10 train / 3 val / 3 test`; `12` clean test layers, `142` nets).
2. **Baselines (`cldice_experiment.py`, `connectsam_lora.py`, `eval_protocol.py`):** Compares binary **Otsu**, zero-training **Prompt-only SAM 3** (`K`-shot prototype/text), 4-class **Few-Shot U-Net** (`UNetSmall`), and full-frame vs. tiled **SAM 3 + LoRA**.
3. **ConnectSAM Model (`connectsam_lora.py`):** Attaches custom PyTorch `LoRALinear` adapters (`r=8`, `1.11M / 455.14M` weights) to SAM 3's vision attention (`qkv`/`q_proj`/`v_proj`/`query`/`value`) + a local high-res CNN skip branch (`stem`), optimizing balanced 4-class Cross-Entropy (`[0.5, 2.0, 3.0, 1.5]`) + multiclass Dice + `(alpha * ramp) * soft-clDice` (`soft_skel` after `25%` warmup), with clean-val threshold tuning (`tau` in `0.35–0.65`).
4. **Graph Extraction & Optional Repair (`graph_tamper_pipeline.py`):** Builds per-layer NetworkX graphs from trace skeletons (`deg=1` terminals, `deg>=3` junctions) and `pad`/`via` centroids, linking co-located vias across layers (`merge_multilayer_graph`). Includes an optional class-preserving `--repair` ablation (`5x5` closing written as `trace=1` while preserving `pad=2` and `via=3` anchors).
5. **Tamper Simulation & Detection (`prepare_segpcbx.py`, `graph_tamper_pipeline.py`):** Injects logged image-space **trace cuts** (verified `+1` split component) and **bridging traces** (verified `-1` merged component) onto `val`/`test` regions (`12` bridges + `6` cuts on `pcb9` test), then calibrates (`match_radius`, `min_edge_len`) on clean `val` boards to separate noise from real hardware tampers.

### Evaluation Hierarchy

| Evaluation Level | Metrics Reported |
| :--- | :--- |
| **Pixel / Class** | Foreground IoU (`FG IoU`), Dice, Copper-Plane FP Leakage (`cp_leak %`), per-class IoU (`Trace`, `Pad`, `Via`, `Macro IoU`) |
| **Topology** | `clDice` (`seed=0`), connected-component count error (`Betti-0 MAE`) |
| **Circuit Connectivity** | `% Broken Nets` (GT net fragmented across `>=2` predicted components), `% Falsely Merged Nets` (predicted component overlapping `>=2` GT nets), cluster-bootstrap 95% CIs |
| **Tamper Detection (RQ3)** | Clean-board false-alarm rate (`Clean FA`), `Precision`, `Recall`, and `F1` per tamper type (`Bridge`, `Cut`, `Overall`) |

**Implementation stack:** Python, PyTorch, Hugging Face `transformers` (`Sam3Model`, `Sam3Processor`), custom PyTorch `LoRALinear` adapters, OpenCV, `scikit-image`, `scipy`, `NetworkX`, `pycocotools`, `matplotlib`, Google Colab GPU.

---

## 3. Real-World Benchmark: PhysicalDB SegPCBX (`pcb9` Intra-Board Split)

Evaluated on **3 held-out contiguous test regions** (`12` clean test layers, `142` ground-truth nets) from a **`4x4` intra-board spatial grid split** (`10 train / 3 val / 3 test` regions) of deduplicated 4-layer `pcb9` from PhysicalDB [SegPCBX](https://physicaldb.ece.ufl.edu/index.php/segpcbx-dataset/). Full metrics and CSV outputs live in [`BENCHMARK_SUMMARY_SEGPCBX.md`](BENCHMARK_SUMMARY_SEGPCBX.md), [`master_benchmark_table.csv`](figures_segpcbx/master_benchmark_table.csv), and [`results/segpcbx_v2_1/`](results/segpcbx_v2_1/).

> **Scope Note:** All `pcb9` results evaluate **intra-board regional few-shot adaptation** within one 4-layer PCB (`10/3/3` non-overlapping grid regions), **not** 16 distinct PCBs or cross-board generalization. Multi-seed rows report `mean ± std` across `3` seeds.

### 3.1 Multi-Class Segmentation, Connectivity & Copper-Plane Rejection (`test` regions)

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

### 3.2 Copper-Plane Rejection & Pad Class Bottleneck (Visual Diagnostics)

![Failure Mode 1: Copper-Plane Rejection](figures_segpcbx/overlay1_copper_plane_rejection.png)
![Failure Mode 2: Pad Class Bottleneck](figures_segpcbx/overlay2_pad_bottleneck.png)

### 3.3 Semi-Synthetic RQ3 Graph Tamper Detection & Topology Scaling (`pcb9` `seed=0`)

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

> *Diagnostic note on `overlay3`:* The semi-synthetic defect injector in `prepare_segpcbx.py` uses simple dark-spot cuts and speckled bridge edits rather than physically accurate copper-attenuation rendering (and per-subplot auto-contrast shifts column 2 brightness relative to column 1). Because the circular dark cut visually resembles a via drill hole, single-image SAM 3 + LoRA predicts a green `via` blob across the gap, keeping the net electrically connected.

### 3.4 Key Takeaways on SegPCBX (`pcb9`)
- **SAM 3 + LoRA outperforms baselines on real CT scans:** Tuning only `0.24%` of vision-encoder parameters reaches `0.911 ± 0.013` FG IoU (`1.8%` `cp_leak`) at `K=10`, whereas Otsu (`0.163` IoU, `100.0%` `cp_leak`), 300-step 4-class U-Net (`0.425` IoU), and zero-shot Prompt-only SAM 3 (`0.572` IoU, `13.3%` `cp_leak`) struggle with copper pours and CT texture.
- **Tiled inference improves precision and stability:** At `K=5`, `tile=288` raises FG IoU by `+0.038` (`0.849 → 0.887`), halves seed variance (`±0.021 → ±0.011`), and halves false merges (`4.7% → 2.3%`) relative to full-frame (`tile=0`).
- **Negative finding on `soft-clDice`:** Across `K=1, 5, 10` (both `tile=288` and `tile=0`), adding `soft-clDice` gave no consistent improvement over balanced cross-entropy plain LoRA on `pcb9`.
- **RQ3 cut-blindness, defect synthesis fidelity & clean-board FA:** While oracle GT graph diffs score `1.000` F1 (`0/3` clean FA), single-image segmentation often predicts foreground/via continuity across small simulated cuts (`1/6–2/6` cut recall). Because the semi-synthetic defect injector uses simple dark-spot and speckled edits rather than physically accurate copper-attenuation rendering, the circular dark cut in `overlay3` mimics a via drill hole—causing SAM 3 to bridge the gap as a green `via` blob—and sets up physics-informed defect synthesis as clear future work. Diffing predicted masks directly against human GT also triggers `3/3` clean-region false alarms, and class-preserving `--repair` preserves pad/via anchors (`57.0–101.7`) without lifting tamper F1.

---

## 4. Reproducing the SegPCBX Workflow (Google Colab GPU)

```bash
git clone [https://github.com/Ampplex/pcb-xray-connectivity.git](https://github.com/Ampplex/pcb-xray-connectivity.git)
cd pcb-xray-connectivity
pip install -q -U transformers accelerate huggingface_hub networkx scikit-image scipy opencv-python-headless
# Accept Meta terms on [https://huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3) and authenticate:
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
# Pass --pred_dir preds_segpcbx_final/K10_lora_plain_seed0 below as well if regenerating visual overlays (overlay1..overlay3)
python3 generate_benchmarks.py --data_root data_segpcbx --results_dir results/segpcbx_v2_1 --tamper_dir results/segpcbx_v2_1/tamper --out_dir figures_segpcbx
```

### Repository Components
- [`prepare_segpcbx.py`](prepare_segpcbx.py) — SegPCBX COCO inspector, 4-class/6-class rasterizer, `4x4` intra-board splitter, and simulated cut/bridge tamper injector.
- [`connectsam_lora.py`](connectsam_lora.py) — Frozen SAM 3 + attention `LoRALinear` + local stem + hybrid `soft-clDice` + `288x288` Hann-blended tiling + prompt-only baseline.
- [`cldice_experiment.py`](cldice_experiment.py) — 4-class few-shot U-Net (`UNetSmall`) baseline.
- [`eval_protocol.py`](eval_protocol.py) — Cluster-bootstrap CIs, net connectivity counts (`broken_rate`, `merged_rate`), `cp_leak`, and per-class IoU.
- [`graph_tamper_pipeline.py`](graph_tamper_pipeline.py) — Multi-layer NetworkX circuit graph builder, clean-board calibration, tamper detector, and `--repair` ablation.
- [`generate_benchmarks.py`](generate_benchmarks.py) — SegPCBX benchmark table, chart, and failure-overlay generator.
- [`site/`](site/) — Interactive static benchmark & CT slice explorer (`index.html`, vector SVG charts, `pcb9` quadrant viewer), live at **[connectsam.vercel.app](https://connectsam.vercel.app)**.
- Companion synthetic generator & cross-board study: [`synth_pcb.py`](synth_pcb.py), [`test_synth_pcb.py`](test_synth_pcb.py), and [`BENCHMARK_SYNTHETIC.md`](BENCHMARK_SYNTHETIC.md).

## 5. Risks, Limitations & Future Work

- **Limited real-board coverage (`pcb9` intra-board scope):** Public SegPCBX annotations covered one deduplicated 4-layer PCB (`pcb9`), so splits measure intra-board regional generalization (`10 train / 3 val / 3 test`) rather than cross-board transfer across distinct PCB designs (cross-board results across 100 synthetic PCBs are in [`BENCHMARK_SYNTHETIC.md`](BENCHMARK_SYNTHETIC.md)).
- **Weak connectivity ground truth & class imbalance:** Net connectivity ground truth is derived from human COCO annotation masks, so label noise propagates into net metrics; pads represent `~1.4%` of pixels and remain the primary per-class bottleneck (`0.499` Pad IoU vs. `0.923` Via IoU at `K=10`).
- **Semi-synthetic tampers & cut-blindness:** SegPCBX tampers (`12` bridges + `6` cuts) are image-space edits using simple dark-spot and speckled masks rather than physically accurate copper-attenuation CT rendering (`add via` and `remove pad` tampers remain future work), so RQ3 demonstrates pipeline feasibility under simulated edits rather than physically manufactured Trojans. Because circular dark cuts resemble via drill holes, single-image segmentation misses most small cuts (`1/6–2/6` cut recall, bridging gaps as green `via` blobs in `overlay3`) and triggers `3/3` clean-region false alarms when diffed directly against human GT.
- **Few-shot scope & novelty positioning:** All segmentation runs report `3` random seeds per shot count (`K=1, 5, 10`), and RQ3 tamper checks use `seed=0` predicted masks; parameter-efficient SAM adaptation builds on existing PCB X-ray SAM work, focusing novelty specifically on circuit-connectivity metrics and downstream multi-layer graph tamper verification.

### Future Work (Planned `v3` Directions)
- **Physics-informed defect synthesis & multi-board evaluation:** Replace dark-spot/speckled edits with copper-attenuation-matched bridges and realistic open-circuit cuts, and evaluate cross-board generalization beyond `pcb9`.
- **Multi-scale decoder & rare-class calibration:** Fuse coarse-to-fine SAM 3 FPN stages with pad-balanced crop sampling and per-class validation calibration to address the rare-pad bottleneck (`0.499` IoU).
- **Reference-conditioned tamper detection:** Transition RQ3 from single-image GT diffing to paired reference inspection (`pred_clean` vs. `pred_suspect` and Siamese feature differencing) with cross-layer via consistency checks to resolve cut-blindness and clean-board false alarms.
