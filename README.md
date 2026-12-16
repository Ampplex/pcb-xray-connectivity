# Synthetic PCB X-Ray Connectivity & Tamper Benchmark

A synthetic 2-layer PCB X-ray/CT generator and topology-aware evaluation suite built to measure **electrical connectivity preservation** (`broken_rate`, `merged_rate`) alongside pixel **IoU** under thin traces, noise, PSF blur, cross-layer CT ghosting, and physical cut/bridge tampers.

## Components

- `synth_pcb.py`: Procedural 2-layer PCB generator (pads, through-hole vias, A\*-routed non-touching nets), X-ray renderer (`blur`, `noise`, `ghost`), verified cut/bridge tamper injection, board-level `train`/`val`/`test` splits, `--randomize` mode, exact `meta.json` logging, `iou()`, and `conn_metrics()`.
- `eval_protocol.py`: Board-level evaluation with cluster-bootstrap 95% CIs and paired board deltas (`paired_bootstrap`).
- `cldice_experiment.py`: Few-shot U-Net benchmark comparing `BCE + Dice` vs. `BCE + Dice + soft-clDice` at 1, 3, and 5 shots.
- `graph_tamper_pipeline.py`: Component-aware multi-layer NetworkX connectivity graph extraction (trace junctions, endpoints, and SegPCBX pad/via anchors), net-split/merge + selective endpoint tamper detection, clean-board validation calibration, `--out` export, and `--repair` ablation flag.
- `prepare_segpcbx.py`: Inspector and converter for PhysicalDB SegPCBX (COCO JSON) into the unified board/layer + simulated-tamper schema.
- `connectsam_lora.py`: ConnectSAM v2 — frozen SAM 3 (`facebook/sam3`) + LoRA + soft-clDice (binary & 4-class SegPCBX), linear LR warmup + cosine schedule (`lr=5e-4`), `256x256` Hann-blended tiled inference, val threshold calibration, prompt-only SAM 3 baseline, and mask export.
- `generate_data_v2_figures.py`: Reproduces the `data_v2` benchmark charts and NetworkX graph overlay figures under `figures/`.
- `sweep_baselines.py`: Evaluates Otsu, Otsu+opening, and fixed-threshold baselines across datasets and synthetic degradation sweeps.
- `fewshot_unet.py`: Trains and evaluates 1-, 3-, and 5-shot PyTorch U-Net models (`UNetSmall`) on held-out layers.
- `eval_sam3.py`: Prompt-only SAM 3 evaluation harness supporting `facebookresearch/sam3`, Hugging Face `Sam3Model` (`transformers`), `ultralytics`, and directory evaluation (`eval_dir`).
- `eval_tampers.py`: Checks cut and bridge tamper detection/preservation against `meta.json`.
- `visualize_and_report.py`: Generates clean/tampered board overviews and pixel-gap error overlays.
- `test_synth_pcb.py`: Unit tests for `iou()`, `conn_metrics()`, byte-identical regression, split disjointness, and randomized tamper transitions.

## Benchmark Results (`data_v2` Held-Out Test Split)

All models below are evaluated on the **20 held-out test boards** (`40` clean layers, `205` ground-truth connected components) generated with `synth_pcb.py --out data_v2 --n 100 --seed 3 --randomize` (`60` train / `20` val / `20` test boards; randomized blur `1.0–1.6`, noise `0.04–0.20`, cross-layer ghost `0.15–0.50`, per-net widths `{2, 3, 4}` px), plus **40 test tampers** (`20` cuts + `20` bridges). Stored benchmark JSONs live in [`results/data_v2/`](results/data_v2/).

### RQ1 & RQ2: Pixel IoU vs. Broken-Net Connectivity

| Method | Supervision / Setting | Mean IoU | Broken Nets % | Merged Nets % |
| :--- | :--- | :---: | :---: | :---: |
| **Otsu Thresholding** | Deterministic (`eval_protocol.py`) | `0.374` | `0.0%` (`0/205`) | `12.2%` (`25/205`) |
| **Prompt-Only SAM 3** (`facebook/sam3`) | `K=1` / `5` / `10` (3 seeds) | `0.282` / `0.278` / `0.279` | `8.46%` / `7.32%` / `7.15%` | `13.66%` / `13.66%` / `13.82%` |
| **Few-Shot U-Net (`BCE+Dice`)** | `K=1` / `5` / `10` (5 seeds) | `0.948` / `0.964` / `0.971` | `10.54%` / `4.49%` / `1.95%` | `0.00%` |
| **Few-Shot U-Net (`+clDice`)** | `K=1` / `5` / `10` (5 seeds, `alpha=0.5`) | `0.950` / `0.963` / `0.970` | `10.24%` / `4.29%` / `1.95%` | `0.00%` |
| **SAM 3 + LoRA (Full-Board, plain)** | `K=1` / `5` / `10` (3 seeds, `150` steps) | `0.766` / `0.852` / `0.883` | **`0.16%`** (`1/205` in 1/3 seeds) | `0.16%` / `0.00%` / `0.00%` |
| **SAM 3 + LoRA (Full-Board, `+clDice`)** | `K=1` / `5` / `10` (3 seeds, `alpha=0.5`) | `0.761` / `0.840` / `0.869` | **`0.16%`** (`1/205` in 1/3 seeds) | `0.16%` / `0.00%` / `0.00%` |
| **SAM 3 + LoRA (256x256 Tiled, plain)** | `K=5` (1 seed, `tile_size=256`) | **`0.962`** | **`0.00%` (`0/205`)** | **`0.00%`** |
| **SAM 3 + LoRA (256x256 Tiled, `+clDice`)** | `K=5` (1 seed, `tile_size=256`) | `0.956` | **`0.00%` (`0/205`)** | **`0.00%`** |

![Pixel IoU vs. Broken-Net Paradox and Shot Scaling](figures/fig1_rq1_iou_vs_broken.png)

**Key Takeaways (RQ1 & RQ2):**
- **The Broken-Net Paradox:** Few-shot U-Net reaches high pixel overlap (`0.948`–`0.971` IoU) yet breaks **`10.54%`** (`K=1`) to **`1.95%`** (`K=10`) of ground-truth electrical components across thin, noisy traces.
- **Prompt-only SAM 3 struggles on raw X-ray radiographs:** Without fine-tuning, zero-shot SAM 3 averages `0.278`–`0.282` IoU with `7.15%`–`8.46%` broken and `~13.7%` merged nets due to noise and cross-layer CT ghosting.
- **SAM 3 + LoRA preserves trace continuity from 1 shot:** Updating `0.24%` of vision-encoder parameters via LoRA drops broken nets to **`0.16%`** even at `K=1`, while **256x256 Hann-blended tiling at `K=5`** closes the pixel-resolution gap (`0.962` IoU, **`0.00%` broken**, **`0.00%` merged**).
- **`clDice` effect:** On `val` at 20 steps (`sanity_sam3.json`), adding `soft-clDice` eliminated `K=1` SAM 3 breaks (`2/186 = 1.08%` → `0/186 = 0.00%`). On `test` (`150` steps), SAM 3 + LoRA already saturates at `0.16%` broken (`0.00pp` paired delta), while `U-Net + clDice` shows a small paired reduction at `K=1` (`-0.29pp ± 0.59pp`) and `K=5` (`-0.20pp ± 1.00pp`).

---

### RQ3: End-to-End Graph Tamper Detection (`40` Test Tampers + `20` Clean Boards)

Calibrated on clean `val` boards (`match_radius=6.0`, `min_edge_len=8.0`):

| Mask Source | Clean-Board FA | Bridge F1 (`TP/FP/FN`) | Cut F1 (`TP/FP/FN`) | Overall F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Ground-Truth Oracle** | `0/20 (0.0%)` | `1.000` (`20/0/0`) | `1.000` (`20/0/0`) | **`1.000`** |
| **Otsu Thresholding (no repair)** | `0/20 (0.0%)` | `0.095` (`1/0/19`) | `0.261` (`3/0/17`) | `0.182` |
| **Otsu Thresholding (`--repair`)** | `0/20 (0.0%)` | `0.095` (`1/0/19`) | `0.182` (`2/0/18`) | `0.140` |
| **SAM 3 + LoRA `K=1` (plain)** | **`0/20 (0.0%)`** | **`1.000`** (`20/0/0`) | **`1.000`** (`20/0/0`) | **`1.000`** |
| **SAM 3 + LoRA `K=1` (`+clDice`)** | `0/20 (0.0%)` | `0.974` (`19/0/1`) | `1.000` (`20/0/0`) | `0.987` |
| **SAM 3 + LoRA `K=5` (plain / `+clDice`)** | `1/20 (5.0%)` | `1.000` (`20/0/0`) | `0.976` (`20/1/0`) | `0.988` |
| **SAM 3 + LoRA `K=5` (`+clDice + --repair`)** | `0/20 (0.0%)` | `1.000` (`20/0/0`) | `0.919` (`17/0/3`) | `0.961` |
| **SAM 3 + LoRA `K=10` (plain / `+clDice`)** | **`0/20 (0.0%)`** | **`1.000`** (`20/0/0`) | **`1.000`** (`20/0/0`) | **`1.000`** |

![End-to-End RQ3 Graph Tamper Detection](figures/fig2_rq3_tamper_detection.png)

> **Crucial `--repair` Ablation:** Blind post-hoc gap bridging (`repair_mask` with `max_gap_px=12.0`) accidentally closes `3` real ~8 px hardware cuts (`K=5 +clDice` Cut Recall drops from `1.000` to `0.850`), underscoring why learned connectivity from **1-shot SAM 3 + LoRA** outperforms post-processing heuristics.

---

### Multi-Layer NetworkX Circuit Graph Overlay (`board_004 L0`)

Comparison between the clean reference graph (`58 nodes, 31 edges`) and tampered prediction (`56 nodes, 30 edges`), isolating the exact severed trace break in `C1/C2`:

![NetworkX Clean vs. Tampered Graph Diff](figures/fig3_networkx_tamper_overlay.png)

> Reproduce all three plots locally after running experiments with `python3 generate_data_v2_figures.py --results-dir results/data_v2`.

## Google Colab GPU Workflow (`data_v2` & SAM 3 ConnectSAM)

```bash
git clone https://github.com/Ampplex/pcb-xray-connectivity.git
cd pcb-xray-connectivity
pip install -q -U transformers accelerate huggingface_hub networkx scikit-image scipy opencv-python-headless
# Accept Meta terms on https://huggingface.co/facebook/sam3 and authenticate:
python3 -c "from huggingface_hub import login; login()"

# 1. Generate 100 randomized boards (60 train / 20 val / 20 test)
python3 synth_pcb.py --out data_v2 --n 100 --seed 3 --randomize

# 2. Evaluate Otsu baseline & graph tamper baselines
python3 eval_protocol.py data_v2 --split val
python3 graph_tamper_pipeline.py --root data_v2 --split test --pred_mode oracle
python3 graph_tamper_pipeline.py --root data_v2 --split test --pred_mode otsu

# 3. Run 5-seed U-Net baseline vs. clDice on val
python3 cldice_experiment.py --root data_v2 --eval_split val --seeds 5 --steps 400 --shots 1 3 5 --out results_val_unet.json

# 4. Run SAM 3 prompt-only and ConnectSAM v2 (256x256 Hann tiling + val tau calibration)
python3 connectsam_lora.py --root data_v2 --mode prompt_only --shots 1 5 10 --seeds 3 --eval_split test --out results_sam3_prompt.json
python3 connectsam_lora.py --root data_v2 --mode lora --shots 1 5 10 --seeds 3 --steps 150 --lora_r 8 --alpha 0.5 --bs 1 --eval_split test --export_pred_dir preds_sam3 --out results_sam3_lora.json

# 5. End-to-end RQ3 tamper detection on SAM 3 predictions (with JSON export)
python3 graph_tamper_pipeline.py --root data_v2 --split test --pred_mode dir --pred_dir preds_sam3/K5_lora_plain_seed0 --out rq3_K5_plain.json
python3 graph_tamper_pipeline.py --root data_v2 --split test --pred_mode dir --pred_dir preds_sam3/K5_lora_cldice_seed0 --out rq3_K5_cldice.json
```

## Quickstart

```bash
# 1. Generate default 20-board dataset (80 layer images: 40 clean, 40 tampered)
python3 synth_pcb.py --out data_synth --n 20 --seed 0

# 2. Verify connectivity invariants and metrics
python3 test_synth_pcb.py

# 3. Run Otsu / fixed-threshold baselines
python3 sweep_baselines.py --data data_synth

# 4. Run 1-, 3-, and 5-shot U-Net experiments
python3 fewshot_unet.py --data data_synth --shots 1 3 5

# 5. Run SAM 3 prompt-only evaluation (requires SAM 3 package/checkpoint)
python3 eval_sam3.py --data data_synth --backend hf_sam3 --checkpoint facebook/sam3 --shots 1 3 5
```

## Empirical Findings (Observed Baselines & Few-Shot U-Net)

1. **Default setting (`data_synth`: `TW=3`, `blur=1.2`, `noise=0.06`, `ghost=0.25`) is too clean:**
   - `otsu`: IoU `0.8382`, broken `0.00%`, merged `1.25%`
   - `otsu_open`: IoU `0.8894`, broken `0.00%`, merged `0.00%`
   - `fixed (128)`: IoU `0.9204`, broken `0.00%`, merged `0.00%`
   - `U-Net (1/3/5-shot)`: IoU `0.9759` / `0.9619` / `0.9423`, broken `0.00%`, merged `0.00%`

2. **Plain Otsu / fixed threshold fails to isolate the "high IoU, broken nets" regime:**
   - At `data_synth_hard` (`TW=2`, `blur=1.2`, `noise=0.16`, `ghost=0.40`), `otsu` floods background noise (`IoU=0.0752`, `76.76%` merged), while `otsu_open` drops IoU to `0.5546` with `67.15%` broken.
   - At `data_synth_mid` (`TW=2`, `blur=1.4`, `noise=0.24`, `ghost=0.55`), `otsu` gets `IoU=0.0764` (`76.84%` merged) and `otsu_open` gets `IoU=0.5342` (`99.38%` broken).

3. **Few-Shot U-Net reveals the "high IoU, broken nets" effect under thin traces + stronger X-ray degradation:**
   - On `data_synth_hard` (`TW=2`, `noise=0.16`, `ghost=0.40`), 5-shot U-Net reaches IoU `0.8361` with `2.06%` broken (`0.00%` merged).
   - On `data_synth_mid` (`TW=2`, `blur=1.4`, `noise=0.24`, `ghost=0.55`), U-Net reaches IoU `0.7017` (1-shot), `0.7434` (3-shot), and **`0.7989` (5-shot)** with **`0.00%` merged**, yet **`16.10%` / `23.86%` / `24.19%` of ground-truth components remain broken**.
   - At `TW=1` (`data_synth_thin_mid` & `data_synth_thin`), thin 1-px traces under PSF blur lose contrast sharply and U-Net IoU drops to `0.4351`–`0.5545` with `97%`–`100%` broken components.

## Known Limitations (For Writeup)

- **Synthetic domain gap:** `data_v2` consists of procedurally routed 2-layer Manhattan/45° boards rather than real CAD layouts or reconstructed 3D CT volumes. Real CT cross-validation on **SegPCBX** is wired via `prepare_segpcbx.py` pending dataset preparation.
- **Limited synthetic tamper taxonomy:** `data_v2` injects **trace cuts** and **bridging traces** (`remove_pad` and `add_via` are additionally supported in `prepare_segpcbx.py` for SegPCBX).
- **Tiled & seed coverage:** Full-board `SAM 3 + LoRA` and `Prompt-Only SAM 3` were run across 3 seeds, `Few-Shot U-Net` across 5 seeds, and `256x256` tiled `SAM 3 + LoRA` at `K=5` (`1` seed) as a high-resolution verification run.
