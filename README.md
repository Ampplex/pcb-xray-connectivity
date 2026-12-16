# Synthetic PCB X-Ray Connectivity & Tamper Benchmark

A synthetic 2-layer PCB X-ray/CT generator and topology-aware evaluation suite built to measure **electrical connectivity preservation** (`broken_rate`, `merged_rate`) alongside pixel **IoU** under thin traces, noise, PSF blur, cross-layer CT ghosting, and physical cut/bridge tampers.

## Components

- `synth_pcb.py`: Procedural 2-layer PCB generator (pads, through-hole vias, A\*-routed non-touching nets), X-ray renderer (`blur`, `noise`, `ghost`), verified cut/bridge tamper injection, board-level `train`/`val`/`test` splits, `--randomize` mode, exact `meta.json` logging, `iou()`, and `conn_metrics()`.
- `eval_protocol.py`: Board-level evaluation with cluster-bootstrap 95% CIs and paired board deltas (`paired_bootstrap`).
- `cldice_experiment.py`: Few-shot U-Net benchmark comparing `BCE + Dice` vs. `BCE + Dice + soft-clDice` at 1, 3, and 5 shots.
- `graph_tamper_pipeline.py`: Skeleton repair, multi-layer NetworkX connectivity graph extraction, clean-vs-clean calibration, and RQ3 tamper detection benchmark.
- `prepare_segpcbx.py`: Inspector and converter for PhysicalDB SegPCBX (COCO JSON) into the unified board/layer + simulated-tamper schema.
- `connectsam_lora.py`: Frozen SAM 3 (`facebook/sam3`) + LoRA + soft-clDice few-shot segmentation, prompt-only SAM 3 baseline, Hann-blended tiling, and mask export.
- `sweep_baselines.py`: Evaluates Otsu, Otsu+opening, and fixed-threshold baselines across datasets and synthetic degradation sweeps.
- `fewshot_unet.py`: Trains and evaluates 1-, 3-, and 5-shot PyTorch U-Net models (`UNetSmall`) on held-out layers.
- `eval_sam3.py`: Prompt-only SAM 3 evaluation harness supporting `facebookresearch/sam3`, Hugging Face `Sam3Model` (`transformers`), `ultralytics`, and directory evaluation (`eval_dir`).
- `eval_tampers.py`: Checks cut and bridge tamper detection/preservation against `meta.json`.
- `visualize_and_report.py`: Generates clean/tampered board overviews and pixel-gap error overlays.
- `test_synth_pcb.py`: Unit tests for `iou()`, `conn_metrics()`, byte-identical regression, split disjointness, and randomized tamper transitions.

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

# 4. Run SAM 3 prompt-only and SAM 3 + LoRA experiments
python3 connectsam_lora.py --root data_v2 --mode prompt_only --shots 1 5 10 --seeds 3 --eval_split test --out results_sam3_prompt.json
python3 connectsam_lora.py --root data_v2 --mode lora --shots 1 5 10 --seeds 3 --steps 150 --lora_r 8 --alpha 0.5 --bs 1 --eval_split test --export_pred_dir preds_sam3 --out results_sam3_lora.json

# 5. End-to-end RQ3 tamper detection on SAM 3 predictions
python3 graph_tamper_pipeline.py --root data_v2 --split test --pred_mode dir --pred_dir preds_sam3/K5_lora_plain_seed0
python3 graph_tamper_pipeline.py --root data_v2 --split test --pred_mode dir --pred_dir preds_sam3/K5_lora_cldice_seed0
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

- **Synthetic domain gap:** Boards are procedurally routed 2-layer Manhattan/45° designs rather than real CAD layouts or reconstructed 3D CT volumes (like SegPCBX).
- **Limited tamper taxonomy:** Only **trace cuts** and **bridging traces** are injected (`added via` tampers are not yet modeled).
- **SAM 3 pending checkpoint/environment:** `eval_sam3.py` is implemented and ready for `sam3` / `hf_sam3` / `ultralytics`, pending access to the gated `facebook/sam3` checkpoint and compatible GPU/runtime environment.
