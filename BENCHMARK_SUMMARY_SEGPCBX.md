# ConnectSAM SegPCBX (`pcb9`) Final Benchmark Summary

Evaluated on `3` held-out contiguous test regions (`12` clean layers, `142` nets) from the `4x4` intra-board spatial split of deduplicated 4-layer `pcb9` (`10 train / 3 val / 3 test`). All multi-seed values report `mean ± std` across `3` seeds.

## 1. Master Segmentation & Connectivity Benchmark (`test` regions)

| Shots | Method | FG IoU | Broken (%) | Merged (%) | `cp_leak` (%) | Trace IoU | Pad IoU | Via IoU | Macro IoU |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| K=0 | Otsu Threshold (binary) | 0.163 | 0.0% | 100.0% | 100.0% | N/A | N/A | N/A | N/A |
| K=1 | U-Net 4-class (plain, 300 steps) | 0.286 ± 0.202 | 6.3% ± 4.1% | 10.6% ± 7.6% | 14.9% ± 10.3% | 0.000 | 0.000 | 0.229 | 0.076 |
| K=1 | U-Net 4-class (+clDice, 300 steps) | 0.301 ± 0.214 | 5.9% ± 4.0% | 10.6% ± 6.1% | 14.2% ± 9.6% | 0.000 | 0.000 | 0.243 | 0.081 |
| K=1 | Prompt-only SAM 3 (binary) | 0.527 ± 0.041 | 3.1% ± 1.8% | 12.2% ± 0.3% | 17.8% ± 5.1% | N/A | N/A | N/A | N/A |
| K=1 | SAM 3 + LoRA (plain, tile=288) | 0.679 ± 0.168 | 5.9% ± 3.4% | 3.3% ± 0.7% | 3.6% ± 1.7% | 0.565 | 0.018 | 0.596 | 0.393 |
| K=1 | SAM 3 + LoRA (+clDice, tile=288) | 0.677 ± 0.204 | 8.2% ± 3.7% | 3.3% ± 0.7% | 2.9% ± 1.5% | 0.561 | 0.013 | 0.581 | 0.385 |
| K=5 | U-Net 4-class (plain, 300 steps) | 0.391 ± 0.040 | 4.7% ± 1.8% | 10.8% ± 2.3% | 18.5% ± 7.4% | 0.011 | 0.405 | 0.278 | 0.231 |
| K=5 | U-Net 4-class (+clDice, 300 steps) | 0.351 ± 0.044 | 5.9% ± 3.8% | 10.6% ± 3.8% | 17.9% ± 9.6% | 0.014 | 0.251 | 0.226 | 0.163 |
| K=5 | Prompt-only SAM 3 (binary) | 0.570 ± 0.018 | 3.3% ± 0.7% | 11.7% ± 0.9% | 13.5% ± 1.8% | N/A | N/A | N/A | N/A |
| K=5 | SAM 3 + LoRA (plain, tile=0) | 0.849 ± 0.021 | 3.3% ± 1.4% | 4.7% ± 1.2% | 3.9% ± 0.8% | 0.676 | 0.484 | 0.875 | 0.678 |
| K=5 | SAM 3 + LoRA (+clDice, tile=0) | 0.862 ± 0.026 | 2.8% ± 0.6% | 4.7% ± 1.7% | 3.4% ± 1.1% | 0.696 | 0.489 | 0.881 | 0.689 |
| K=5 | SAM 3 + LoRA (plain, tile=288) | 0.887 ± 0.011 | 3.5% ± 2.1% | 2.3% ± 0.3% | 2.3% ± 0.8% | 0.701 | 0.495 | 0.909 | 0.702 |
| K=5 | SAM 3 + LoRA (+clDice, tile=288) | 0.889 ± 0.012 | 3.8% ± 1.3% | 3.1% ± 0.9% | 2.2% ± 0.8% | 0.713 | 0.480 | 0.907 | 0.700 |
| K=10 | U-Net 4-class (plain, 300 steps) | 0.425 ± 0.039 | 8.5% ± 2.5% | 8.5% ± 2.0% | 7.3% ± 3.4% | 0.046 | 0.127 | 0.231 | 0.135 |
| K=10 | U-Net 4-class (+clDice, 300 steps) | 0.372 ± 0.071 | 11.5% ± 11.3% | 8.0% ± 3.5% | 10.7% ± 6.0% | 0.037 | 0.192 | 0.213 | 0.148 |
| K=10 | Prompt-only SAM 3 (binary) | 0.572 ± 0.018 | 3.5% ± 0.6% | 11.5% ± 0.3% | 13.3% ± 2.0% | N/A | N/A | N/A | N/A |
| K=10 | SAM 3 + LoRA (plain, tile=288) | 0.911 ± 0.013 | 2.6% ± 0.9% | 2.3% ± 0.3% | 1.8% ± 0.6% | 0.749 | 0.499 | 0.923 | 0.724 |
| K=10 | SAM 3 + LoRA (+clDice, tile=288) | 0.907 ± 0.008 | 3.5% ± 1.5% | 2.8% ± 0.0% | 1.4% ± 0.4% | 0.730 | 0.461 | 0.918 | 0.703 |

## 2. Tiling Ablation at `K=5` (`tile=0` Full-Frame vs. `tile=288` Tiled)

| Variant | Inference | FG IoU | Broken (%) | Merged (%) | `cp_leak` (%) | Trace / Pad / Via IoU | Macro IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 + LoRA plain | `tile=0` | 0.849 ± 0.021 | 3.3% ± 1.4% | 4.7% ± 1.2% | 3.9% ± 0.8% | 0.676 / 0.484 / 0.875 | 0.678 |
| SAM 3 + LoRA plain | `tile=288` | 0.887 ± 0.011 | 3.5% ± 2.1% | 2.3% ± 0.3% | 2.3% ± 0.8% | 0.701 / 0.495 / 0.909 | 0.702 |
| SAM 3 + LoRA +clDice | `tile=0` | 0.862 ± 0.026 | 2.8% ± 0.6% | 4.7% ± 1.7% | 3.4% ± 1.1% | 0.696 / 0.489 / 0.881 | 0.689 |
| SAM 3 + LoRA +clDice | `tile=288` | 0.889 ± 0.012 | 3.8% ± 1.3% | 3.1% ± 0.9% | 2.2% ± 0.8% | 0.713 / 0.480 / 0.907 | 0.700 |

## 3. Extra Pixel & Topology Metrics (`seed=0` test clean layers)

| Run | IoU | Dice | clDice | Betti-0 MAE |
| :--- | :---: | :---: | :---: | :---: |
| `K1_lora_plain_seed0` | 0.798 | 0.885 | 0.937 | 4.08 |
| `K1_lora_cldice_seed0` | 0.810 | 0.893 | 0.921 | 3.58 |
| `K5_lora_plain_seed0` | 0.889 | 0.941 | 0.928 | 3.00 |
| `K5_lora_cldice_seed0` | 0.875 | 0.933 | 0.932 | 3.25 |
| `K10_lora_plain_seed0` | 0.926 | 0.961 | 0.955 | 2.08 |
| `K10_lora_cldice_seed0` | 0.916 | 0.956 | 0.963 | 2.08 |

## 4. RQ3 Multi-Layer Graph Tamper Detection (`test` split, `12` bridges + `6` cuts)

| Mode / Run | Clean FA | Pad/Via Anchors | Bridge P / R / F1 | Cut P / R / F1 | Overall P / R / F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Oracle (GT Masks) | 0/3 | 47.3 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| K=1 LoRA plain | 3/3 | 57.0 | 0.333 / 0.750 / 0.462 | 0.250 / 0.167 / 0.200 | 0.323 / 0.556 / 0.408 |
| K=1 LoRA plain (+repair) | 3/3 | 57.0 | 0.273 / 0.750 / 0.400 | 0.250 / 0.167 / 0.200 | 0.270 / 0.556 / 0.364 |
| K=1 LoRA +clDice | 3/3 | 63.7 | 0.296 / 0.667 / 0.410 | 0.222 / 0.333 / 0.267 | 0.278 / 0.556 / 0.370 |
| K=1 LoRA +clDice (+repair) | 3/3 | 63.7 | 0.300 / 0.750 / 0.429 | 0.200 / 0.333 / 0.250 | 0.275 / 0.611 / 0.379 |
| K=5 LoRA plain | 3/3 | 69.3 | 0.667 / 1.000 / 0.800 | 0.400 / 0.333 / 0.364 | 0.609 / 0.778 / 0.683 |
| K=5 LoRA plain (+repair) | 3/3 | 69.3 | 0.632 / 1.000 / 0.774 | 0.400 / 0.333 / 0.364 | 0.583 / 0.778 / 0.667 |
| K=5 LoRA +clDice | 3/3 | 76.3 | 0.524 / 0.917 / 0.667 | 0.200 / 0.167 / 0.182 | 0.462 / 0.667 / 0.545 |
| K=5 LoRA +clDice (+repair) | 3/3 | 76.3 | 0.478 / 0.917 / 0.629 | 0.200 / 0.167 / 0.182 | 0.429 / 0.667 / 0.522 |
| K=10 LoRA plain | 3/3 | 87.7 | 0.579 / 0.917 / 0.710 | 0.143 / 0.167 / 0.154 | 0.462 / 0.667 / 0.545 |
| K=10 LoRA plain (+repair) | 3/3 | 87.7 | 0.579 / 0.917 / 0.710 | 0.143 / 0.167 / 0.154 | 0.462 / 0.667 / 0.545 |
| K=10 LoRA +clDice | 3/3 | 101.7 | 0.500 / 0.750 / 0.600 | 0.143 / 0.167 / 0.154 | 0.400 / 0.556 / 0.465 |
| K=10 LoRA +clDice (+repair) | 3/3 | 101.7 | 0.529 / 0.750 / 0.621 | 0.200 / 0.167 / 0.182 | 0.455 / 0.556 / 0.500 |

### Scope & Diagnostic Notes

- **Intra-board scope:** All splits are contiguous non-overlapping regions of one 4-layer SegPCBX board (`pcb9`), not cross-board generalization.

- **Negative finding on `soft-clDice`:** Across `K=1, 5, 10` (both tiled and untiled), `soft-clDice` provides no consistent improvement over plain LoRA on `pcb9`.

- **RQ3 predicted-mask caveat:** Oracle graph diff achieves `1.000` F1 (`18/18`, `0/3` clean FA), whereas predicted masks exhibit cut-blindness (`1/6` to `2/6` recall) and `3/3` clean-board false alarms when diffed against human ground-truth masks.

- **Class-preserving `--repair` ablation:** Morphological closing bridges small foreground gaps as trace pixels (`class=1`) while keeping original pad (`2`) and via (`3`) anchors intact.
