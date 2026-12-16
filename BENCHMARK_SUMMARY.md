# ConnectSAM Benchmark Summary (`data_v2`)

## 1. Upgraded SAM 3 + LoRA (288x288 Tiled + Warmup + Val-Calibrated `tau`)

| Variant | Mean IoU | Broken Nets (%) | Merged Nets (%) |
| :--- | :---: | :---: | :---: |
| `K1_lora_plain` | `0.872 ± 0.069` | `0.00% ± 0.00%` | `0.16%` |
| `K1_lora_cldice` | `0.871 ± 0.066` | `0.00% ± 0.00%` | `0.16%` |
| `K5_lora_plain` | `0.940 ± 0.015` | `0.00% ± 0.00%` | `0.00%` |
| `K5_lora_cldice` | `0.947 ± 0.002` | `0.00% ± 0.00%` | `0.00%` |
| `K10_lora_plain` | `0.959 ± 0.003` | `0.00% ± 0.00%` | `0.00%` |
| `K10_lora_cldice` | `0.952 ± 0.005` | `0.00% ± 0.00%` | `0.00%` |

## 2. End-to-End RQ3 Graph Tamper Detection (`test` Split)

| Model | Clean FA | Bridge F1 | Cut F1 | Overall F1 | Avg Graph (N / E) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `K10_lora_cldice_seed0` | `0.0%` | `1.000` | `1.000` | **`1.000`** | `26.1 / 15.8` |
| `K10_lora_plain_seed0` | `0.0%` | `1.000` | `0.889` | **`0.947`** | `25.9 / 15.7` |
| `K1_lora_cldice_seed0` | `5.0%` | `0.976` | `0.889` | **`0.935`** | `25.9 / 15.5` |
| `K1_lora_plain_seed0` | `5.0%` | `0.976` | `0.889` | **`0.935`** | `26.5 / 15.9` |
| `K5_lora_cldice_seed0` | `0.0%` | `1.000` | `0.919` | **`0.961`** | `27.2 / 17.0` |
| `K5_lora_cldice_seed0_repair` | `0.0%` | `1.000` | `0.919` | **`0.961`** | `27.1 / 16.9` |
| `K5_lora_plain_seed0` | `0.0%` | `1.000` | `0.889` | **`0.947`** | `25.8 / 15.3` |
| `oracle` | `0.0%` | `1.000` | `1.000` | **`1.000`** | `24.1 / 13.8` |
| `otsu` | `85.0%` | `0.011` | `0.462` | **`0.014`** | `7894.7 / 6800.7` |

## 3. Real-World `SegPCBX` Benchmark
- *Pending `SegPCBX` download and `prepare_segpcbx.py` run (`--num_classes 4 --alpha 0.75 --skel_iters 6`).*
