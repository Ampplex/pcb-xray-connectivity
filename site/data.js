window.CONNECTSAM = {
  "scenes": [
    {
      "id": "c20_L1",
      "board_id": "pcb9_c20",
      "layer": 1,
      "title": "pcb9_c20 \u00b7 Layer 1 (Traces, Cut & Bridge)",
      "focus_label": "Simulated trace cut & nearby bridge",
      "has_tamper": true,
      "variants": {
        "clean": {
          "width": 499,
          "height": 475,
          "crop_box": [
            387,
            85,
            112,
            112
          ],
          "otsu_iou": 0.119,
          "otsu_cp_leak": 1.0,
          "otsu_broken": 0,
          "otsu_merged": 1,
          "gt_nets": 8,
          "clean_nets": 8,
          "px_trace": 9802,
          "px_pad": 0,
          "px_via": 12019,
          "px_plane": 107490,
          "cut_px": 0,
          "bridge_px": 0,
          "tamper_events": []
        },
        "tampered": {
          "width": 499,
          "height": 475,
          "crop_box": [
            387,
            85,
            112,
            112
          ],
          "otsu_iou": 0.119,
          "otsu_cp_leak": 1.0,
          "otsu_broken": 0,
          "otsu_merged": 1,
          "gt_nets": 8,
          "clean_nets": 8,
          "px_trace": 9827,
          "px_pad": 0,
          "px_via": 12019,
          "px_plane": 107490,
          "cut_px": 72,
          "bridge_px": 97,
          "tamper_events": [
            {
              "type": "cut",
              "layer": 1,
              "center": [
                459,
                154
              ],
              "radius": 5,
              "delta_components": 1
            },
            {
              "type": "bridge",
              "layer": 1,
              "p1": [
                458,
                128
              ],
              "p2": [
                438,
                127
              ],
              "center": [
                448.0,
                127.5
              ],
              "length_px": 20.02,
              "delta_components": -1
            }
          ]
        }
      }
    },
    {
      "id": "c30_L3",
      "board_id": "pcb9_c30",
      "layer": 3,
      "title": "pcb9_c30 \u00b7 Layer 3 (Pads, Cut & Bridge)",
      "focus_label": "Pad corner, cut gap & bridging strip",
      "has_tamper": true,
      "variants": {
        "clean": {
          "width": 499,
          "height": 477,
          "crop_box": [
            363,
            20,
            136,
            136
          ],
          "otsu_iou": 0.267,
          "otsu_cp_leak": 1.0,
          "otsu_broken": 0,
          "otsu_merged": 1,
          "gt_nets": 9,
          "clean_nets": 9,
          "px_trace": 3865,
          "px_pad": 7126,
          "px_via": 23528,
          "px_plane": 38316,
          "cut_px": 0,
          "bridge_px": 0,
          "tamper_events": []
        },
        "tampered": {
          "width": 499,
          "height": 477,
          "crop_box": [
            363,
            20,
            136,
            136
          ],
          "otsu_iou": 0.268,
          "otsu_cp_leak": 1.0,
          "otsu_broken": 0,
          "otsu_merged": 1,
          "gt_nets": 9,
          "clean_nets": 9,
          "px_trace": 3908,
          "px_pad": 7126,
          "px_via": 23528,
          "px_plane": 38316,
          "cut_px": 73,
          "bridge_px": 116,
          "tamper_events": [
            {
              "type": "cut",
              "layer": 3,
              "center": [
                467,
                127
              ],
              "radius": 5,
              "delta_components": 1
            },
            {
              "type": "bridge",
              "layer": 3,
              "p1": [
                445,
                43
              ],
              "p2": [
                467,
                55
              ],
              "center": [
                456.0,
                49.0
              ],
              "length_px": 25.06,
              "delta_components": -1
            }
          ]
        }
      }
    },
    {
      "id": "c31_L3",
      "board_id": "pcb9_c31",
      "layer": 3,
      "title": "pcb9_c31 \u00b7 Layer 3 (Dense Routing, Cut & Bridge)",
      "focus_label": "Dense traces, pads & simulated defects",
      "has_tamper": true,
      "variants": {
        "clean": {
          "width": 499,
          "height": 477,
          "crop_box": [
            363,
            54,
            136,
            136
          ],
          "otsu_iou": 0.338,
          "otsu_cp_leak": 1.0,
          "otsu_broken": 0,
          "otsu_merged": 1,
          "gt_nets": 26,
          "clean_nets": 26,
          "px_trace": 22937,
          "px_pad": 1354,
          "px_via": 34295,
          "px_plane": 78733,
          "cut_px": 0,
          "bridge_px": 0,
          "tamper_events": []
        },
        "tampered": {
          "width": 499,
          "height": 477,
          "crop_box": [
            363,
            54,
            136,
            136
          ],
          "otsu_iou": 0.338,
          "otsu_cp_leak": 1.0,
          "otsu_broken": 0,
          "otsu_merged": 1,
          "gt_nets": 26,
          "clean_nets": 26,
          "px_trace": 22995,
          "px_pad": 1354,
          "px_via": 34295,
          "px_plane": 78733,
          "cut_px": 73,
          "bridge_px": 131,
          "tamper_events": [
            {
              "type": "cut",
              "layer": 3,
              "center": [
                455,
                85
              ],
              "radius": 5,
              "delta_components": 1
            },
            {
              "type": "bridge",
              "layer": 3,
              "p1": [
                422,
                150
              ],
              "p2": [
                430,
                174
              ],
              "center": [
                426.0,
                162.0
              ],
              "length_px": 25.3,
              "delta_components": -1
            }
          ]
        }
      }
    },
    {
      "id": "c20_L3",
      "board_id": "pcb9_c20",
      "layer": 3,
      "title": "pcb9_c20 \u00b7 Layer 3 (Pad Bottleneck Region)",
      "focus_label": "Rectangular solder pad (0.499 class IoU bottleneck)",
      "has_tamper": false,
      "variants": {
        "clean": {
          "width": 499,
          "height": 475,
          "crop_box": [
            320,
            287,
            120,
            120
          ],
          "otsu_iou": 0.209,
          "otsu_cp_leak": 1.0,
          "otsu_broken": 0,
          "otsu_merged": 1,
          "gt_nets": 8,
          "clean_nets": 8,
          "px_trace": 9564,
          "px_pad": 8237,
          "px_via": 19970,
          "px_plane": 87719,
          "cut_px": 0,
          "bridge_px": 0,
          "tamper_events": []
        }
      }
    },
    {
      "id": "c20_L2",
      "board_id": "pcb9_c20",
      "layer": 2,
      "title": "pcb9_c20 \u00b7 Layer 2 (Heavy Copper Pour & Hollow Vias)",
      "focus_label": "Hollow via rings inside bright copper pour",
      "has_tamper": false,
      "variants": {
        "clean": {
          "width": 499,
          "height": 475,
          "crop_box": [
            225,
            57,
            128,
            128
          ],
          "otsu_iou": 0.067,
          "otsu_cp_leak": 1.0,
          "otsu_broken": 0,
          "otsu_merged": 1,
          "gt_nets": 7,
          "clean_nets": 7,
          "px_trace": 0,
          "px_pad": 0,
          "px_via": 12089,
          "px_plane": 115444,
          "cut_px": 0,
          "bridge_px": 0,
          "tamper_events": []
        }
      }
    }
  ],
  "segpcbx_table": [
    {
      "shots": 0,
      "method": "Otsu Threshold (binary)",
      "seeds": 1,
      "iou_mean": 0.1626,
      "iou_std": 0.0,
      "broken_pct_mean": 0.0,
      "broken_pct_std": 0.0,
      "merged_pct_mean": 100.0,
      "merged_pct_std": 0.0,
      "cp_leak_pct_mean": 100.0,
      "cp_leak_pct_std": 0.0,
      "trace_iou": null,
      "pad_iou": null,
      "via_iou": null,
      "macro_iou": null
    },
    {
      "shots": 1,
      "method": "U-Net 4-class (plain, 300 steps)",
      "seeds": 3,
      "iou_mean": 0.2865,
      "iou_std": 0.2025,
      "broken_pct_mean": 6.338,
      "broken_pct_std": 4.1464,
      "merged_pct_mean": 10.5634,
      "merged_pct_std": 7.6065,
      "cp_leak_pct_mean": 14.8944,
      "cp_leak_pct_std": 10.2849,
      "trace_iou": 0.0004,
      "pad_iou": 0.0,
      "via_iou": 0.2288,
      "macro_iou": 0.0764
    },
    {
      "shots": 1,
      "method": "U-Net 4-class (+clDice, 300 steps)",
      "seeds": 3,
      "iou_mean": 0.3006,
      "iou_std": 0.2136,
      "broken_pct_mean": 5.8685,
      "broken_pct_std": 4.0387,
      "merged_pct_mean": 10.5634,
      "merged_pct_std": 6.0852,
      "cp_leak_pct_mean": 14.1632,
      "cp_leak_pct_std": 9.6196,
      "trace_iou": 0.0,
      "pad_iou": 0.0,
      "via_iou": 0.2428,
      "macro_iou": 0.0809
    },
    {
      "shots": 1,
      "method": "Prompt-only SAM 3 (binary)",
      "seeds": 3,
      "iou_mean": 0.5267,
      "iou_std": 0.0413,
      "broken_pct_mean": 3.0516,
      "broken_pct_std": 1.8484,
      "merged_pct_mean": 12.2066,
      "merged_pct_std": 0.332,
      "cp_leak_pct_mean": 17.8278,
      "cp_leak_pct_std": 5.0614,
      "trace_iou": null,
      "pad_iou": null,
      "via_iou": null,
      "macro_iou": null
    },
    {
      "shots": 1,
      "method": "SAM 3 + LoRA (plain, tile=288)",
      "seeds": 3,
      "iou_mean": 0.679,
      "iou_std": 0.1678,
      "broken_pct_mean": 5.8685,
      "broken_pct_std": 3.3692,
      "merged_pct_mean": 3.2864,
      "merged_pct_std": 0.664,
      "cp_leak_pct_mean": 3.5593,
      "cp_leak_pct_std": 1.7312,
      "trace_iou": 0.5646,
      "pad_iou": 0.0175,
      "via_iou": 0.5961,
      "macro_iou": 0.3927
    },
    {
      "shots": 1,
      "method": "SAM 3 + LoRA (+clDice, tile=288)",
      "seeds": 3,
      "iou_mean": 0.6773,
      "iou_std": 0.204,
      "broken_pct_mean": 8.216,
      "broken_pct_std": 3.6967,
      "merged_pct_mean": 3.2864,
      "merged_pct_std": 0.664,
      "cp_leak_pct_mean": 2.9448,
      "cp_leak_pct_std": 1.5034,
      "trace_iou": 0.5607,
      "pad_iou": 0.013,
      "via_iou": 0.5811,
      "macro_iou": 0.3849
    },
    {
      "shots": 5,
      "method": "U-Net 4-class (plain, 300 steps)",
      "seeds": 3,
      "iou_mean": 0.3909,
      "iou_std": 0.0398,
      "broken_pct_mean": 4.6948,
      "broken_pct_std": 1.7566,
      "merged_pct_mean": 10.7981,
      "merged_pct_std": 2.3238,
      "cp_leak_pct_mean": 18.4684,
      "cp_leak_pct_std": 7.4346,
      "trace_iou": 0.0106,
      "pad_iou": 0.4055,
      "via_iou": 0.2781,
      "macro_iou": 0.2314
    },
    {
      "shots": 5,
      "method": "U-Net 4-class (+clDice, 300 steps)",
      "seeds": 3,
      "iou_mean": 0.3513,
      "iou_std": 0.0437,
      "broken_pct_mean": 5.8685,
      "broken_pct_std": 3.8285,
      "merged_pct_mean": 10.5634,
      "merged_pct_std": 3.7705,
      "cp_leak_pct_mean": 17.8744,
      "cp_leak_pct_std": 9.5517,
      "trace_iou": 0.0138,
      "pad_iou": 0.2509,
      "via_iou": 0.2255,
      "macro_iou": 0.1634
    },
    {
      "shots": 5,
      "method": "Prompt-only SAM 3 (binary)",
      "seeds": 3,
      "iou_mean": 0.5701,
      "iou_std": 0.0175,
      "broken_pct_mean": 3.2864,
      "broken_pct_std": 0.664,
      "merged_pct_mean": 11.7371,
      "merged_pct_std": 0.8783,
      "cp_leak_pct_mean": 13.4511,
      "cp_leak_pct_std": 1.8392,
      "trace_iou": null,
      "pad_iou": null,
      "via_iou": null,
      "macro_iou": null
    },
    {
      "shots": 5,
      "method": "SAM 3 + LoRA (plain, tile=0)",
      "seeds": 3,
      "iou_mean": 0.8489,
      "iou_std": 0.0209,
      "broken_pct_mean": 3.2864,
      "broken_pct_std": 1.447,
      "merged_pct_mean": 4.6948,
      "merged_pct_std": 1.197,
      "cp_leak_pct_mean": 3.943,
      "cp_leak_pct_std": 0.7737,
      "trace_iou": 0.6761,
      "pad_iou": 0.4839,
      "via_iou": 0.8751,
      "macro_iou": 0.6784
    },
    {
      "shots": 5,
      "method": "SAM 3 + LoRA (+clDice, tile=0)",
      "seeds": 3,
      "iou_mean": 0.8622,
      "iou_std": 0.0265,
      "broken_pct_mean": 2.8169,
      "broken_pct_std": 0.575,
      "merged_pct_mean": 4.6948,
      "merged_pct_std": 1.6599,
      "cp_leak_pct_mean": 3.4007,
      "cp_leak_pct_std": 1.1212,
      "trace_iou": 0.6963,
      "pad_iou": 0.4894,
      "via_iou": 0.8813,
      "macro_iou": 0.689
    },
    {
      "shots": 5,
      "method": "SAM 3 + LoRA (plain, tile=288)",
      "seeds": 3,
      "iou_mean": 0.8866,
      "iou_std": 0.0109,
      "broken_pct_mean": 3.5211,
      "broken_pct_std": 2.0732,
      "merged_pct_mean": 2.3474,
      "merged_pct_std": 0.332,
      "cp_leak_pct_mean": 2.2563,
      "cp_leak_pct_std": 0.7899,
      "trace_iou": 0.7009,
      "pad_iou": 0.4951,
      "via_iou": 0.9092,
      "macro_iou": 0.7017
    },
    {
      "shots": 5,
      "method": "SAM 3 + LoRA (+clDice, tile=288)",
      "seeds": 3,
      "iou_mean": 0.8888,
      "iou_std": 0.0116,
      "broken_pct_mean": 3.7559,
      "broken_pct_std": 1.3279,
      "merged_pct_mean": 3.0516,
      "merged_pct_std": 0.8783,
      "cp_leak_pct_mean": 2.1789,
      "cp_leak_pct_std": 0.7619,
      "trace_iou": 0.713,
      "pad_iou": 0.48,
      "via_iou": 0.9072,
      "macro_iou": 0.7001
    },
    {
      "shots": 10,
      "method": "U-Net 4-class (plain, 300 steps)",
      "seeds": 3,
      "iou_mean": 0.4248,
      "iou_std": 0.0394,
      "broken_pct_mean": 8.4507,
      "broken_pct_std": 2.5064,
      "merged_pct_mean": 8.4507,
      "merged_pct_std": 1.9919,
      "cp_leak_pct_mean": 7.2577,
      "cp_leak_pct_std": 3.3589,
      "trace_iou": 0.0458,
      "pad_iou": 0.127,
      "via_iou": 0.2314,
      "macro_iou": 0.1347
    },
    {
      "shots": 10,
      "method": "U-Net 4-class (+clDice, 300 steps)",
      "seeds": 3,
      "iou_mean": 0.3716,
      "iou_std": 0.0715,
      "broken_pct_mean": 11.5023,
      "broken_pct_std": 11.3018,
      "merged_pct_mean": 7.9812,
      "merged_pct_std": 3.5133,
      "cp_leak_pct_mean": 10.6514,
      "cp_leak_pct_std": 6.0466,
      "trace_iou": 0.0375,
      "pad_iou": 0.1917,
      "via_iou": 0.2134,
      "macro_iou": 0.1475
    },
    {
      "shots": 10,
      "method": "Prompt-only SAM 3 (binary)",
      "seeds": 3,
      "iou_mean": 0.5719,
      "iou_std": 0.0175,
      "broken_pct_mean": 3.5211,
      "broken_pct_std": 0.575,
      "merged_pct_mean": 11.5023,
      "merged_pct_std": 0.332,
      "cp_leak_pct_mean": 13.2616,
      "cp_leak_pct_std": 1.9981,
      "trace_iou": null,
      "pad_iou": null,
      "via_iou": null,
      "macro_iou": null
    },
    {
      "shots": 10,
      "method": "SAM 3 + LoRA (plain, tile=288)",
      "seeds": 3,
      "iou_mean": 0.9114,
      "iou_std": 0.0132,
      "broken_pct_mean": 2.5822,
      "broken_pct_std": 0.8783,
      "merged_pct_mean": 2.3474,
      "merged_pct_std": 0.332,
      "cp_leak_pct_mean": 1.7746,
      "cp_leak_pct_std": 0.5567,
      "trace_iou": 0.7495,
      "pad_iou": 0.499,
      "via_iou": 0.9229,
      "macro_iou": 0.7238
    },
    {
      "shots": 10,
      "method": "SAM 3 + LoRA (+clDice, tile=288)",
      "seeds": 3,
      "iou_mean": 0.9069,
      "iou_std": 0.0076,
      "broken_pct_mean": 3.5211,
      "broken_pct_std": 1.5213,
      "merged_pct_mean": 2.8169,
      "merged_pct_std": 0.0,
      "cp_leak_pct_mean": 1.4337,
      "cp_leak_pct_std": 0.3664,
      "trace_iou": 0.7303,
      "pad_iou": 0.4606,
      "via_iou": 0.9178,
      "macro_iou": 0.7029
    }
  ],
  "segpcbx_tamper": [
    {
      "label": "Oracle (GT Masks)",
      "is_repair": false,
      "clean_fa_boards": 0,
      "clean_boards_total": 3,
      "anchors": 47.3,
      "nodes": 165.0,
      "edges": 146.3,
      "bridge": {
        "TP": 12,
        "FP": 0,
        "FN": 0,
        "P": 1.0,
        "R": 1.0,
        "F1": 1.0
      },
      "cut": {
        "TP": 6,
        "FP": 0,
        "FN": 0,
        "P": 1.0,
        "R": 1.0,
        "F1": 1.0
      },
      "overall": {
        "TP": 18,
        "FP": 0,
        "FN": 0,
        "P": 1.0,
        "R": 1.0,
        "F1": 1.0
      }
    },
    {
      "label": "K=1 SAM 3 + LoRA (plain)",
      "is_repair": false,
      "clean_fa_boards": 3,
      "clean_boards_total": 3,
      "anchors": 57.0,
      "nodes": 235.0,
      "edges": 213.7,
      "bridge": {
        "TP": 9,
        "FP": 18,
        "FN": 3,
        "P": 0.3333333333333333,
        "R": 0.75,
        "F1": 0.46153846153846156
      },
      "cut": {
        "TP": 1,
        "FP": 3,
        "FN": 5,
        "P": 0.25,
        "R": 0.16666666666666666,
        "F1": 0.2
      },
      "overall": {
        "TP": 10,
        "FP": 21,
        "FN": 8,
        "P": 0.3225806451612903,
        "R": 0.5555555555555556,
        "F1": 0.40816326530612246
      }
    },
    {
      "label": "K=1 SAM 3 + LoRA (plain + repair)",
      "is_repair": true,
      "clean_fa_boards": 3,
      "clean_boards_total": 3,
      "anchors": 57.0,
      "nodes": 209.0,
      "edges": 190.3,
      "bridge": {
        "TP": 9,
        "FP": 24,
        "FN": 3,
        "P": 0.2727272727272727,
        "R": 0.75,
        "F1": 0.39999999999999997
      },
      "cut": {
        "TP": 1,
        "FP": 3,
        "FN": 5,
        "P": 0.25,
        "R": 0.16666666666666666,
        "F1": 0.2
      },
      "overall": {
        "TP": 10,
        "FP": 27,
        "FN": 8,
        "P": 0.2702702702702703,
        "R": 0.5555555555555556,
        "F1": 0.36363636363636365
      }
    },
    {
      "label": "K=1 SAM 3 + LoRA (+clDice)",
      "is_repair": false,
      "clean_fa_boards": 3,
      "clean_boards_total": 3,
      "anchors": 63.7,
      "nodes": 253.0,
      "edges": 229.3,
      "bridge": {
        "TP": 8,
        "FP": 19,
        "FN": 4,
        "P": 0.2962962962962963,
        "R": 0.6666666666666666,
        "F1": 0.41025641025641024
      },
      "cut": {
        "TP": 2,
        "FP": 7,
        "FN": 4,
        "P": 0.2222222222222222,
        "R": 0.3333333333333333,
        "F1": 0.26666666666666666
      },
      "overall": {
        "TP": 10,
        "FP": 26,
        "FN": 8,
        "P": 0.2777777777777778,
        "R": 0.5555555555555556,
        "F1": 0.3703703703703704
      }
    },
    {
      "label": "K=1 SAM 3 + LoRA (+clDice + repair)",
      "is_repair": true,
      "clean_fa_boards": 3,
      "clean_boards_total": 3,
      "anchors": 63.7,
      "nodes": 230.7,
      "edges": 212.3,
      "bridge": {
        "TP": 9,
        "FP": 21,
        "FN": 3,
        "P": 0.3,
        "R": 0.75,
        "F1": 0.4285714285714285
      },
      "cut": {
        "TP": 2,
        "FP": 8,
        "FN": 4,
        "P": 0.2,
        "R": 0.3333333333333333,
        "F1": 0.25
      },
      "overall": {
        "TP": 11,
        "FP": 29,
        "FN": 7,
        "P": 0.275,
        "R": 0.6111111111111112,
        "F1": 0.3793103448275862
      }
    },
    {
      "label": "K=5 SAM 3 + LoRA (plain)",
      "is_repair": false,
      "clean_fa_boards": 3,
      "clean_boards_total": 3,
      "anchors": 69.3,
      "nodes": 217.7,
      "edges": 188.0,
      "bridge": {
        "TP": 12,
        "FP": 6,
        "FN": 0,
        "P": 0.6666666666666666,
        "R": 1.0,
        "F1": 0.8
      },
      "cut": {
        "TP": 2,
        "FP": 3,
        "FN": 4,
        "P": 0.4,
        "R": 0.3333333333333333,
        "F1": 0.3636363636363636
      },
      "overall": {
        "TP": 14,
        "FP": 9,
        "FN": 4,
        "P": 0.6086956521739131,
        "R": 0.7777777777777778,
        "F1": 0.6829268292682927
      }
    },
    {
      "label": "K=5 SAM 3 + LoRA (plain + repair)",
      "is_repair": true,
      "clean_fa_boards": 3,
      "clean_boards_total": 3,
      "anchors": 69.3,
      "nodes": 205.7,
      "edges": 179.7,
      "bridge": {
        "TP": 12,
        "FP": 7,
        "FN": 0,
        "P": 0.631578947368421,
        "R": 1.0,
        "F1": 0.7741935483870968
      },
      "cut": {
        "TP": 2,
        "FP": 3,
        "FN": 4,
        "P": 0.4,
        "R": 0.3333333333333333,
        "F1": 0.3636363636363636
      },
      "overall": {
        "TP": 14,
        "FP": 10,
        "FN": 4,
        "P": 0.5833333333333334,
        "R": 0.7777777777777778,
        "F1": 0.6666666666666666
      }
    },
    {
      "label": "K=5 SAM 3 + LoRA (+clDice)",
      "is_repair": false,
      "clean_fa_boards": 3,
      "clean_boards_total": 3,
      "anchors": 76.3,
      "nodes": 229.0,
      "edges": 201.3,
      "bridge": {
        "TP": 11,
        "FP": 10,
        "FN": 1,
        "P": 0.5238095238095238,
        "R": 0.9166666666666666,
        "F1": 0.6666666666666667
      },
      "cut": {
        "TP": 1,
        "FP": 4,
        "FN": 5,
        "P": 0.2,
        "R": 0.16666666666666666,
        "F1": 0.1818181818181818
      },
      "overall": {
        "TP": 12,
        "FP": 14,
        "FN": 6,
        "P": 0.46153846153846156,
        "R": 0.6666666666666666,
        "F1": 0.5454545454545455
      }
    },
    {
      "label": "K=5 SAM 3 + LoRA (+clDice + repair)",
      "is_repair": true,
      "clean_fa_boards": 3,
      "clean_boards_total": 3,
      "anchors": 76.3,
      "nodes": 212.0,
      "edges": 187.3,
      "bridge": {
        "TP": 11,
        "FP": 12,
        "FN": 1,
        "P": 0.4782608695652174,
        "R": 0.9166666666666666,
        "F1": 0.6285714285714286
      },
      "cut": {
        "TP": 1,
        "FP": 4,
        "FN": 5,
        "P": 0.2,
        "R": 0.16666666666666666,
        "F1": 0.1818181818181818
      },
      "overall": {
        "TP": 12,
        "FP": 16,
        "FN": 6,
        "P": 0.42857142857142855,
        "R": 0.6666666666666666,
        "F1": 0.5217391304347826
      }
    },
    {
      "label": "K=10 SAM 3 + LoRA (plain)",
      "is_repair": false,
      "clean_fa_boards": 3,
      "clean_boards_total": 3,
      "anchors": 87.7,
      "nodes": 223.7,
      "edges": 204.0,
      "bridge": {
        "TP": 11,
        "FP": 8,
        "FN": 1,
        "P": 0.5789473684210527,
        "R": 0.9166666666666666,
        "F1": 0.7096774193548387
      },
      "cut": {
        "TP": 1,
        "FP": 6,
        "FN": 5,
        "P": 0.14285714285714285,
        "R": 0.16666666666666666,
        "F1": 0.15384615384615383
      },
      "overall": {
        "TP": 12,
        "FP": 14,
        "FN": 6,
        "P": 0.46153846153846156,
        "R": 0.6666666666666666,
        "F1": 0.5454545454545455
      }
    },
    {
      "label": "K=10 SAM 3 + LoRA (plain + repair)",
      "is_repair": true,
      "clean_fa_boards": 3,
      "clean_boards_total": 3,
      "anchors": 87.7,
      "nodes": 209.0,
      "edges": 190.0,
      "bridge": {
        "TP": 11,
        "FP": 8,
        "FN": 1,
        "P": 0.5789473684210527,
        "R": 0.9166666666666666,
        "F1": 0.7096774193548387
      },
      "cut": {
        "TP": 1,
        "FP": 6,
        "FN": 5,
        "P": 0.14285714285714285,
        "R": 0.16666666666666666,
        "F1": 0.15384615384615383
      },
      "overall": {
        "TP": 12,
        "FP": 14,
        "FN": 6,
        "P": 0.46153846153846156,
        "R": 0.6666666666666666,
        "F1": 0.5454545454545455
      }
    },
    {
      "label": "K=10 SAM 3 + LoRA (+clDice)",
      "is_repair": false,
      "clean_fa_boards": 3,
      "clean_boards_total": 3,
      "anchors": 101.7,
      "nodes": 367.7,
      "edges": 348.7,
      "bridge": {
        "TP": 9,
        "FP": 9,
        "FN": 3,
        "P": 0.5,
        "R": 0.75,
        "F1": 0.6
      },
      "cut": {
        "TP": 1,
        "FP": 6,
        "FN": 5,
        "P": 0.14285714285714285,
        "R": 0.16666666666666666,
        "F1": 0.15384615384615383
      },
      "overall": {
        "TP": 10,
        "FP": 15,
        "FN": 8,
        "P": 0.4,
        "R": 0.5555555555555556,
        "F1": 0.46511627906976744
      }
    },
    {
      "label": "K=10 SAM 3 + LoRA (+clDice + repair)",
      "is_repair": true,
      "clean_fa_boards": 3,
      "clean_boards_total": 3,
      "anchors": 101.7,
      "nodes": 237.3,
      "edges": 220.7,
      "bridge": {
        "TP": 9,
        "FP": 8,
        "FN": 3,
        "P": 0.5294117647058824,
        "R": 0.75,
        "F1": 0.6206896551724139
      },
      "cut": {
        "TP": 1,
        "FP": 4,
        "FN": 5,
        "P": 0.2,
        "R": 0.16666666666666666,
        "F1": 0.1818181818181818
      },
      "overall": {
        "TP": 10,
        "FP": 12,
        "FN": 8,
        "P": 0.45454545454545453,
        "R": 0.5555555555555556,
        "F1": 0.5
      }
    }
  ],
  "segpcbx_extra_topo": {
    "K1_lora_plain_seed0": {
      "iou": 0.7976,
      "dice": 0.885,
      "cldice": 0.9372,
      "betti0_mae": 4.083
    },
    "K1_lora_cldice_seed0": {
      "iou": 0.8096,
      "dice": 0.8934,
      "cldice": 0.9212,
      "betti0_mae": 3.583
    },
    "K5_lora_plain_seed0": {
      "iou": 0.889,
      "dice": 0.9409,
      "cldice": 0.9276,
      "betti0_mae": 3.0
    },
    "K5_lora_cldice_seed0": {
      "iou": 0.8748,
      "dice": 0.9328,
      "cldice": 0.9317,
      "betti0_mae": 3.25
    },
    "K10_lora_plain_seed0": {
      "iou": 0.9263,
      "dice": 0.9614,
      "cldice": 0.9551,
      "betti0_mae": 2.083
    },
    "K10_lora_cldice_seed0": {
      "iou": 0.9159,
      "dice": 0.9555,
      "cldice": 0.9625,
      "betti0_mae": 2.083
    }
  },
  "synthetic_v2": {
    "dataset": "data_v2",
    "segmentation": {
      "sam3_prompt_only": {
        "runs": {
          "K1_prompt_only": {
            "n_seeds": 3,
            "iou_mean": 0.2824,
            "iou_std": 0.0057,
            "broken_pct_mean": 8.46,
            "broken_pct_std": 1.22,
            "merged_pct_mean": 13.66
          },
          "K5_prompt_only": {
            "n_seeds": 3,
            "iou_mean": 0.2779,
            "iou_std": 0.0041,
            "broken_pct_mean": 7.32,
            "broken_pct_std": 1.38,
            "merged_pct_mean": 13.66
          },
          "K10_prompt_only": {
            "n_seeds": 3,
            "iou_mean": 0.2791,
            "iou_std": 0.0028,
            "broken_pct_mean": 7.15,
            "broken_pct_std": 1.28,
            "merged_pct_mean": 13.82
          }
        },
        "thresholds": {}
      },
      "unet_baseline": {
        "runs": {
          "K1_bce_dice": {
            "n_seeds": 5,
            "iou_mean": 0.9485,
            "iou_std": 0.0359,
            "broken_pct_mean": 10.54,
            "broken_pct_std": 18.26,
            "merged_pct_mean": 0.0
          },
          "K1_bce_dice_cldice": {
            "n_seeds": 5,
            "iou_mean": 0.9502,
            "iou_std": 0.0305,
            "broken_pct_mean": 10.24,
            "broken_pct_std": 17.88,
            "merged_pct_mean": 0.0
          },
          "K5_bce_dice": {
            "n_seeds": 5,
            "iou_mean": 0.964,
            "iou_std": 0.0038,
            "broken_pct_mean": 4.49,
            "broken_pct_std": 4.51,
            "merged_pct_mean": 0.0
          },
          "K5_bce_dice_cldice": {
            "n_seeds": 5,
            "iou_mean": 0.9632,
            "iou_std": 0.0035,
            "broken_pct_mean": 4.29,
            "broken_pct_std": 3.97,
            "merged_pct_mean": 0.0
          },
          "K10_bce_dice": {
            "n_seeds": 5,
            "iou_mean": 0.9714,
            "iou_std": 0.0059,
            "broken_pct_mean": 1.95,
            "broken_pct_std": 1.6,
            "merged_pct_mean": 0.0
          },
          "K10_bce_dice_cldice": {
            "n_seeds": 5,
            "iou_mean": 0.9698,
            "iou_std": 0.0055,
            "broken_pct_mean": 1.95,
            "broken_pct_std": 1.6,
            "merged_pct_mean": 0.0
          }
        },
        "thresholds": {}
      },
      "sam3_lora_v1_fullboard": {
        "runs": {
          "K1_lora_plain": {
            "n_seeds": 3,
            "iou_mean": 0.7662,
            "iou_std": 0.1174,
            "broken_pct_mean": 0.16,
            "broken_pct_std": 0.23,
            "merged_pct_mean": 0.16
          },
          "K1_lora_cldice": {
            "n_seeds": 3,
            "iou_mean": 0.7611,
            "iou_std": 0.1184,
            "broken_pct_mean": 0.16,
            "broken_pct_std": 0.23,
            "merged_pct_mean": 0.16
          },
          "K5_lora_plain": {
            "n_seeds": 3,
            "iou_mean": 0.8519,
            "iou_std": 0.0204,
            "broken_pct_mean": 0.16,
            "broken_pct_std": 0.23,
            "merged_pct_mean": 0.0
          },
          "K5_lora_cldice": {
            "n_seeds": 3,
            "iou_mean": 0.84,
            "iou_std": 0.0143,
            "broken_pct_mean": 0.16,
            "broken_pct_std": 0.23,
            "merged_pct_mean": 0.0
          },
          "K10_lora_plain": {
            "n_seeds": 3,
            "iou_mean": 0.8829,
            "iou_std": 0.0101,
            "broken_pct_mean": 0.16,
            "broken_pct_std": 0.23,
            "merged_pct_mean": 0.0
          },
          "K10_lora_cldice": {
            "n_seeds": 3,
            "iou_mean": 0.869,
            "iou_std": 0.0276,
            "broken_pct_mean": 0.16,
            "broken_pct_std": 0.23,
            "merged_pct_mean": 0.0
          }
        },
        "thresholds": {}
      },
      "sam3_lora_v2_tiled_calib": {
        "runs": {
          "K1_lora_plain": {
            "n_seeds": 3,
            "iou_mean": 0.8723,
            "iou_std": 0.0694,
            "broken_pct_mean": 0.0,
            "broken_pct_std": 0.0,
            "merged_pct_mean": 0.16
          },
          "K1_lora_cldice": {
            "n_seeds": 3,
            "iou_mean": 0.8705,
            "iou_std": 0.0664,
            "broken_pct_mean": 0.0,
            "broken_pct_std": 0.0,
            "merged_pct_mean": 0.16
          },
          "K5_lora_plain": {
            "n_seeds": 3,
            "iou_mean": 0.9403,
            "iou_std": 0.0148,
            "broken_pct_mean": 0.0,
            "broken_pct_std": 0.0,
            "merged_pct_mean": 0.0
          },
          "K5_lora_cldice": {
            "n_seeds": 3,
            "iou_mean": 0.9467,
            "iou_std": 0.0022,
            "broken_pct_mean": 0.0,
            "broken_pct_std": 0.0,
            "merged_pct_mean": 0.0
          },
          "K10_lora_plain": {
            "n_seeds": 3,
            "iou_mean": 0.9591,
            "iou_std": 0.0032,
            "broken_pct_mean": 0.0,
            "broken_pct_std": 0.0,
            "merged_pct_mean": 0.0
          },
          "K10_lora_cldice": {
            "n_seeds": 3,
            "iou_mean": 0.9522,
            "iou_std": 0.0052,
            "broken_pct_mean": 0.0,
            "broken_pct_std": 0.0,
            "merged_pct_mean": 0.0
          }
        },
        "thresholds": {
          "K1_lora_plain": [
            0.4,
            0.65,
            0.65
          ],
          "K1_lora_cldice": [
            0.35,
            0.65,
            0.65
          ],
          "K5_lora_plain": [
            0.45,
            0.65,
            0.65
          ],
          "K5_lora_cldice": [
            0.65,
            0.65,
            0.65
          ],
          "K10_lora_plain": [
            0.65,
            0.65,
            0.65
          ],
          "K10_lora_cldice": [
            0.65,
            0.65,
            0.65
          ]
        }
      }
    },
    "tamper_detection": {
      "K10_lora_cldice_seed0": {
        "clean_fa_rate": 0.0,
        "bridge_f1": 1.0,
        "cut_f1": 1.0,
        "overall_f1": 1.0,
        "avg_nodes": 26.1,
        "avg_edges": 15.8
      },
      "K10_lora_plain_seed0": {
        "clean_fa_rate": 0.0,
        "bridge_f1": 1.0,
        "cut_f1": 0.889,
        "overall_f1": 0.947,
        "avg_nodes": 25.9,
        "avg_edges": 15.7
      },
      "K1_lora_cldice_seed0": {
        "clean_fa_rate": 5.0,
        "bridge_f1": 0.976,
        "cut_f1": 0.889,
        "overall_f1": 0.935,
        "avg_nodes": 25.9,
        "avg_edges": 15.5
      },
      "K1_lora_plain_seed0": {
        "clean_fa_rate": 5.0,
        "bridge_f1": 0.976,
        "cut_f1": 0.889,
        "overall_f1": 0.935,
        "avg_nodes": 26.5,
        "avg_edges": 15.9
      },
      "K5_lora_cldice_seed0": {
        "clean_fa_rate": 0.0,
        "bridge_f1": 1.0,
        "cut_f1": 0.919,
        "overall_f1": 0.961,
        "avg_nodes": 27.2,
        "avg_edges": 17.0
      },
      "K5_lora_cldice_seed0_repair": {
        "clean_fa_rate": 0.0,
        "bridge_f1": 1.0,
        "cut_f1": 0.919,
        "overall_f1": 0.961,
        "avg_nodes": 27.1,
        "avg_edges": 16.9
      },
      "K5_lora_plain_seed0": {
        "clean_fa_rate": 0.0,
        "bridge_f1": 1.0,
        "cut_f1": 0.889,
        "overall_f1": 0.947,
        "avg_nodes": 25.8,
        "avg_edges": 15.3
      },
      "oracle": {
        "clean_fa_rate": 0.0,
        "bridge_f1": 1.0,
        "cut_f1": 1.0,
        "overall_f1": 1.0,
        "avg_nodes": 24.1,
        "avg_edges": 13.8
      },
      "otsu": {
        "clean_fa_rate": 85.0,
        "bridge_f1": 0.011,
        "cut_f1": 0.462,
        "overall_f1": 0.014,
        "avg_nodes": 7894.7,
        "avg_edges": 6800.7
      }
    }
  }
};
