Benchmark on NVIDIA H100 80GB HBM3 (torch 2.14.1+cu130, onnxruntime 1.31.1, TensorRT 10.16.0.72), 2026-11-07T16:03:53; onnxruntime rows re-run 2026-11-30 with TF32 off (strict FP32). Driver 580.178.04 for the 2026-11-07 rows (job 2909089), 620.70.06 for the onnxruntime rows (job 7393505).

| component | backend | batch | p50 ms | p95 ms | items/s | peak GPU MB |
|---|---|---|---|---|---|---|
| detector | pytorch:fp32 | 1 | 4.55 | 4.59 | 219.7 | 798 |
| detector | pytorch:fp32 | 4 | 5.41 | 5.46 | 738.7 | 1042 |
| detector | pytorch:fp32 | 8 | 7.73 | 7.75 | 1035.0 | 1370 |
| detector | pytorch:fp32 | 16 | 13.86 | 13.89 | 1154.7 | 2124 |
| image_encoder | pytorch:fp32 | 1 | 23.17 | 23.20 | 43.2 | 2604 |
| image_encoder | pytorch:fp32 | 4 | 61.97 | 62.09 | 64.5 | 2750 |
| image_encoder | pytorch:fp32 | 8 | 116.65 | 116.69 | 68.6 | 2990 |
| image_encoder | pytorch:fp32 | 16 | 210.05 | 210.09 | 76.2 | 3504 |
| text_encoder | pytorch:fp32 | 1 | 8.22 | 8.24 | 121.6 | 5496 |
| text_encoder | pytorch:fp32 | 4 | 14.63 | 14.65 | 273.5 | 5496 |
| text_encoder | pytorch:fp32 | 8 | 18.17 | 18.19 | 440.3 | 5516 |
| text_encoder | pytorch:fp32 | 16 | 29.06 | 29.08 | 550.8 | 5534 |
| detector | pytorch:fp16 | 1 | 5.15 | 5.19 | 194.2 | 748 |
| detector | pytorch:fp16 | 4 | 5.98 | 6.01 | 669.1 | 872 |
| detector | pytorch:fp16 | 8 | 7.08 | 7.13 | 1130.2 | 998 |
| detector | pytorch:fp16 | 16 | 11.22 | 11.25 | 1426.3 | 1376 |
| image_encoder | pytorch:fp16 | 1 | 6.87 | 6.91 | 145.5 | 1562 |
| image_encoder | pytorch:fp16 | 4 | 9.00 | 9.03 | 444.4 | 1642 |
| image_encoder | pytorch:fp16 | 8 | 15.54 | 15.55 | 515.0 | 1752 |
| image_encoder | pytorch:fp16 | 16 | 29.66 | 29.95 | 538.7 | 1988 |
| text_encoder | pytorch:fp16 | 1 | 5.90 | 5.95 | 169.4 | 2918 |
| text_encoder | pytorch:fp16 | 4 | 5.93 | 5.97 | 674.7 | 2942 |
| text_encoder | pytorch:fp16 | 8 | 5.81 | 5.85 | 1376.6 | 2942 |
| text_encoder | pytorch:fp16 | 16 | 5.85 | 5.89 | 2734.8 | 2962 |
| detector | onnxruntime:fp32 (CUDA) | 1 | 4.01 | 4.02 | 249.5 | 1060 |
| detector | onnxruntime:fp32 (CUDA) | 4 | 7.57 | 7.59 | 528.6 | 1316 |
| detector | onnxruntime:fp32 (CUDA) | 8 | 12.33 | 12.36 | 648.9 | 1828 |
| detector | onnxruntime:fp32 (CUDA) | 16 | 22.24 | 22.35 | 719.3 | 2852 |
| image_encoder | onnxruntime:fp32 (CUDA) | 1 | 19.02 | 19.05 | 52.6 | 2726 |
| image_encoder | onnxruntime:fp32 (CUDA) | 4 | 64.51 | 64.54 | 62.0 | 3752 |
| image_encoder | onnxruntime:fp32 (CUDA) | 8 | 123.61 | 123.65 | 64.7 | 3752 |
| image_encoder | onnxruntime:fp32 (CUDA) | 16 | 236.18 | 236.24 | 67.7 | 6824 |
| text_encoder | onnxruntime:fp32 (CUDA) | 1 | 7.43 | 7.44 | 134.6 | 4776 |
| text_encoder | onnxruntime:fp32 (CUDA) | 4 | 10.49 | 10.51 | 381.5 | 4776 |
| text_encoder | onnxruntime:fp32 (CUDA) | 8 | 16.80 | 16.84 | 476.1 | 4776 |
| text_encoder | onnxruntime:fp32 (CUDA) | 16 | 28.55 | 28.60 | 560.4 | 4776 |
| detector | tensorrt:fp32 | 1 | 3.84 | 3.86 | 260.1 | 1872 |
| detector | tensorrt:fp32 | 4 | 5.73 | 5.76 | 697.9 | 1872 |
| detector | tensorrt:fp32 | 8 | 8.92 | 8.94 | 896.6 | 1910 |
| detector | tensorrt:fp32 | 16 | 16.83 | 16.87 | 950.4 | 1986 |
| image_encoder | tensorrt:fp32 | 1 | 18.63 | 18.68 | 53.7 | 4226 |
| image_encoder | tensorrt:fp32 | 4 | 53.78 | 54.08 | 74.2 | 4226 |
| image_encoder | tensorrt:fp32 | 8 | 97.86 | 98.08 | 81.8 | 4226 |
| image_encoder | tensorrt:fp32 | 16 | 196.19 | 198.17 | 81.5 | 4254 |
| text_encoder | tensorrt:fp32 | 1 | 4.50 | 4.52 | 222.1 | 3478 |
| text_encoder | tensorrt:fp32 | 4 | 10.33 | 10.37 | 387.5 | 3478 |
| text_encoder | tensorrt:fp32 | 8 | 18.71 | 18.74 | 427.6 | 3478 |
| text_encoder | tensorrt:fp32 | 16 | 33.03 | 33.11 | 484.5 | 3478 |
| detector | tensorrt:fp16 | 1 | 1.52 | 1.54 | 657.5 | 1200 |
| detector | tensorrt:fp16 | 4 | 2.40 | 2.42 | 1663.4 | 1200 |
| detector | tensorrt:fp16 | 8 | 3.98 | 4.00 | 2010.0 | 1238 |
| detector | tensorrt:fp16 | 16 | 7.34 | 7.36 | 2181.4 | 1314 |
| image_encoder | tensorrt:fp16 | 1 | 3.61 | 3.67 | 277.0 | 1804 |
| image_encoder | tensorrt:fp16 | 4 | 6.20 | 6.22 | 644.7 | 1804 |
| image_encoder | tensorrt:fp16 | 8 | 9.72 | 10.16 | 817.1 | 1804 |
| image_encoder | tensorrt:fp16 | 16 | 18.96 | 19.99 | 838.2 | 1832 |
| text_encoder | tensorrt:fp16 | 1 | 1.55 | 1.57 | 644.8 | 1994 |
| text_encoder | tensorrt:fp16 | 4 | 2.42 | 2.43 | 1652.3 | 1994 |
| text_encoder | tensorrt:fp16 | 8 | 3.75 | 3.77 | 2133.5 | 1994 |
| text_encoder | tensorrt:fp16 | 16 | 6.22 | 6.28 | 2566.6 | 1994 |

| backend | sampled frames | crops | ingest FPS | x realtime | detect s | embed s | peak GPU MB |
|---|---|---|---|---|---|---|---|
| pytorch:fp32 | 70 | 880 | 4.7 | 2.4 | 0.46 | 14.21 | 7052 |
| pytorch:fp16 | 70 | 881 | 12.9 | 6.4 | 0.49 | 4.79 | 3746 |
| onnxruntime:fp32 | 70 | 880 | 3.8 | 1.9 | 1.75 | 16.52 | 12216 |
| tensorrt:fp32 | 70 | 880 | 4.8 | 2.4 | 0.38 | 13.99 | 5602 |
| tensorrt:fp16 | 70 | 880 | 17.0 | 8.5 | 0.32 | 3.65 | 2542 |
