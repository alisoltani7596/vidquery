# Parity vs PyTorch FP32 (2026-11-07, job 2908667)

### Parity: `detector` (/scratch/ali7596/vidquery/weights/yolo26s.pt), 56 samples

Judged by detection F1 (IoU >= 0.5, score >= 0.35); box/score errors over matched detections with reference score >= 0.5.

| candidate | vs | det F1 | matched | max box err (px) | max score err | pass |
|---|---|---|---|---|---|---|
| onnxruntime:fp32 (CUDA) | pytorch:fp32 | 0.9980 | 503 | 0.15 | 0.0239 | yes |
| tensorrt:fp32 | pytorch:fp32 | 1.0000 | 503 | 0.13 | 0.0348 | yes |
| tensorrt:fp16 | pytorch:fp32 | 0.9970 | 503 | 0.72 | 0.1324 | yes |

### Parity: `image_encoder` (google/siglip2-so400m-patch16-384), 56 samples

| candidate | vs | max abs | mean abs | min cos | pass |
|---|---|---|---|---|---|
| onnxruntime:fp32 (CUDA) | pytorch:fp32 | 5.929e-04 | 3.422e-05 | 0.999993 | yes |
| tensorrt:fp32 | pytorch:fp32 | 5.922e-04 | 2.575e-05 | 0.999993 | yes |
| tensorrt:fp16 | pytorch:fp32 | 3.675e-03 | 2.130e-04 | 0.999757 | yes |

PARITY OK
### Parity: `text_encoder` (google/siglip2-so400m-patch16-384), 8 samples

| candidate | vs | max abs | mean abs | min cos | pass |
|---|---|---|---|---|---|
| onnxruntime:fp32 (CUDA) | pytorch:fp32 | 1.166e-04 | 7.847e-06 | 1.000000 | yes |
| tensorrt:fp32 | pytorch:fp32 | 5.662e-07 | 1.747e-08 | 1.000000 | yes |
| tensorrt:fp16 | pytorch:fp32 | 1.037e-03 | 6.635e-05 | 0.999990 | yes |

PARITY OK

## INT8 (experimental, not deployed)

### Parity: `detector` (/scratch/ali7596/vidquery/weights/yolo26s.pt), 56 samples

Judged by detection F1 (IoU >= 0.5, score >= 0.35); box/score errors over matched detections with reference score >= 0.5.

| candidate | vs | det F1 | matched | max box err (px) | max score err | pass |
|---|---|---|---|---|---|---|
| tensorrt:int8 | pytorch:fp32 | 0.7586 | 352 | 78.13 | 0.6074 | NO: det F1 0.7586 < 0.85 |

### Parity: `image_encoder` (google/siglip2-so400m-patch16-384), 56 samples

| candidate | vs | max abs | mean abs | min cos | pass |
|---|---|---|---|---|---|
| tensorrt:int8 | pytorch:fp32 | 3.675e-03 | 2.130e-04 | 0.999757 | yes |

PARITY FAILED
