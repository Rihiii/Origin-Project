# ORIGIN Hardware and Model Sizing

## Purpose

Run this diagnostic before choosing a training configuration on a Windows PC. It uses Python's standard library and does not install packages, change drivers, or start training.

## Windows commands

```powershell
python -m examples.inspect_origin_hardware
python -m examples.inspect_origin_hardware --vocab-size 512 --context-size 128 --model-dimension 32 --heads 4 --layers 2 --batch-size 8 --output reports/hardware.json
```

The report includes CPU, logical core count, physical memory, Python version, NVIDIA GPU details when `nvidia-smi` is available, and CUDA details only if PyTorch is already installed.

## Model sizing

For vocabulary size V, model width D, feed-forward width F, and L Transformer blocks, the current implementation has:

- Embedding + output head: `2 * V * D + V`
- Each block: `4 * D * D + 2 * D * F + F + 5 * D`
- Default feed-forward width: `F = 4 * D`

The report calculates FP32 weight payload and the theoretical payload for weights plus Adam's two moment buffers. These are lower-bound numeric payload estimates, not process-memory predictions. Python lists and float objects, gradients, activations, intermediate buffers, and the dataset require additional memory.

## GPU caveat

The current `TransformerLanguageModel` is implemented with Python lists and scalar Python operations. It does **not** train on CUDA. Detecting an NVIDIA GPU or an installed CUDA-enabled PyTorch package does not accelerate the current backend.

The next backend should be introduced as an optional implementation, with the pure-Python implementation retained as a correctness/reference path. Before switching, compare forward outputs, gradients on tiny deterministic examples, checkpoint round trips, validation loss, held-out generation, and actual throughput on the user's PC.

## Data privacy

The diagnostic reads system metadata only. It does not upload the report, collect personal files, or transmit hardware details. If the user shares `reports/hardware.json`, remove any machine identifiers or paths they do not want to disclose.
