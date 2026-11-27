# Assignment 1 — EAIoT MNIST MLP baseline

Run from `C:/UNI/Embedded AI/EAIoT-Frontend` at framework revision `1fde08d`.

```powershell
& ./.venv-cuda/Scripts/python.exe -u main.py --model-file models/mnist_mlp.py --dataset-file datasets/mnist.py --data-path 'C:/UNI/Embedded AI/Assignments/Assignment1/data' --train true --epochs 5 --classification true --device cuda --prune none --quantize none --output-dir 'C:/UNI/Embedded AI/Assignments/Assignment1/output/eaiot_mlp_baseline'
```

- **Task** — 10-class digit classification.
- **Training** — Five epochs on the RTX 3060 Laptop GPU, with pruning and quantization disabled.
- **Data** — The standard MNIST split of 60,000 training images and 10,000 test images. The EAIoT loader applies `ToTensor()` followed by `Normalize((0.5,), (0.5,))` to both splits, mapping pixels to `[-1, 1]`.
- **Test accuracy** — 97.31% (9,731 of 10,000). Reloading the checkpoint reproduced this result.

EAIoT generated two files in this directory.

- `mnist_mlp.pt` — PyTorch weights, 943,661 bytes.
- `mnist_mlp.onnx` — Floating-point ONNX export, 942,276 bytes.
