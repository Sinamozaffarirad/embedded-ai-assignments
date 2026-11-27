# Embedded AI — Assignment 1

See [the assignment PDF](EAI-HW1.pdf) for the task specification.

## Task 1 — MNIST MLP baseline

The course starter framework was absent from the workspace. This standalone PyTorch baseline flattens each 28 × 28 grayscale image, applies one 128-unit ReLU hidden layer, and produces 10 scores for digit classification. It uses the official MNIST training and test splits. Both splits use `ToTensor()` to scale pixel values to `[0, 1]`. Training uses seed `42` and pruning is disabled.

From `Assignment1` in PowerShell, set up the CPU dependencies using Python 3.14.

```powershell
py -3.14 -m venv .venv
./.venv/Scripts/python.exe -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
```

Run the baseline with the command below. Torchvision downloads MNIST into `data/` on the first run.

```powershell
./.venv/Scripts/python.exe train_mnist_mlp.py --epochs 5
```

The baseline achieved **97.14% test accuracy** (9,714 of 10,000 images) after **5 epochs**.

Generated files in `output/mnist_mlp_baseline/`:

- `checkpoint.pt` contains the trained model weights.
- `metrics.json` records the command arguments, epoch count, and test accuracy.
