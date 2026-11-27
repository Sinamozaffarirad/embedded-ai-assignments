# Embedded AI — Assignment 1

The task specification is in the [assignment PDF](EAI-HW1.pdf). The baseline used the course’s EAIoT-Frontend framework at revision `1fde08d`. [Framework source](https://github.com/EmbeddedMulticore101/EAIoT-Frontend/tree/1fde08d623ff5ac8b498381e7b3c566edb9596ae)

## MNIST MLP baseline completed

The built-in MNIST MLP achieved **97.31% test accuracy** (9,731 of 10,000 images) after **five epochs** on an RTX 3060 Laptop GPU. Pruning and quantization were disabled. The course data loader uses the standard MNIST splits and scales pixels to `[-1, 1]`.

- [Run record](output/eaiot_mlp_baseline/run.md) with the exact PowerShell command and settings.
- [PyTorch checkpoint](output/eaiot_mlp_baseline/mnist_mlp.pt) for the after-training pruning experiments.
- [Floating-point ONNX export](output/eaiot_mlp_baseline/mnist_mlp.onnx).

To reproduce the baseline, run the recorded command from your EAIoT-Frontend checkout with the CUDA environment. Adjust `--data-path` and `--output-dir` to your local checkout paths.

## MNIST MLP pruning at 20%

Both runs used EAIoT's layer-wise L1 unstructured pruning on the three linear weight matrices. This masks the smallest-magnitude weights in each layer while keeping its dimensions and biases. Both runs used the baseline's MNIST splits and `[-1, 1]` normalization and evaluated on the same 10,000 test images.

1. **After training.** Load the saved baseline weights and apply pruning once with `--train false --prune after`. Evaluate immediately after pruning, with zero additional training epochs.
2. **During training.** Start a fresh five-epoch run with `--train true --prune during`. Apply masks after epochs 2 and 4, leaving epoch 5 for the remaining weights to adapt. EAIoT prunes about 10.56% of the surviving weights at each step to reach a final target of 20%.
3. **Measure the exported models.** Finalize the masks and count zeros in the saved linear weights. Reload each checkpoint and repeat the CUDA test evaluation. Check that the ONNX exports store the same weights and report disk size separately.

| Run | Test accuracy | Change vs. baseline | Zero weights | Checkpoint bytes | ONNX bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 97.31% | — | 0 / 234,752 (0%) | 943,661 | 942,276 |
| [After training](output/eaiot_mlp_pruning_20/after) | 97.41% | +0.10 pp | 46,951 / 234,752 (20.00%) | 943,681 | 942,276 |
| [During training](output/eaiot_mlp_pruning_20/during) | 97.54% | +0.23 pp | 46,950 / 234,752 (20.00%) | 943,745 | 942,276 |

The one-weight difference comes from rounding each layer's pruning amount at each step. Both runs met the 0.5 percentage-point accuracy limit at this setting. The ONNX files are the same size as the baseline because they still store the dense weight tensors, including zeros. The during-training result comes from a fresh initialization, so its accuracy reflects both the training run and the pruning schedule.

[`run_mlp_pruning.py`](run_mlp_pruning.py) calls the EAIoT CLI for both modes and writes [the exact command arguments and metrics](output/eaiot_mlp_pruning_20/metrics.json). To reproduce on this machine, run from `Assignment1` in Command Prompt. Choose a new output directory for each rerun.

```cmd
"..\..\EAIoT-Frontend\.venv-cuda\Scripts\python.exe" run_mlp_pruning.py --framework-dir "..\..\EAIoT-Frontend" --output-dir "output\eaiot_mlp_pruning_20_rerun"
```

## Remaining work

- **MNIST MLP** — For each method, find the highest tested pruning amount within 0.5 percentage points of the baseline. Apply static and dynamic quantization to a pruned model and compare the ONNX graphs.
- **MNIST CNN** — Run the example, prune and statically quantize it, and test C exports from the floating-point and quantized ONNX files.
- **Sine LSTM** — Run the regression example, report MSE, apply static quantization, and test the C export.
- **CIFAR-10 CNN and small Transformer** — Add the models and data loaders to the framework, run the experiments, and document the results and C exports.
