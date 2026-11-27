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

### Matched-seed comparison

The original during-training run used a fresh initialization. To isolate the effect of pruning at `0.2`, the [paired study](run_mlp_paired_study.py) repeats the experiment for seeds 42, 43, and 44. For each seed, the unpruned and during-training models start from identical weights and train for five epochs with the same Adam settings and minibatches. The script verifies the minibatch order for every epoch and checks that the models still have identical parameters just before the first mask, after epoch 2. The after-training model comes from the same seed's fully trained, unpruned model and is evaluated immediately after pruning.

| Seed | Unpruned | After training | Change | During training | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 96.83% | 96.84% | +0.01 pp | 96.54% | −0.29 pp |
| 43 | 97.14% | 97.04% | −0.10 pp | 97.22% | +0.08 pp |
| 44 | 96.14% | 96.33% | +0.19 pp | 96.39% | +0.25 pp |
| Mean | 96.70% | 96.74% | +0.033 pp | 96.72% | +0.013 pp |

Changes use each seed's unpruned result as its baseline. Means use the unrounded test counts. Both modes stayed within the 0.5 percentage-point loss limit for every seed. The direction of the change varied by seed for both modes, so the three pairs show no consistent accuracy gain at 20%.

The [paired results](output/eaiot_mlp_pruning_20/paired_metrics.json) record the per-seed accuracy, zero counts, and order checks. To repeat the study on this machine from `Assignment1` in Command Prompt, use a new output filename.

```cmd
"..\..\EAIoT-Frontend\.venv-cuda\Scripts\python.exe" -u run_mlp_paired_study.py --framework-dir "..\..\EAIoT-Frontend" --output "output\eaiot_mlp_pruning_20\paired_metrics_rerun.json"
```

### Validation sweep and ONNX comparison

The sweep used 55,000 MNIST training images and a seeded 5,000-image validation split. The test set was evaluated after selection. The sweep baseline scored 96.24% on validation and 96.60% on test. The acceptance threshold on validation was 95.74%.

| Method | Highest tested passing rate on validation | Validation accuracy | Test accuracy |
| --- | ---: | ---: | ---: |
| After training | 50% | 95.80% | 96.04% |
| During training | 95% | 96.00% | 96.43% |

The after-training model lost 0.56 percentage points on test. The during-training model lost 0.17 points. Both quantized files below start from the same 95%-pruned FP32 model and were evaluated with ONNX Runtime on the same 10,000 test images. Static calibration used 20 training images per class.

| ONNX | Size (bytes) | Test accuracy | Linear operators observed in Netron | Weight type |
| --- | ---: | ---: | --- | --- |
| FP32 | 942,276 | 96.43% | `Gemm` | float32 |
| Dynamic | 241,726 | 96.43% | `DynamicQuantizeLinear`, `MatMulInteger`, `Cast`, `Mul`, `Add` | int8 |
| Static | 240,967 | 96.45% | `QuantizeLinear`, `QGemm`, `DequantizeLinear` | int8 |

[All tested rates and ONNX details](output/eaiot_mlp_compression_results/metrics.json) · [Persian assignment report](Assignment1_Report_810105218.pdf)

From `Assignment1`, rerun the sweep and export into a new directory using the EAIoT Python environment.

```cmd
"..\..\EAIoT-Frontend\.venv-cuda\Scripts\python.exe" -u run_mlp_compression.py --framework-dir "..\..\EAIoT-Frontend" --output-dir "output\eaiot_mlp_compression_rerun"
```

## Remaining work

- **MNIST CNN** — Run the example, prune and statically quantize it, and test C exports from the floating-point and quantized ONNX files.
- **Sine LSTM** — Run the regression example, report MSE, apply static quantization, and test the C export.
- **CIFAR-10 CNN and small Transformer** — Add the models and data loaders to the framework, run the experiments, and document the results and C exports.
