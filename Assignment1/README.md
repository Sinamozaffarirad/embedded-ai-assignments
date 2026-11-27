# Embedded AI — Assignment 1

The task specification is in the [assignment PDF](EAI-HW1.pdf). The baseline used the course’s EAIoT-Frontend framework at revision `1fde08d`. [Framework source](https://github.com/EmbeddedMulticore101/EAIoT-Frontend/tree/1fde08d623ff5ac8b498381e7b3c566edb9596ae)

## MNIST MLP baseline completed

The built-in MNIST MLP achieved **97.31% test accuracy** (9,731 of 10,000 images) after **five epochs** on an RTX 3060 Laptop GPU. Pruning and quantization were disabled. The course data loader uses the standard MNIST splits and scales pixels to `[-1, 1]`.

- [Run record](output/eaiot_mlp_baseline/run.md) with the exact PowerShell command and settings.
- [PyTorch checkpoint](output/eaiot_mlp_baseline/mnist_mlp.pt) for the after-training pruning experiments.
- [Floating-point ONNX export](output/eaiot_mlp_baseline/mnist_mlp.onnx).

To reproduce the baseline, run the recorded command from your EAIoT-Frontend checkout with the CUDA environment. Adjust `--data-path` and `--output-dir` to your local checkout paths.

## Remaining work

- **MNIST MLP** — Run 20% pruning during and after training. For each method, find the highest tested pruning amount within 0.5 percentage points of the baseline. Apply static and dynamic quantization to a pruned model and compare the ONNX graphs.
- **MNIST CNN** — Run the example, prune and statically quantize it, and test C exports from the floating-point and quantized ONNX files.
- **Sine LSTM** — Run the regression example, report MSE, apply static quantization, and test the C export.
- **CIFAR-10 CNN and small Transformer** — Add the models and data loaders to the framework, run the experiments, and document the results and C exports.
