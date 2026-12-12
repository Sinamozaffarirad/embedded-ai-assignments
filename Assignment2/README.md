# Embedded AI · Assignment 2

[Persian report](Assignment2_Report_810105218.pdf) · [Assignment](EAI-HW2.pdf) · [C programs and measurements](exports/) · [Mixed precision configurations](configs/)

The three model folders under `output/` contain the FP32 checkpoints, training records, calibration and test inputs, logits, and per-layer measurements. The Python reference uses signed values in the range −8 to 7. The C kernels read two signed INT4 values from each byte, starting with the low nibble. A final unused high nibble is zero.

Use the EAIoT-Frontend Python environment with GCC on PATH. Set the framework path to the directory containing `main.py`, `models/`, `datasets/` and `quantization/calib_quantizer.py`. The report lists the tested versions. Run from this directory, adjusting the paths as needed.

```powershell
$framework = (Resolve-Path "../../EAIoT-Frontend").Path
$py = "$framework/.venv-cuda/Scripts/python.exe"
& $py -m unittest -v
& $py -u run_reference.py --framework-dir "$framework" --replay
& $py -u verify_results.py --framework-dir "$framework"
```

Replay reads the saved examples and checks all five outputs for each model without downloading data. It requires identical logits. Floating-point results may vary across machines.

`verify_results.py` runs the FP32 checkpoints, checks the exported integer weights and biases, tests all 256 codes at each CNN layer transition and recomputes the metrics from raw outputs. It uses CUDA for inference and scoring when available. Select `--device cuda` or `--device cpu` explicitly if needed. Add `--check-data` to regenerate calibration and test samples, including the BERT masks, from the original datasets. This option requires the data or access to download it. To check a new run, supply its directories with `--source rerun --exports rerun/exports`.

To train and evaluate from scratch with separate output files, run the following commands. The data loaders populate `data/`.

```powershell
& $py -u train.py --framework-dir "$framework" --output-dir rerun --seed 42 --seq-len 12
& $py -u run_reference.py --framework-dir "$framework" --output-dir rerun --benchmark
```

Use `--models cifar_cnn`, `--models tinyllama`, or `--models bert` to run a single model. The benchmark measures the median latency of 15 CPU calls on 32 inputs after three warm-up calls. The C comparison is disabled during timing.

## Export from a checkpoint

`main.py` extends the EAIoT CLI. It calls the framework's argument parser and model loader and adds the backend in `converters/packed.py`. The original CLI runs when neither export flag is present. Use the same framework path and Python environment as above.

```powershell
& $py main.py --framework-dir "$framework" --model-file "$framework/models/cifar_cnn.py" --weights-path output/cifar_cnn/fp32.pt --train false --export-packed-c --quant-config configs/cifar_cnn.json --num-calibration-batches 16 --packed-report rerun/summary.json --output-dir rerun/mixed
Set-Location rerun/mixed
gcc -std=c11 -O3 -ffp-contract=off main.c model.c kernels.c -o model -lm
.\model.exe inputs.bin measured.bin 15
Set-Location ../..
```

- `--export-packed-c` generates an integer model. Use `--export-fp32-c` for the floating-point baseline.
- `--packed-weight-bits` accepts 4 (default) or 8 for all target layers. If supplied, `--quant-config` applies its JSON `default` fields over the CLI defaults, then `overrides` by full module name. Only W4A8 and W8A8 are accepted. Each model has its own file in `configs/`. A model is marked mixed only when both widths occur.
- `--num-calibration-batches` selects 32-example batches from the saved training subset. The default uses all 16. `--samples` defaults to `outputs.pt` next to the checkpoint. Use `--seq-len 12` for both language models.
- `--packed-report` writes an extra copy of `manifest.json`. The manifest records layer order, input and output shapes, tensor types, scales, zero points, multipliers, shifts, and byte counts.
- Inputs are native little-endian FP32 NCHW images or INT64 token IDs. Outputs are FP32 scores in the model's original axis order. The optional third runner argument gives the number of timed calls after three warm-ups. A fourth path records each integer layer's input and output bytes during inference.

## Check and benchmark all 12 exports

Run from the Assignment2 root. The default input is the saved set of 512 test samples per model. Use `--source rerun` after fresh training and calibration to use the new checkpoints and samples instead.

```powershell
& $py -u evaluate.py --framework-dir "$framework" --output-dir rerun/exports --repeats 15
```

The equivalent on Ubuntu with a prepared Python environment is

```bash
framework="$(realpath ../../EAIoT-Frontend)"
py="$framework/.venv-cuda/bin/python"
"$py" -m unittest -v
"$py" -u evaluate.py --framework-dir "$framework" --output-dir rerun/exports --repeats 15
```

Use `--models tinyllama --modes mixed` for one experiment. The default modes are `fp32`, `w8a8`, `w4a8` and `mixed`. Each generated directory can also be compiled independently with GCC, without the framework. The manifest contains the compile and run commands. Use a new output filename to preserve the recorded C scores.

Each `results.json` includes cross-entropy, accuracy, agreement with FP32, logit errors, model and workspace bytes, and timing. TinyLlama also reports perplexity. BERT ignores targets equal to −100. The recorded times are medians for batches of 32 after three warm-ups. Timing excludes file I/O and tracing. The executables can be rebuilt from the included sources.

For C storage, use `target_weight_bytes` for Linear and Conv2d weight arrays, `parameters` for all constant arrays and layer descriptors, and `executable_bytes` for the complete binary. The Python counts in `output/<model>/metrics.json` include unpacked INT8 weights and zero bias buffers for layers without bias. The integer kernels in C use a null bias pointer in those layers.

`evaluate.py` compares the full output with Python at absolute and relative tolerances of 0.0001. It records the first differing layer input for each affected sample. If FP32 arithmetic changes an input code, it reruns the Python kernel with that C input and checks its integer output exactly. Any mismatch with an identical input fails the run. The raw C outputs are in `outputs.bin`, with the Python mixed reference in `python.bin` and the other Python references in `output/<model>/outputs.pt`.
