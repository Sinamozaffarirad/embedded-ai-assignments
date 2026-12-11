# Embedded AI · Assignment 2 · Part 1

The three model folders under `output/` contain the FP32 checkpoints, training records, calibration and test inputs, logits, and per-layer measurements. The W4 reference uses signed values in the range −8 to 7, stored individually for the numerical checks. The C test compares dot products and requantized output codes for the supplied layer inputs. INT4 packing and independent C model execution are outside Part 1.

Use [EAIoT-Frontend at 1fde08d](https://github.com/EmbeddedMulticore101/EAIoT-Frontend/tree/1fde08d623ff5ac8b498381e7b3c566edb9596ae) with its Python environment and GCC on PATH. The report lists the tested versions. Run from this directory, adjusting the framework path as needed.

```powershell
$framework = (Resolve-Path "../../EAIoT-Frontend").Path
$py = "$framework/.venv-cuda/Scripts/python.exe"
& $py -m unittest -v test_reference
& $py -u run_reference.py --framework-dir "$framework" --replay
```

Replay reads the saved examples and checks all five outputs for each model without downloading data. It requires identical logits. Floating-point results may vary across machines.

To train and evaluate from scratch with separate output files, run the following commands. The data loaders populate `data/`.

```powershell
& $py -u train.py --framework-dir "$framework" --output-dir rerun --seed 42 --seq-len 12
& $py -u run_reference.py --framework-dir "$framework" --output-dir rerun --benchmark
```

Use `--models cifar_cnn`, `--models tinyllama`, or `--models bert` to run a single model. The benchmark measures the median latency of 15 CPU calls on 32 inputs after three warm-up calls. The C comparison is disabled during timing.
