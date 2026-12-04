# Embedded AI · Assignment 1

[Report and execution commands](Assignment1_Report_810105218.pdf) · [Assignment specification](EAI-HW1.pdf) · [Full test results for the C exports](output/c_evaluation.json)

The report describes the five experiments. The model folders contain the experiment scripts and C entry points, including the MLP scripts in `mnist_mlp/`. The repository includes the saved measurements and MNIST MLP artifacts. The submission ZIP also contains the generated C sources, sample inputs and remaining model artifacts.

## Reproduce the experiments

- Use [EAIoT-Frontend at revision 1fde08d](https://github.com/EmbeddedMulticore101/EAIoT-Frontend/tree/1fde08d623ff5ac8b498381e7b3c566edb9596ae) with its submodules. The final submission report lists PowerShell and Bash commands for each stage. The commands use the framework's CUDA Python environment at `.venv-cuda/Scripts/python.exe` on Windows and `.venv-cuda/bin/python` on Ubuntu.
- Use GCC for the C examples. To regenerate C with onnx2c on Windows, open the ONNX input file in binary mode in the converter's `src/main.cc`: `std::ifstream input(options.input_file, std::ios::binary);`. Build the converter inside the framework checkout at `onnx2c/build/onnx2c.exe` on Windows or `onnx2c/build/onnx2c` on Ubuntu. The Transformer deployment keeps the `fold_casts` pass and disables tensor unionization. Five conversions with this setting reproduced all submitted C scores on the 500-question TREC test set.
- Run the report's commands from a working copy with empty output folders for fresh runs. The experiment loaders populate `data/`. The full-test C evaluator expects the MNIST, CIFAR-10 and TREC data to already be available there.
- The sample inputs in the submission ZIP work with the generated C sources and GCC. The MNIST CNN examples are in the report, and the other models' source and sample file names are in their output directories.

To repeat the full-test comparison after preparing `data/` and generating the C sources and evaluation records, set `$py` and `$framework` as in the report and run this command from the package root:

```powershell
& $py evaluate_c_programs.py --framework-dir $framework
```

The script writes `output/c_evaluation.json`. For the MLP baseline's original command, see [the run record](output/eaiot_mlp_baseline/run.md).
