"""Convert the static Sine LSTM to C, then build and run it on the first test window."""

import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onnx2c_fix import untie_accumulator_params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--onnx2c", type=Path)
    parser.add_argument("--cc", default="gcc")
    args = parser.parse_args()
    framework = args.framework_dir.resolve()
    executable_suffix = ".exe" if sys.platform == "win32" else ""
    default_converter = framework / "onnx2c/build" / f"onnx2c{executable_suffix}"
    output = args.output_dir.resolve()
    sys.path.insert(0, str(framework))
    from converters.onnx_to_c import convert_to_c

    static = output / "sine_lstm_static.onnx"
    converter_input = output / "sine_lstm_static_onnx2c.onnx"
    untie_accumulator_params(static, converter_input)
    source = output / "sine_lstm_static.c"
    convert_to_c(str(converter_input), str(source),
                 onnx2c_executable=str(args.onnx2c or default_converter), quant=False)
    executable = output / f"sine_lstm{executable_suffix}"
    main_c = Path(__file__).with_name("main.c").resolve()
    subprocess.run([args.cc, "-std=c11", "-O2", str(main_c), str(source), "-o", str(executable), "-lm"],
                   check=True)
    c_output = subprocess.check_output([str(executable), str(output / "sine_input.bin")], text=True)
    (output / "c_output.txt").write_text(c_output, encoding="utf-8")
    print(f"C prediction for the first test window: {c_output.strip()}")


if __name__ == "__main__":
    main()
