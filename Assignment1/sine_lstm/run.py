import argparse
import json
from pathlib import Path
import sys

import onnx
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader, Subset


def main():
    parser = argparse.ArgumentParser(description="Train and export the course Sine LSTM.")
    parser.add_argument("--framework-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    framework = args.framework_dir.resolve()
    output = args.output_dir.resolve()
    sys.path.insert(0, str(framework))
    from converters.export_onnx import export_to_onnx
    from converters.lstm_linear import replace_lstm_with_linear
    from converters.onnx_to_c import convert_to_c
    from datasets.sine import SineWaveDataset
    from models.lstm import get_model
    from quantization.quantizer import quantize_model
    from trainers.evaluation import evaluate_regression
    from trainers.train import train_model

    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seq_len, total_length, epochs = 12, 24000, 5
    dataset = SineWaveDataset(seq_len=seq_len, total_length=total_length, noise_std=0.05)
    boundary = int(total_length * 0.8)
    # A training window's target must precede the first test window's input.
    train = Subset(dataset, range(boundary - seq_len))
    test = Subset(dataset, range(boundary, len(dataset)))
    train_loader = DataLoader(train, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(42))
    train_metric_loader = DataLoader(train, batch_size=512)
    test_loader = DataLoader(test, batch_size=512)
    output.mkdir(parents=True, exist_ok=False)

    model = get_model().to(device)
    history = []

    def measure(current, epoch):
        row = {"epoch": epoch, "train_mse": evaluate_regression(current, train_metric_loader, device=device),
               "test_mse": evaluate_regression(current, test_loader, device=device)}
        history.append(row)
        print(row, flush=True)

    train_model(model, train_loader, torch.nn.MSELoss(), torch.optim.Adam(model.parameters(), lr=0.001),
                epochs=epochs, device=device, log_interval=0, epoch_end_callback=measure)
    model.cpu().eval()
    torch.save(model.state_dict(), output / "sine_lstm.pt")
    sample, target = test[0]
    sample = sample.unsqueeze(0)
    with torch.inference_mode():
        expected = model(sample)
    replace_lstm_with_linear(model)
    with torch.inference_mode():
        torch.testing.assert_close(model(sample), expected)

    fp32, static = output / "sine_lstm.onnx", output / "sine_lstm_static.onnx"
    export_to_onnx(model, sample, str(fp32))
    calibration_indices = torch.linspace(0, len(train) - 1, steps=200).long().tolist()
    quantize_model(str(fp32), str(static), calibration_loader=DataLoader(Subset(train, calibration_indices)))

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    scores = {}
    for path in (fp32, static):
        onnx.checker.check_model(str(path))
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        predictions = [float(session.run(None, {name: x[None].numpy()})[0].item()) for x, _ in test]
        scores[path.name] = {
            "bytes": path.stat().st_size, "sample_prediction": predictions[0],
            "mse": sum((prediction - y.item()) ** 2 for prediction, (_, y) in zip(predictions, test, strict=True)) / len(test),
        }
    sample.numpy().tofile(output / "sine_input.bin")
    metrics = {"train_examples": len(train), "test_examples": len(test), "device": device,
               "history": history, "calibration_examples": len(calibration_indices),
               "sample_target": target.item(), "onnx": scores}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    convert_to_c(str(static), str(output / "sine_lstm_static.c"),
                 onnx2c_executable=str(framework / "onnx2c/build/onnx2c.exe"), quant=False)


if __name__ == "__main__":
    main()
