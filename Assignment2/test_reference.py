import hashlib
import json
import struct
import tempfile
import unittest
from fractions import Fraction
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

from check_codes import build_checker, compare
from evaluate import Trace
from reference import IntegerLayer, multiplier, quantize, requantize
from run_reference import SAMPLES, load_samples, metrics, sample
from train import batch_loss


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = build_checker()

    def test_rounding(self):
        acc = torch.tensor([-2**31, -513, -7, -5, -3, -1, 0, 1, 3, 5, 7, 513, 2**31 - 1])
        for m, shift in [(1, 1), (3, 1), (7, 0), (2**31 - 1, 62)]:
            actual = requantize(acc, m, shift, 127)
            for x, q in zip(acc.tolist(), actual.tolist()):
                expected = round(Fraction(x * m, 1 << shift)) + 127
                self.assertEqual(q, min(255, max(0, expected)))
                self.assertEqual(q, self.lib.scale_output(x, m, shift, 127))

    def test_activation(self):
        x = torch.tensor([-200., -1.5, -0.5, 0., 0.5, 1.5, 200.])
        self.assertEqual(quantize(x, 1., 123).tolist(), [0, 121, 123, 123, 123, 125, 255])
        for zero in (0, 17, 128, 255):
            for step in (0.25, 1., 0.03):
                result = torch.empty_like(x, dtype=torch.uint8)
                self.lib.quantize(x.data_ptr(), result.data_ptr(), x.numel(), step, zero)
                self.assertTrue(torch.equal(result, quantize(x, step, zero)))

    def test_pool_and_rescale(self):
        x = torch.arange(256, dtype=torch.uint8).view(4, 8, 8)
        for pool in (1, 2):
            for z in (0, 117, 255):
                y = torch.empty(4, 8//pool, 8//pool, dtype=torch.uint8)
                self.lib.relu_pool(x.data_ptr(), y.data_ptr(), 4, 8, 8, pool, 4, z, 3, 1, 19)
                v = x.view(4, 8//pool, pool, 8//pool, pool).float().amax((2, 4))
                expected = (((v-z).relu()*1.5).round()+19).clamp(0, 255).byte()
                self.assertTrue(torch.equal(y.flatten(), expected.flatten()))

    def test_multiplier(self):
        for ratio in (2.**-62, 1e-7, 0.5, 1., 3., 2.**31-1):
            m, r = multiplier(ratio)
            self.assertTrue(0 < m < 2**31 and 0 <= r <= 62)
            self.assertLessEqual(abs(m/2**r - ratio), 0.5/2**r)
        for ratio in (0., -1., float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                multiplier(ratio)
        for ratio in (2.**31, 2.**-64):
            with self.assertRaises(OverflowError):
                multiplier(ratio)

    def test_all_shifts(self):
        rng = torch.Generator().manual_seed(7)
        for r in range(63):
            for m in (1, 3, 2**31-1):
                x = torch.randint(-2**31, 2**31, (16,), generator=rng)
                exact = [max(0, min(255, 133 + round(Fraction(m*i, 2**r)))) for i in x.tolist()]
                self.assertEqual(requantize(x, m, r, 133).tolist(), exact)
                self.assertEqual([self.lib.scale_output(i, m, r, 133) for i in x.tolist()], exact)

    def test_conv(self):
        layer = SimpleNamespace(
            weight=torch.tensor([[[[-8., 7.], [1., -1.]]], [[[0., 3.], [-3., 1.]]]]),
            bias=torch.tensor([-1.5, 2.5]), stride=(2, 1), padding=(1, 1),
            dilation=(1, 2), groups=2, w_qmin=-8, w_qmax=7,
            a_scale=torch.tensor(1.), a_zero_point=torch.tensor(23), w_scale=torch.tensor(1.),
        )
        ref = IntegerLayer(layer, (2., 127), partial(compare, self.lib))
        self.assertEqual(ref.bias.tolist(), [-2, 2])
        self.assertEqual(ref.weight.min().item(), -8)
        out = ref.codes(torch.arange(80, dtype=torch.uint8).reshape(2, 2, 4, 5))
        self.assertEqual(out.shape, (2, 2, 3, 5))
        self.assertEqual(ref.checked, out.numel())

    def test_overflow(self):
        layer = SimpleNamespace(
            weight=torch.full((1, 70000), 127.), bias=None, w_qmin=-128, w_qmax=127,
            a_scale=torch.tensor(1.), a_zero_point=torch.tensor(0), w_scale=torch.tensor(1.),
        )
        with self.assertRaises(OverflowError):
            IntegerLayer(layer, (1., 0))
        layer.weight = torch.zeros(1, 1)
        layer.bias = torch.tensor([2.**31])
        with self.assertRaises(OverflowError):
            IntegerLayer(layer, (1., 0))

    def test_masked_metrics(self):
        logits = torch.tensor([[[7., -4., 1.], [7., 8., 1.]]])
        target = torch.tensor([[0, -100, 1]])
        result = metrics(logits, target, -logits, "bert")
        self.assertEqual((result["count"], result["correct"]), (2, 1))
        self.assertEqual(result["agreement"], 1.)
        self.assertAlmostEqual(result["loss"], 0.6931471805599453)
        self.assertIsNone(result["perplexity"])
        with self.assertRaises(ValueError):
            metrics(logits, torch.full_like(target, -100), logits, "bert")

    def test_loss_layout(self):
        rng = torch.Generator().manual_seed(7)
        for shape in [(2, 10), (2, 256, 12)]:
            scores = torch.randn(shape, generator=rng, dtype=torch.float64, requires_grad=True)
            target = torch.randint(shape[1], (shape[0], *shape[2:]), generator=rng)
            if len(shape) == 3:
                target[:, 1::3] = -100
            actual = batch_loss(scores, target)
            expected = torch.nn.functional.cross_entropy(scores, target, ignore_index=-100)
            torch.testing.assert_close(actual, expected)
            grad = torch.autograd.grad(actual, scores)[0]
            torch.testing.assert_close(grad, torch.autograd.grad(expected, scores)[0])

    def test_zero_weight_tensor(self):
        layer = SimpleNamespace(
            weight=torch.zeros(2, 3), bias=None, w_qmin=-8, w_qmax=7,
            a_scale=torch.tensor(1e-7), a_zero_point=torch.tensor(0), w_scale=torch.tensor(1e-7),
        )
        ref = IntegerLayer(layer, (1e-7, 0), partial(compare, self.lib))
        y = ref.codes(torch.full((1, 3), 255, dtype=torch.uint8))
        self.assertFalse(y.any())
        self.assertEqual(ref.bound, 0)

    def test_original_bias(self):
        layer = SimpleNamespace(
            weight=torch.tensor([[1.]]), bias=torch.tensor([0.49]),
            w_qmin=-8, w_qmax=7, a_scale=torch.tensor(1.),
            a_zero_point=torch.tensor(5), w_scale=torch.tensor(1.),
        )
        ref = IntegerLayer(layer, (2., 120))
        qx = torch.tensor([[6]], dtype=torch.uint8)
        acc = ref.accumulate(qx)
        self.assertEqual(ref.codes(qx).item(), 120)
        self.assertEqual(ref.direct(acc).item(), 120)
        self.assertEqual(ref.direct(acc, original_bias=True).item(), 121)

    def test_float_boundary(self):
        layer = SimpleNamespace(
            weight=torch.tensor([[1.]]), bias=None, w_qmin=-8, w_qmax=7,
            a_scale=torch.tensor(1.), a_zero_point=torch.tensor(5), w_scale=torch.tensor(1.),
        )
        report = {"input_shape": [1, 1], "order": ["proj"], "trace_per_layer": ["input_float32"],
                  "layers": {"proj": {"input": [1], "output": [1]}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.bin"
            def check_trace(raw, qx, qy):
                path.write_bytes(struct.pack("<fBB", raw, qx, qy))
                ref = IntegerLayer(layer, (1., 120))
                trace = Trace(path, report, {"proj": ref})
                ref(torch.tensor([[0.499999]]))
                return trace.first[0]
            first = check_trace(0.500001, 6, 121)
            self.assertEqual((first["python"], first["c"]), (5, 6))
            for values in [(0.500001, 6, 120), (0.499999, 6, 121), (0.9, 6, 121)]:
                with self.assertRaises(AssertionError):
                    check_trace(*values)

    def test_saved_reference(self):
        values = torch.arange(2*SAMPLES)
        dataset = torch.utils.data.TensorDataset(values, values + 1)
        indices, x, y = sample(dataset, 42)
        self.assertEqual(indices.untyped_storage().nbytes(), SAMPLES * indices.element_size())
        self.assertTrue(torch.equal(x, indices) and torch.equal(y, indices + 1))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            ck, out = path / "fp32.pt", path / "outputs.pt"
            ck.write_bytes(b"checkpoint")
            digest = hashlib.sha256(ck.read_bytes()).hexdigest()
            torch.save({"model": path.name, "checkpoint_sha256": digest}, out)
            record = {"checkpoint_sha256": digest, "outputs_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
            (path / "metrics.json").write_text(json.dumps(record))
            self.assertEqual(load_samples(path)["model"], path.name)
            ck.write_bytes(b"different")
            with self.assertRaises(ValueError):
                load_samples(path)
            ck.write_bytes(b"checkpoint")
            out.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                load_samples(path)

    def test_integer_kernels(self):
        check = partial(compare, self.lib)
        for bits in (4, 8):
            limit = 1 << (bits - 1)
            for biased in (False, True):
                for conv in (False, True):
                    w = torch.tensor([[-limit, 0, 1], [limit-1, 0, -1], [2, -4, 6]]).float()
                    layer = SimpleNamespace(
                        weight=w.view(3, 1, 1, 3) if conv else w,
                        bias=torch.tensor([1., -3., 0.]) if biased else None,
                        stride=(1, 2), padding=(0, 1), dilation=(1, 1), groups=1,
                        w_qmin=-limit, w_qmax=limit-1, a_scale=torch.tensor(1.),
                        a_zero_point=torch.tensor(20), w_scale=torch.tensor(1.),
                    )
                    ref = IntegerLayer(layer, (1., 111), check)
                    x = torch.tensor([255, 0, 20, 0, 255, 255], dtype=torch.uint8)
                    x = x.view(1, 1, 1, 6).repeat(2, 1, 1, 1) if conv else x.view(1, 2, 3)
                    out = ref.codes(x)
                    self.assertEqual(out.shape, (2, 3, 1, 3) if conv else (1, 2, 3))
                    self.assertEqual((out.min().item(), out.max().item()), (0, 255))


if __name__ == "__main__":
    unittest.main()
