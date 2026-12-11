import unittest
from fractions import Fraction
from functools import partial
from types import SimpleNamespace

import torch

from check_codes import build_checker, compare
from reference import IntegerLayer, quantize, requantize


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


if __name__ == "__main__":
    unittest.main()
