import unittest

import torch

from quantization.int4 import pack_int4, unpack_int4


class PackingTests(unittest.TestCase):
    def roundtrip(self, w):
        data = pack_int4(w)
        self.assertEqual(len(data), (w.numel() + 1) // 2)
        self.assertTrue(torch.equal(unpack_int4(data, w.numel()), w.flatten()))
        return data

    def test_codes(self):
        self.assertEqual(self.roundtrip(torch.arange(-8, 8)), bytes.fromhex("98 ba dc fe 10 32 54 76"))
        self.assertEqual(self.roundtrip(torch.tensor([-8])), b"\x08")
        self.assertEqual(self.roundtrip(torch.tensor([7])), b"\x07")

    def test_random(self):
        generator = torch.Generator().manual_seed(42)
        for size in (0, 1, 2, 3, 17, 127, 128, 4097):
            self.roundtrip(torch.randint(-8, 8, (size,), generator=generator))

    def test_every_pair(self):
        raw = bytes(range(256))
        signed = [((k+8) % 16)-8 for b in raw for k in (b % 16, b // 16)]
        self.assertEqual(unpack_int4(raw, 512).tolist(), signed)
        self.assertEqual(pack_int4(torch.tensor(signed)), raw)

    def test_no_row_padding(self):
        w = torch.tensor([[-8, 0, 1], [-1, 7, -2]])
        self.assertEqual(self.roundtrip(w), bytes.fromhex("08 f1 e7"))
        self.assertEqual(self.roundtrip(w.view(2, 1, 1, 3)), bytes.fromhex("08 f1 e7"))
        self.roundtrip(w.T)

    def test_invalid(self):
        with self.assertRaises(TypeError):
            unpack_int4([0], 2)
        with self.assertRaises(ValueError):
            pack_int4(torch.tensor([2**64-1], dtype=torch.uint64))
        for v in (-9, 8, 256, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                pack_int4(torch.tensor([v]))
        for data, n in [(b"", 1), (b"x", 0), (b"xx", 2), (b"\xf1", 1), (b"", -1)]:
            with self.assertRaises(ValueError):
                unpack_int4(data, n)


if __name__ == "__main__":
    unittest.main()
