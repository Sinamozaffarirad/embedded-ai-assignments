import json
import tempfile
import unittest
from pathlib import Path

from torch import nn

from quantization.config import read_config


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Sequential(nn.Conv2d(3, 5, 3), nn.Sequential(nn.ReLU(), nn.Linear(5, 2)))

    def read(self, config):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text(json.dumps(config))
            return read_config(self.model, path, bits=8)

    def test_priority(self):
        self.assertEqual(read_config(self.model, bits=8), {"0": 8, "1.1": 8})
        config = {"default": {"weight_bits": 4}, "overrides": {"1.1": {"weight_bits": 8}}}
        self.assertEqual(self.read(config), {"0": 4, "1.1": 8})

    def test_reject(self):
        for config in ({"overrides": {"1.0": {}}}, {"overrides": {"missing": {}}},
                       {"default": {"weight_bits": 7}}, {"default": {"activation_bits": 4}},
                       {"overrides": {"0": {"bits": 8}}}, {"override": {}}):
            with self.assertRaises(ValueError):
                self.read(config)


if __name__ == "__main__":
    unittest.main()
