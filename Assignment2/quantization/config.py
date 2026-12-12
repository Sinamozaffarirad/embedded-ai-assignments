import json
from pathlib import Path

from torch import nn


def precision_mode(widths):
    bits = set(widths.values())
    if not bits:
        raise ValueError("No Linear or Conv2d layers")
    return "mixed" if len(bits) > 1 else f"w{bits.pop()}a8"


def read_config(model, path=None, bits=4):
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else {}
    if not isinstance(cfg, dict) or set(cfg) - {"default", "overrides"}:
        raise ValueError("Expected default and overrides")
    overrides = cfg.get("overrides", {})
    names = [name for name, layer in model.named_modules()
             if isinstance(layer, (nn.Linear, nn.Conv2d))]
    if not isinstance(overrides, dict) or set(overrides) - set(names):
        raise ValueError("Override must name a Linear or Conv2d module")

    def apply(base, values):
        if not isinstance(values, dict) or set(values) - {"weight_bits", "activation_bits"}:
            raise ValueError("Invalid precision settings")
        merged = base | values
        w, a = merged["weight_bits"], merged["activation_bits"]
        if type(w) is not int or w not in (4, 8) or type(a) is not int or a != 8:
            raise ValueError("Supported precisions are W4A8 and W8A8")
        return merged

    default = apply({"weight_bits": bits, "activation_bits": 8}, cfg.get("default", {}))
    return {name: apply(default, overrides.get(name, {}))["weight_bits"] for name in names}
