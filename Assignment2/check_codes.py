import ctypes
import os
import subprocess
from pathlib import Path

import torch.nn.functional as F


def build_checker():
    root = Path(__file__).resolve().parent
    library = root / "tmp" / ("check.dll" if os.name == "nt" else "check.so")
    library.parent.mkdir(exist_ok=True)
    subprocess.run(["gcc", "-std=c11", "-O3", "-shared", "-fPIC",
                    str(root / "tests" / "check.c"), "-o", str(library)], check=True)
    lib = ctypes.CDLL(str(library))
    lib.differences.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 7
    lib.differences.restype = ctypes.c_size_t
    lib.scale_output.argtypes = [ctypes.c_int] * 4
    lib.scale_output.restype = ctypes.c_uint8
    return lib


def compare(lib, layer, qx, qy):
    w = layer.weight.flatten(1).contiguous()
    cols, width = w.shape
    if layer.conv is not None:
        (sh, sw), (ph, pw), (dh, dw), groups = layer.conv
        kh, kw = layer.weight.shape[2:]
        qx = F.pad(qx, (pw, pw, ph, ph), value=layer.zx)
        patches = qx.unfold(2, (kh - 1) * dh + 1, sh).unfold(3, (kw - 1) * dw + 1, sw)
        qx = patches[..., ::dh, ::dw].permute(0, 2, 3, 1, 4, 5)
        qy = qy.permute(0, 2, 3, 1)
    else:
        groups = 1
    x = qx.reshape(-1, groups, width)
    y = qy.reshape(-1, groups, cols // groups)
    for i in range(groups):
        data = [x[:, i].contiguous(), w.chunk(groups)[i],
                layer.bias.chunk(groups)[i], y[:, i].contiguous()]
        errors = lib.differences(*(t.data_ptr() for t in data), len(x), width,
                                 cols // groups, layer.zx, layer.zy, layer.m, layer.shift)
        if errors:
            raise AssertionError(f"{errors} output codes differ from C")
