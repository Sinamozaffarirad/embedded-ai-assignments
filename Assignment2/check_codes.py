import ctypes as ct
import os
import subprocess
from pathlib import Path

import torch

from quantization.int4 import pack_int4


class Layer(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("weight", "bias")]
    _fields_ += [(name, ct.c_int) for name in "bits in out zx zy m shift".split()]
    _fields_ += [(name, ct.c_float) for name in ("sx", "sw", "sy")]


def build_checker():
    root = Path(__file__).resolve().parent
    library = root / "tmp" / ("check.dll" if os.name == "nt" else "check.so")
    library.parent.mkdir(exist_ok=True)
    subprocess.run(["gcc", "-std=c11", "-O3", "-shared", "-fPIC", "-ffp-contract=off",
                    str(root / "converters" / "kernels.c"), "-o", str(library), "-lm"], check=True)
    lib = ct.CDLL(str(library))
    lib.linear.argtypes = [ct.POINTER(Layer), ct.c_void_p, ct.c_void_p, ct.c_int]
    lib.conv2d.argtypes = [ct.POINTER(Layer), ct.POINTER(ct.c_int), ct.c_void_p, ct.c_void_p, ct.c_int]
    lib.linear.restype = lib.conv2d.restype = None
    lib.scale_output.argtypes = [ct.c_int] * 4
    lib.scale_output.restype = ct.c_uint8
    lib.quantize.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_float, ct.c_int]
    lib.quantize.restype = None
    lib.relu_pool.argtypes = [ct.c_void_p, ct.c_void_p] + [ct.c_int] * 9
    lib.relu_pool.restype = None
    return lib


def compare(lib, layer, qx, qy, source=None):
    x = qx.contiguous()
    out = torch.empty(qy.shape, dtype=torch.uint8)
    w = layer.weight.contiguous()
    if layer.bits == 4:
        w = torch.frombuffer(bytearray(pack_int4(w)), dtype=torch.uint8)
    rows = len(layer.weight)
    width = layer.weight.numel() // rows
    spec = Layer(w.data_ptr(), layer.bias.data_ptr() if layer.has_bias else None,
                 layer.bits, width, rows, layer.zx, layer.zy, layer.m, layer.shift,
                 layer.sx, layer.sw, layer.sy)
    if layer.conv is None:
        lib.linear(ct.byref(spec), x.data_ptr(), out.data_ptr(), x.numel() // width)
    else:
        stride, padding, dilation, groups = layer.conv
        args = (ct.c_int * 12)(*x.shape[1:], *layer.weight.shape[2:], *stride,
                               *padding, *dilation, groups)
        lib.conv2d(ct.byref(spec), args, x.data_ptr(), out.data_ptr(), len(x))
    torch.testing.assert_close(out, qy, atol=0, rtol=0)
