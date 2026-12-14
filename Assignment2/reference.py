import math

import torch
import torch.nn as nn
import torch.nn.functional as F


INT32_MAX = 2**31 - 1


def quantize(x, scale, zero):
    return (torch.round(x / scale) + zero).clamp(0, 255).byte()


def multiplier(ratio):
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Invalid scale ratio")
    for shift in range(62, -1, -1):
        m = round(ratio * (1 << shift))
        if 0 < m <= INT32_MAX:
            return m, shift
    raise OverflowError("Scale ratio outside fixed point range")


def requantize(acc, m, shift, zero):
    product = acc.long() * m
    if shift:
        whole = product >> shift
        rem = product & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        up = (rem > half) | ((rem == half) & (whole % 2 == 1))
        product = whole + up
    return (product + zero).clamp(0, 255).byte()


class IntegerLayer(nn.Module):
    def __init__(self, layer, output_params, check=None):
        super().__init__()
        self.check = check
        self.control = None
        self.bits = 4 if layer.w_qmax == 7 else 8
        self.has_bias = layer.bias is not None
        self.sx = layer.a_scale.item()
        self.zx = int(layer.a_zero_point.item())
        self.sw = layer.w_scale.item()
        self.sy, self.zy = output_params
        step = self.sx * self.sw
        self.m, self.shift = multiplier(step / self.sy)
        self.conv = None
        if layer.weight.ndim == 4:
            self.conv = (layer.stride, layer.padding, layer.dilation, layer.groups)

        w = (layer.weight.detach() / self.sw).round().clamp(layer.w_qmin, layer.w_qmax)
        self.register_buffer("weight", w.to(torch.int8))
        b = torch.zeros(len(w), dtype=torch.float64)
        if layer.bias is not None:
            b = layer.bias.detach().double()
        qb = (b / step).round()
        if not ((qb >= -2**31) & (qb <= INT32_MAX)).all():
            raise OverflowError("Bias does not fit in int32")
        self.register_buffer("bias", qb.int())
        radius = max(self.zx, 255 - self.zx)
        bound = self.bias.long().abs() + radius * self.weight.long().flatten(1).abs().sum(1)
        self.bound = bound.max().item()
        if self.bound > INT32_MAX:
            raise OverflowError("Possible int32 overflow in dot product")
        self.max_acc = 0
        self.checked = 0
        self.scale_differences = 0
        self.bias_differences = 0
        self.bias_residual = b / step - qb

    def accumulate(self, qx):
        x = qx.long() - self.zx
        if self.conv is None:
            acc = F.linear(x, self.weight.long(), self.bias.long())
        else:
            acc = F.conv2d(x, self.weight.long(), self.bias.long(), *self.conv)
        self.max_acc = max(self.max_acc, acc.abs().max().item())
        if self.max_acc > INT32_MAX:
            raise OverflowError("Accumulator outside int32")
        return acc

    def direct(self, acc, original_bias=False):
        x = acc.double()
        if original_bias and self.has_bias:
            x += self.bias_residual.view(1, -1, 1, 1) if self.conv else self.bias_residual
        scaled = (x * (self.sx * self.sw / self.sy)).round()
        return (scaled + self.zy).clamp(0, 255).byte()

    def codes(self, qx, source=None):
        acc = self.accumulate(qx)
        if self.control is not None:
            return self.control(acc)
        qy = requantize(acc, self.m, self.shift, self.zy)
        if self.check is not None:
            self.check(self, qx, qy, source)
            self.checked += qy.numel()
            direct = self.direct(acc)
            self.scale_differences += (qy != direct).sum().item()
            if self.has_bias:
                self.bias_differences += (self.direct(acc, True) != direct).sum().item()
        return qy

    def forward(self, x):
        qy = self.codes(quantize(x, self.sx, self.zx), x)
        return (qy.float() - self.zy) * self.sy


def cifar_forward(model, x):
    q = quantize(x, model.conv1.sx, model.conv1.zx)
    layers = [model.conv1, model.conv2, model.fc1, model.fc2]
    for layer, next_layer in zip(layers, layers[1:]):
        q = layer.codes(q).clamp_min(layer.zy)
        if layer.conv is not None:
            q = model.pool(q)
        if layer is model.conv2:
            q = q.flatten(1)
        m, shift = multiplier(layer.sy / next_layer.sx)
        q = requantize(q.long() - layer.zy, m, shift, next_layer.zx)
    q = model.fc2.codes(q)
    return (q.float() - model.fc2.zy) * model.fc2.sy
