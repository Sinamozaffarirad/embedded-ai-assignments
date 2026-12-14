import json
import math
import shutil
from pathlib import Path

import torch
from torch import nn

from quantization.int4 import pack_int4, unpack_int4
from reference import multiplier


HERE = Path(__file__).resolve().parent
BUILD = ["gcc", "-std=c11", "-O3", "-ffp-contract=off", "main.c", "model.c", "kernels.c", "-o", "model", "-lm"]


def numbers(values):
    return ", ".join(str(x) for x in values)


def literal(x):
    return float(x).hex() + "f"


def symbol(name):
    return "p_" + name.replace(".", "_")


class Export:
    def __init__(self, model, layers, folder):
        self.model = model
        self.layers = layers
        self.folder = folder
        self.arrays = {}
        self.shared = {}
        self.specs = []
        self.descriptors = []
        self.work = {}
        self.info = {}
        self.lines = []
        self.macros = {}
        self.language = hasattr(model, "encoder") or hasattr(model, "blocks")

    def tensor(self, name, x, bits=32, role="parameter"):
        if x is None:
            return "NULL"
        key = (x.data_ptr(), tuple(x.shape), bits)
        if key in self.shared:
            return self.shared[key]
        array = x.detach().contiguous().cpu()
        if bits == 4:
            packed = pack_int4(array)
            if not torch.equal(unpack_int4(packed, x.numel()), array.flatten()):
                raise ValueError(name)
            array = torch.frombuffer(bytearray(packed), dtype=torch.uint8)
        dtype = {torch.int32: "int32_t", torch.float32: "float",
                 torch.int8: "int8_t", torch.uint8: "uint8_t"}[array.dtype]
        ident = symbol(name)
        self.arrays[ident] = (array, {"name": name, "role": role, "shape": list(x.shape),
                                     "elements": x.numel(), "dtype": dtype, "bytes": array.nbytes})
        self.shared[key] = ident
        return ident

    def layer(self, name, inp, out):
        src = self.model.get_submodule(name)
        ref = self.layers.get(name)
        ident = symbol(name)
        width = src.weight[0].numel()
        count = len(src.weight)
        if ref is None and self.layers:
            raise ValueError("Missing quantization for " + name)
        bits = ref.bits if ref else 32
        w = self.tensor(name+".weight", ref.weight if ref else src.weight, bits, "weight")
        bias = ref.bias if ref and ref.has_bias else src.bias
        b = self.tensor(name+".bias", bias, 32, "bias")
        params = [w, b, bits, width, count]
        record = {"module": type(src).__name__, "shape": list(src.weight.shape),
                  "weight_bits": bits, "activation_bits": 8 if ref else 32,
                  "input": list(inp), "output": list(out), "weight": w, "bias": b,
                  "num_weights": src.weight.numel(), "weight_bytes": self.arrays[w][1]["bytes"]}
        record["weight_dtype"] = self.arrays[w][1]["dtype"]
        record["bias_dtype"] = self.arrays[b][1]["dtype"] if bias is not None else None
        record["bias_bytes"] = self.arrays[b][1]["bytes"] if bias is not None else 0
        record["kernel_input_dtype"] = record["kernel_output_dtype"] = "uint8_t" if ref else "float"
        if ref:
            ratio = ref.sx * ref.sw / ref.sy
            record.update(sx=ref.sx, zx=ref.zx, sw=ref.sw, zw=0, sy=ref.sy, zy=ref.zy,
                          M=ref.m, R=ref.shift, bias_scale=ref.sx*ref.sw, int32_bound=ref.bound,
                          ratio_error=abs(ref.m / 2**ref.shift - ratio),
                          boundary="float32->uint8->float32" if self.language else "uint8->uint8")
            params += [ref.zx, ref.zy, ref.m, ref.shift, literal(ref.sx), literal(ref.sw), literal(ref.sy)]
        else:
            params += [0]*7
        self.info[name] = record
        self.specs.append(f"static const Layer {ident} = {{{numbers(params)}}};")
        self.descriptors.append(ident)
        return ident

    def buffer(self, name, n, dtype="float"):
        self.work[name] = (dtype, max(n, self.work.get(name, (None, 0))[1]))

    def emit(self, line):
        self.lines.append("    " + line)

    def trace(self, x, y, ni, no):
        self.emit(f"if (trace_file && (fwrite({x}, 1, {ni}, trace_file) != {ni} || "
                  f"fwrite({y}, 1, {no}, trace_file) != {no})) return 2;")

    def image(self, shape):
        layers = [(n, m) for n, m in self.model.named_modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
        dtype = "uint8_t" if self.layers else "float"
        size = math.prod(shape)
        self.buffer("a", size, dtype)
        if self.layers:
            ident = symbol(layers[0][0])
            self.emit(f"quantize(x, a, {size}, {ident}.sx, {ident}.zx);")
        else:
            self.emit("memcpy(a, x, INPUT_COUNT*sizeof(float));")
        for index, (name, src) in enumerate(layers):
            last = index == len(layers)-1
            if isinstance(src, nn.Conv2d):
                c, h, w = shape
                kh, kw = src.kernel_size
                sh, sw = src.stride
                ph, pw = src.padding
                dh, dw = src.dilation
                oh = (h + 2*ph - dh*(kh-1) - 1)//sh + 1
                ow = (w + 2*pw - dw*(kw-1) - 1)//sw + 1
                oc = src.out_channels
                out = (oc, oh, ow)
                ident = self.layer(name, shape, out)
                spec = [c, h, w, kh, kw, sh, sw, ph, pw, dh, dw, src.groups]
                self.specs.append(f"static const Conv {ident}_shape = {{{numbers(spec)}}};")
                self.descriptors.append(ident+"_shape")
                self.info[name].update(stride=src.stride, padding=src.padding,
                                       dilation=src.dilation, groups=src.groups)
                self.emit(f"conv2d(&{ident}, &{ident}_shape, a, b, 1);")
                pool = self.model.pool.kernel_size
                if not isinstance(pool, int) or self.model.pool.stride != pool:
                    raise ValueError("Expected square non-overlapping pooling")
            else:
                oc, oh, ow, pool = src.out_features, 1, 1, 1
                if math.prod(shape) != src.in_features:
                    raise ValueError(name)
                out = (oc,)
                ident = self.layer(name, (src.in_features,), out)
                fn = "linear" if self.layers else "linear_fp"
                self.emit(f"{fn}(&{ident}, a, b, 1);")
            self.buffer("b", math.prod(out), dtype)
            if self.layers:
                self.trace("a", "b", math.prod(shape), math.prod(out))
            if last:
                if self.layers:
                    self.emit(f"dequantize(b, y, {oc}, {ident}.sy, {ident}.zy);")
                else:
                    self.emit("memcpy(y, b, OUTPUT_COUNT*sizeof(float));")
                break
            shape = (oc, oh//pool, ow//pool)
            self.buffer("a", math.prod(shape), dtype)
            m, r, z = 0, 0, 0
            next_name = layers[index+1][0]
            if self.layers:
                ref, nxt = self.layers[name], self.layers[next_name]
                m, r = multiplier(ref.sy / nxt.sx)
                z = nxt.zx
                self.info[name]["next"] = {"name": next_name, "relu": True, "pool": pool,
                                           "flatten": isinstance(src, nn.Conv2d) and
                                                      isinstance(layers[index+1][1], nn.Linear),
                                           "M": m, "R": r, "sx": nxt.sx, "zx": z,
                                           "ratio_error": abs(ref.sy / nxt.sx - m / 2**r)}
            self.emit(f"relu_pool(b, a, {oc}, {oh}, {ow}, {pool}, {ident}.bits, "
                      f"{ident}.zy, {m}, {r}, {z});")

    def project(self, name, src, dst):
        layer = self.model.get_submodule(name)
        n, k = layer.in_features, layer.out_features
        ni, no = self.t*n, self.t*k
        ident = self.layer(name, (self.t, n), (self.t, k))
        self.buffer(dst, no)
        if self.layers:
            self.buffer("qx", ni, "uint8_t")
            self.buffer("qy", no, "uint8_t")
            self.emit(f"if (trace_file && fwrite({src}, sizeof(float), {ni}, trace_file) != {ni}) return 2;")
            self.emit(f"quantize({src}, qx, {ni}, {ident}.sx, {ident}.zx);")
            self.emit(f"linear(&{ident}, qx, qy, STEPS);")
            self.trace("qx", "qy", ni, no)
            self.emit(f"dequantize(qy, {dst}, {no}, {ident}.sy, {ident}.zy);")
        else:
            self.emit(f"linear_fp(&{ident}, {src}, {dst}, STEPS);")

    def norm(self, name, src, dst):
        module = self.model.get_submodule(name)
        w = self.tensor(name+".weight", module.weight)
        b = self.tensor(name+".bias", getattr(module, "bias", None))
        self.buffer(dst, self.t*self.d)
        self.emit(f"norm({src}, {dst}, {w}, {b}, {literal(module.eps)});")

    def text(self, t):
        self.t = t
        model = self.model
        bert = hasattr(model, "encoder")
        embed = "embeddings.word_embeddings" if bert else "tok_embed"
        emb = model.get_submodule(embed)
        self.d = emb.embedding_dim
        self.macros.update(STEPS=t, DIM=self.d, VOCAB=emb.num_embeddings)
        self.buffer("hidden", t*self.d)
        self.buffer("context", t*self.d)
        self.buffer("scores", t)
        word = self.tensor(embed+".weight", emb.weight, role="embedding")
        value = f"{word}[x[i]*DIM+j]"
        if bert:
            pos = self.tensor("embeddings.position_embeddings.weight", model.embeddings.position_embeddings.weight)
            typ = self.tensor("embeddings.token_type_embeddings.weight", model.embeddings.token_type_embeddings.weight)
            value += f" + {pos}[i*DIM+j] + {typ}[j]"
        self.emit("for (int i = 0; i < STEPS; ++i) {")
        self.emit("    if (x[i] < 0 || x[i] >= VOCAB) return 1;")
        self.emit(f"    for (int j = 0; j < DIM; ++j) hidden[i*DIM+j] = {value};")
        self.emit("}")
        if bert:
            self.norm("embeddings.LayerNorm", "hidden", "hidden")
        for i, block in enumerate(model.encoder if bert else model.blocks):
            root = f"encoder.{i}." if bert else f"blocks.{i}."
            prefix = root + ("attention.self." if bert else "attn.")
            att = block.attention.self if bert else block.attn
            heads = att.n_heads
            kv = heads if bert else att.n_kv_heads
            if not bert:
                self.norm(root+"attn_norm", "hidden", "normalized")
            for dest, key in zip("qkv", ("query", "key", "value")):
                self.project(prefix+(key if bert else dest+"_proj"), "hidden" if bert else "normalized", dest)
            if not bert:
                cosine = self.tensor(prefix+"rope.cos", att.rope.cos, role="rope")
                sine = self.tensor(prefix+"rope.sin", att.rope.sin, role="rope")
                for var, count in (("q", heads), ("k", kv)):
                    self.emit(f"rope({var}, {count}, {att.head_dim}, {cosine}, {sine});")
            self.emit(f"attention(q, k, v, context, {heads}, {kv}, {int(not bert)}, scores);")
            proj = "attention.output.dense" if bert else "attn.out_proj"
            self.project(root+proj, "context", "out")
            self.emit("residual(hidden, out);")
            if bert:
                self.norm(root+"attention.output.LayerNorm", "hidden", "hidden")
                self.project(root+"intermediate.dense", "hidden", "wide")
                self.emit(f"gelu(wide, {t*block.intermediate.dense.out_features});")
                self.project(root+"output.dense", "wide", "out")
                self.emit("residual(hidden, out);")
                self.norm(root+"output.LayerNorm", "hidden", "hidden")
            else:
                self.norm(root+"ffn_norm", "hidden", "normalized")
                self.project(root+"ffn.gate_proj", "normalized", "wide")
                self.project(root+"ffn.up_proj", "normalized", "up")
                self.emit(f"for (int j = 0; j < {t*block.ffn.up_proj.out_features}; ++j)")
                self.emit("    wide[j] = wide[j] / (1.0f + expf(-wide[j])) * up[j];")
                self.project(root+"ffn.down_proj", "wide", "out")
                self.emit("residual(hidden, out);")
        if bert:
            self.project("mlm_transform.dense", "hidden", "out")
            self.emit("gelu(out, STEPS*DIM);")
            self.norm("mlm_transform.LayerNorm", "out", "hidden")
            self.project("decoder", "hidden", "logits")
        else:
            self.norm("final_norm", "hidden", "hidden")
            self.project("lm_head", "hidden", "logits")
        self.emit("for (int i = 0; i < STEPS; ++i)")
        self.emit("    for (int j = 0; j < VOCAB; ++j) y[j*STEPS+i] = logits[i*VOCAB+j];")

    def save(self, x, report):
        folder = self.folder
        folder.mkdir(parents=True, exist_ok=True)
        shape = tuple(x.shape[1:])
        output = self.model(x[:1])
        self.macros.update(INPUT_COUNT=x[0].numel(), OUTPUT_COUNT=output.numel())
        if self.language:
            self.text(shape[0])
        else:
            self.image(shape)
        targets = {n for n, m in self.model.named_modules() if isinstance(m, (nn.Linear, nn.Conv2d))}
        if set(self.info) != targets:
            raise ValueError("Export did not cover all target layers")
        for filename in ("kernels.h", "kernels.c", "main.c", "transformer.h"):
            if filename != "transformer.h" or self.language:
                shutil.copyfile(HERE / filename, folder / filename)
        with (folder / "model_weights.h").open("w", encoding="ascii") as f:
            for ident, (a, meta) in self.arrays.items():
                f.write(f"static const {meta['dtype']} {ident}[] = {{\n")
                values = a.flatten().tolist()
                encode = literal if a.is_floating_point() else str
                for i in range(0, len(values), 32):
                    f.write(",".join(map(encode, values[i:i+32])) + ",\n")
                f.write("};\n")
            f.write("\n".join(self.specs)+"\n")

        typedef = "int64_t" if self.language else "float"
        defines = "\n".join(f"#define {k} {v}" for k, v in self.macros.items())
        header = f"""#ifndef MODEL_H
#define MODEL_H
#include <stdint.h>
#include <stdio.h>
{defines}
typedef {typedef} input_t;
extern FILE *trace_file;
int model_forward(const input_t *x, float *y, size_t batch);
size_t target_weight_bytes(void);
size_t tensor_bytes(void);
size_t descriptor_bytes(void);
size_t workspace_bytes(void);
#endif
"""
        (folder / "model.h").write_text(header)
        source = ['#include "model.h"', '#include "kernels.h"', '#include "model_weights.h"',
                  '#include <string.h>']
        if self.language:
            source.append('#include "transformer.h"')
        source.append("FILE *trace_file;")
        for name, (dtype, n) in self.work.items():
            source.append(f"static {dtype} {name}[{n}];")
        weights = list(dict.fromkeys(layer["weight"] for layer in self.info.values()))
        for name, keys in [("target_weight", weights), ("tensor", self.arrays), ("descriptor", self.descriptors),
                           ("workspace", self.work)]:
            expr = " +\n        ".join(f"sizeof({k})" for k in keys)
            source.append(f"size_t {name}_bytes(void) {{\n    return {expr};\n}}")
        source += ["static int forward_one(const input_t *x, float *y)", "{", *self.lines,
                   "    return 0;", "}", """
int model_forward(const input_t *x, float *y, size_t batch)
{
    for (size_t i = 0; i < batch; ++i) {
        int status = forward_one(x + i*INPUT_COUNT, y + i*OUTPUT_COUNT);
        if (status) return status;
    }
    return 0;
}"""]
        (folder / "model.c").write_text("\n".join(source)+"\n")
        x.contiguous().numpy().tofile(folder / "inputs.bin")
        tensors = {k: v[1] for k, v in self.arrays.items()}
        report.update(input_dtype=typedef, input_shape=list(x.shape),
                      output_shape=[len(x), *output.shape[1:]], output_dtype="float32",
                      layers=self.info, tensors=tensors, order=list(self.info),
                      tensor_bytes=sum(v["bytes"] for v in tensors.values()),
                      target_weight_bytes=sum(tensors[w]["bytes"] for w in weights),
                      workspace_bytes=sum(n*(1 if t == "uint8_t" else 4) for t, n in self.work.values()),
                      byte_order="little", compile=" ".join(BUILD), run="./model inputs.bin measured.bin 15")
        if any(v["weight_bits"] == 4 for v in self.info.values()):
            report["int4"] = "flat row-major, even low, odd high, two's complement, zero tail"
        if self.layers:
            report["rounding"] = "nearest, ties to even"
            report["accumulator"] = "int32"
            report["requantization"] = "int64 product with M, rounded division by 2**R"
            report["trace_per_layer"] = (["input_float32"] if self.language else []) + [
                "input_uint8", "output_uint8"]
            report["activation_dtype"] = "uint8_t"
        if "decoder" in self.info:
            report["shared_embedding"] = {"embedding": "p_embeddings_word_embeddings_weight",
                                          "decoder": self.info["decoder"]["weight"],
                                          "fp32_shared": not self.layers}
        if self.language:
            report["fp32_ops"] = ["embedding", "attention", "softmax", "residual"]
            report["fp32_ops"] += (["LayerNorm", "GELU"] if "decoder" in self.info
                                   else ["RMSNorm", "RoPE", "SiLU", "gating"])
            if not self.layers:
                report["fp32_ops"].append("Linear")
        else:
            report["input_layout"] = "NCHW"
            report["fp32_ops"] = (["input quantization", "output dequantization"] if self.layers
                                  else ["Conv2d", "ReLU", "MaxPool2d", "Linear"])
        (folder / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        return report
