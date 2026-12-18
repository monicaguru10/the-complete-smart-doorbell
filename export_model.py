"""
export_model.py -- put one of your models into the doorbell sketch.

    python export_model.py model_word.npz    --as word       # writes doorbell_system/word_model.h
    python export_model.py model_gesture.npz --as gesture    # writes doorbell_system/gesture_model.h

The .npz files are the ones your notebooks save (save_float / save_int), exactly as in
Assignments 3 and 4. A model can be float or int8, with any weight bits.

    word model:     49 frames x 13 MFCCs = 637 inputs -> 6 outputs (on off stop go _unknown _silence)
    gesture model: 100 samples x 6 axes  = 600 inputs -> 6 outputs (idle wave circle shake knock tilt)
"""
import argparse
import os

import numpy as np

KINDS = {
    "word": dict(prefix="WORD", channels=13, frames=49, classes=["on", "off", "stop", "go", "_unknown", "_silence"]),
    "gesture": dict(prefix="GEST", channels=6, frames=100, classes=["idle", "wave", "circle", "shake", "knock", "tilt"]),
}


def fail(msg):
    raise SystemExit(f"export_model.py: {msg}")


def arr(name, a, ctype, per_line=16):
    flat = a.ravel()
    def cfloat(v):                      # a C float literal: 0 -> 0.0f, 1e-05 -> 1e-05f
        t = f"{float(v):.9g}"
        return (t if any(c in t for c in ".en") else t + ".0") + "f"
    fmt = cfloat if ctype == "float" else str
    body = ",\n  ".join(", ".join(fmt(v) for v in flat[i:i + per_line]) for i in range(0, len(flat), per_line))
    return f"alignas(16) static const {ctype} {name}[{len(flat)}] = {{\n  {body}\n}};\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--as", dest="role", choices=list(KINDS), required=True)
    a = ap.parse_args()
    K = KINDS[a.role]; P = K["prefix"]
    d = np.load(a.model, allow_pickle=False)
    for k in ("kind", "name", "mu", "sd"):
        if k not in d: fail(f"{a.model} has no '{k}'. Save it with the notebook's save_float() or save_int().")
    kind, name = str(d["kind"]), str(d["name"])
    mu, sd = d["mu"].astype(np.float32).ravel(), d["sd"].astype(np.float32).ravel()
    if mu.size != K["channels"] or sd.size != K["channels"]:
        fail(f"a {a.role} model needs {K['channels']} mu and sd values, this file has {mu.size}. Is it the right model?")
    pre = "W" if kind == "float" else "Wq"
    n = 0
    while f"{pre}{n}" in d: n += 1
    if n == 0: fail(f"no {pre}0 in the file")
    Ws = [d[f"{pre}{i}"] for i in range(n)]
    sizes = [Ws[0].shape[1]] + [W.shape[0] for W in Ws]
    want = K["frames"] * K["channels"]
    if sizes[0] != want: fail(f"a {a.role} model must take {K['frames']} x {K['channels']} = {want} inputs, not {sizes[0]}")
    if sizes[-1] != len(K["classes"]): fail(f"the last layer must give {len(K['classes'])} outputs, not {sizes[-1]}")
    if n > 6 or max(sizes) > 1024: fail("at most 6 layers, none wider than 1024")
    for i in range(1, n):
        if Ws[i].shape[1] != Ws[i - 1].shape[0]: fail(f"layer {i} takes {Ws[i].shape[1]} inputs but layer {i-1} gives {Ws[i-1].shape[0]}")

    h = [f"// {a.role}_model.h -- written by export_model.py from {os.path.basename(a.model)}. Do not edit; export again.",
         "#pragma once", '#include "mlp.h"',
         f"static const int {P}_SIZES[{n + 1}] = {{{', '.join(map(str, sizes))}}};",
         arr(f"{P}_MU", mu, "float"), arr(f"{P}_SD", sd, "float")]
    if kind == "float":
        for i in range(n):
            h += [arr(f"{P}_L{i}_W", d[f"W{i}"].astype(np.float32), "float"), arr(f"{P}_L{i}_B", d[f"b{i}"].astype(np.float32), "float")]
        bits, in_scale, out_scale, req = 32, 0.0, 0.0, [0.0]
        summary = "float32"
    else:
        bits = int(d["bits"])
        if not 2 <= bits <= 8: fail("bits must be 2 to 8")
        qmax = 2 ** (bits - 1) - 1
        req = []
        for i in range(n):
            for k in (f"bq{i}", f"w_scale{i}", f"in_scale{i}"):
                if k not in d: fail(f"no '{k}' in the file")
            W, b = d[f"Wq{i}"], d[f"bq{i}"]
            if W.dtype != np.int8: fail(f"Wq{i} must be int8, it is {W.dtype}")
            if np.abs(W.astype(int)).max() > qmax: fail(f"Wq{i} has values outside +-{qmax} for {bits}-bit weights")
            if not np.issubdtype(b.dtype, np.integer): fail(f"bq{i} must be integers (int32), it is {b.dtype}")
            if b.shape != (W.shape[0],): fail(f"bq{i} must have {W.shape[0]} values")
            h += [arr(f"{P}_L{i}_W", W, "int8_t", 32), arr(f"{P}_L{i}_B", b.astype(np.int32), "int32_t")]
            if i < n - 1: req.append(float(d[f"in_scale{i}"]) * float(d[f"w_scale{i}"]) / float(d[f"in_scale{i+1}"]))
        in_scale = float(d["in_scale0"])
        out_scale = float(d[f"in_scale{n-1}"]) * float(d[f"w_scale{n-1}"])
        summary = f"int8 storage, {bits}-bit weights"
    h += [arr(f"{P}_REQUANT", np.array(req, np.float32), "float"),
          f"static const void *const {P}_W[{n}] = {{{', '.join(f'{P}_L{i}_W' for i in range(n))}}};",
          f"static const void *const {P}_B[{n}] = {{{', '.join(f'{P}_L{i}_B' for i in range(n))}}};",
          f"static const MlpModel {P}_MODEL = {{\"{name}\", {int(kind == 'int8')}, {bits}, {n}, {P}_SIZES, {P}_W, {P}_B, "
          f"{K['channels']}, {P}_MU, {P}_SD, {float(np.float32(in_scale)):.9g}{"" if "." in f"{float(np.float32(in_scale)):.9g}" or "e" in f"{float(np.float32(in_scale)):.9g}" else ".0"}f, {P}_REQUANT, {float(np.float32(out_scale)):.9g}{"" if "." in f"{float(np.float32(out_scale)):.9g}" or "e" in f"{float(np.float32(out_scale)):.9g}" else ".0"}f, "
          f"\"{','.join(K['classes'])}\", {len(K['classes'])}}};"]
    out = os.path.join("doorbell_system", f"{a.role}_model.h")
    open(out, "w").write("\n".join(h) + "\n")
    params = sum(W.size + W.shape[0] for W in Ws)
    print(f"wrote {out}: {a.role} model '{name}', {summary}, layers {' -> '.join(map(str, sizes))}, {params:,} parameters")


if __name__ == "__main__":
    main()
