"""Versioned companion package. The PICO navigation formats remain separate."""
import ctypes as ct
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .scenes import ROOT, digest

FEATURES = ["normalized_mass", "local_strain_x4", "scaled_gradient_x25",
            "clearance_x2_m", "iteration_progress", "mass_diagonal_fraction"]
HIDDEN = 8
COUNT = HIDDEN * (len(FEATURES) + 2) + 1
VERSION = "forge-mlp-v1"
MODEL = ROOT / "models"
LIBRARY = ROOT / "build" / ("forge.dll" if os.name == "nt" else "libforge.so")


def load_arrays(path, entry, precision):
    raw = (path / ("step." + precision)).read_bytes()
    if len(raw) != entry["bytes"] or digest(raw) != entry["sha256"]:
        raise ValueError("Model checksum or size mismatch")
    if precision == "float":
        if len(raw) != COUNT * 4:
            raise ValueError("Incorrect floating model shape")
        params = np.frombuffer(raw, dtype="<f4").copy()
        if not np.isfinite(params).all():
            raise ValueError("Non-finite parameters")
        return params, None
    packed_count = COUNT if precision == "int8" else (COUNT + 1) // 2
    if len(raw) != packed_count + 16:
        raise ValueError("Incorrect packed model shape")
    scale = np.frombuffer(raw[:16], dtype="<f4").copy()
    if not np.isfinite(scale).all() or (scale <= 0).any() or scale.tolist() != entry["scales"]:
        raise ValueError("Incorrect packed scales")
    return np.frombuffer(raw[16:], dtype=np.uint8).copy(), scale


class Model:
    def __init__(self, path=MODEL, library=LIBRARY):
        path = Path(path)
        self.manifest = json.loads((path / "manifest.json").read_bytes())
        if (self.manifest["version"], self.manifest["features"], self.manifest["parameters"],
            self.manifest["hidden"]) != (VERSION, FEATURES, COUNT, HIDDEN):
            raise ValueError("Incompatible model feature layout")
        self.arrays = {p: load_arrays(path, self.manifest["artifacts"][p], p)
                       for p in ("float", "int8", "int4")}
        self.lib = None
        if library and Path(library).is_file():
            self.lib = ct.CDLL(str(Path(library).resolve()))
            self.lib.forge_id.restype = ct.c_char_p
            if self.lib.forge_id().decode() != self.manifest["artifacts"]["float"]["sha256"]:
                raise ValueError("Native runtime was compiled for different weights")
            args = [ct.c_void_p, ct.c_size_t, ct.c_void_p]
            self.lib.forge_float.argtypes = args + [ct.c_void_p, ct.c_int, ct.c_int]
            self.lib.forge_special.argtypes = args
            self.lib.forge_packed.argtypes = args + [ct.c_void_p, ct.c_void_p, ct.c_int]
            for fn in (self.lib.forge_float, self.lib.forge_special, self.lib.forge_packed):
                fn.restype = None
        self.gpu = None

    def reference(self, x, params=None):
        params = self.arrays["float"][0] if params is None else params
        # Preserve reference C99's float32 accumulation order at branch boundaries.
        weights = params[:48].reshape(HIDDEN, len(FEATURES))
        hidden = np.broadcast_to(params[48:56], (len(x), HIDDEN)).copy()
        for feature in range(len(FEATURES)):
            hidden += x[:, feature, None] * weights[:, feature]
        np.maximum(hidden, 0., out=hidden)
        output = np.full(len(x), np.float32(1.) + params[64], dtype=np.float32)
        for h in range(HIDDEN):
            output += hidden[:, h] * params[56 + h]
        return np.clip(output, .25, 2.5)

    def predict(self, x, mode, out):
        if mode == "webgpu":
            self.gpu.predict(x, out)
        elif mode == "learned" and self.lib is None:
            out[:] = self.reference(x)
        elif self.lib is None:
            raise ValueError("Build the native runtime to select this backend")
        else:
            args = [x.ctypes.data, len(x), out.ctypes.data]
            if mode == "learned":
                self.lib.forge_float(*args, self.arrays["float"][0].ctypes.data, len(FEATURES), HIDDEN)
            elif mode == "specialized":
                self.lib.forge_special(*args)
            elif mode in ("int8", "int4"):
                packed, scale = self.arrays[mode]
                self.lib.forge_packed(*args, packed.ctypes.data, scale.ctypes.data, int(mode[-1]))
            else:
                raise ValueError("Unknown inference backend")
        return out


def export(params, destination=MODEL, training=None):
    destination.mkdir(parents=True, exist_ok=True)
    params = np.asarray(params, dtype="<f4")
    manifest = dict(version=VERSION, parameters=COUNT, features=FEATURES, hidden=HIDDEN,
                    training=training, artifacts={})
    if params.shape != (COUNT,) or not np.isfinite(params).all():
        raise ValueError("Unexpected parameter layout")
    chunks = np.split(params, [48, 56, 64])
    for kind, limit in (("float", 0), ("int8", 127), ("int4", 7)):
        scales = None
        if kind == "float":
            raw = params.tobytes()
        else:
            scales = np.array([max(float(np.abs(c).max()) / limit, 1e-9) for c in chunks], dtype="<f4")
            q = np.concatenate([np.rint(c / s).clip(-limit, limit) for c, s in zip(chunks, scales)]).astype(np.int8)
            if kind == "int8":
                packed = q.tobytes()
            else:
                nibbles = np.pad(q, (0, len(q) % 2)).astype(np.uint8) & 15
                packed = (nibbles[::2] | (nibbles[1::2] << 4)).tobytes()
            raw = scales.tobytes() + packed
        (destination / ("step." + kind)).write_bytes(raw)
        manifest["artifacts"][kind] = dict(bytes=len(raw), sha256=digest(raw),
                                            scales=None if scales is None else scales.tolist(),
                                            scale_bytes=0 if scales is None else 16)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def build(compiler=None):
    model = Model(library=None)
    compiler = compiler or shutil.which("gcc") or shutil.which("clang")
    if compiler is None and Path("C:/msys64/ucrt64/bin/gcc.exe").is_file():
        compiler = "C:/msys64/ucrt64/bin/gcc.exe"
    if compiler is None:
        raise RuntimeError("Install GCC or Clang, or pass --cc")
    LIBRARY.parent.mkdir(exist_ok=True)
    params = model.arrays["float"][0]
    lines = [f'#define FORGE_ID "{model.manifest["artifacts"]["float"]["sha256"]}"',
             "#ifndef FORGE_PORTABLE_ONLY", "static const float weights[65] = {"]
    lines += ["    " + ", ".join(float(n).hex() + "f" for n in params[i:i + 8]) + ","
              for i in range(0, COUNT, 8)]
    lines.append("};")
    lines.append("static float pinned(const float *x) {")
    for h in range(HIDDEN):
        expr = " + ".join(f"x[{f}] * weights[{h * 6 + f}]" for f in range(6))
        lines.append(f"    const float h{h} = relu(weights[{48+h}] + {expr});")
    expr = " + ".join(f"h{h} * weights[{56+h}]" for h in range(HIDDEN))
    lines.extend([f"    return bound(1.0f + weights[64] + {expr});", "}", "#endif"])
    (LIBRARY.parent / "pinned.h").write_text("\n".join(lines) + "\n", encoding="ascii")
    environment = os.environ.copy()
    compiler_dir = str(Path(compiler).resolve().parent)
    environment["PATH"] = compiler_dir + os.pathsep + environment.get("PATH", "")
    options = ["-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-shared"]
    sizes = {}
    for name, define in (("portable-float", ["-DFORGE_PORTABLE_ONLY"]),
                         ("specialized-float", ["-DFORGE_FLOAT_ONLY"]), ("forge", [])):
        destination = LIBRARY.with_name(name + LIBRARY.suffix)
        temporary = destination.with_name(name + "-new" + LIBRARY.suffix)
        subprocess.run([compiler, *options, *define, "-I", str(LIBRARY.parent),
                        str(ROOT / "runtime" / "inference.c"), "-o", str(temporary)], check=True, env=environment)
        temporary.replace(destination)
        sizes[name] = destination.stat().st_size
    receipt = dict(version=VERSION, sizes=sizes, options=options,
                   compiler=subprocess.check_output([compiler, "--version"], env=environment, text=True).splitlines()[0],
                   target=subprocess.check_output([compiler, "-dumpmachine"], env=environment, text=True).strip())
    (LIBRARY.parent / "native.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return LIBRARY
