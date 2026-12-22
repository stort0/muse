#!/usr/bin/env python3
"""Build the self-contained model.muse pack for Muse Glimmer 1.5 30B from raw HF snapshots.

Inputs:
  * BF16 model snapshot (meta-models/Muse-Glimmer-1.5-30B): target MLP source weights,
    tokenizer/config, and the CPU vision tower / mmproj when --nvfp4 is omitted;
  * optional NVFP4 target snapshot (meta-models/Muse-Glimmer-1.5-30B-NVFP4): released
    NVFP4 attention/embedding/head/norms and compressed MXFP8/NVFP4 vision weights;
  * NVFP4 DFlash assistant snapshot (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant):
    drafter weights;
  * optional llama.cpp imatrix (unsloth/Muse-Glimmer-1.5-30B-GGUF,
    imatrix_unsloth.gguf_file): activation-importance matrix for quantizing the target
    MLP directly from BF16;
  * bundled quantization-error ranking (tools/quant_rank.json): used to plan the mixed
    MLP type map when --type-map is omitted.

The target MLP is quantized in one step from BF16 to the mixed IQ4_XS / IQ3_XXS /
IQ3_S / Q4_K map (never requantized from NVFP4). With --nvfp4, target
attention/embedding/head/norms and vision are packed from Meta's released NVFP4
snapshot (reproducing the original QAD pack bit-for-bit); without it they are
quantized once from BF16. No .basalt pack is required.

Examples
--------
Full build of the exact original pack (quantize MLP + pack released NVFP4 target/vision):

    python3 tools/build_model.py \\
        --bf16 /path/to/Muse-Glimmer-1.5-30B-snapshot \\
        --nvfp4 /path/to/Muse-Glimmer-1.5-30B-NVFP4-snapshot \\
        --assistant /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant-snapshot \\
        --out /path/to/model.muse \\
        --imatrix /path/to/imatrix_unsloth.gguf_file \\
        --mlp-sidecar /path/to/mlp_bf16_opt8700.bin \\
        --mlp-index /path/to/mlp_bf16_opt8700.json

    # Omit --type-map to plan the mixed MLP map from tools/quant_rank.json;
    # pass --type-map PATH to reuse an existing map (or write a new one there).

Reuse existing quantized MLP output (explicit --reuse-mlp flag):

    python3 tools/build_model.py \\
        --bf16 /path/to/Muse-Glimmer-1.5-30B-snapshot \\
        --nvfp4 /path/to/Muse-Glimmer-1.5-30B-NVFP4-snapshot \\
        --assistant /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant-snapshot \\
        --out /path/to/model.muse \\
        --reuse-mlp \\
        --mlp-sidecar /path/to/mlp_bf16_opt8700.bin \\
        --mlp-index /path/to/mlp_bf16_opt8700.json

Omit --nvfp4 to quantize target attention/embedding/head and vision from BF16 instead
(works from BF16 + assistant alone, but is not bit-identical to the original pack).

All user paths are explicit required flags for the selected mode; nothing is
inferred from the working directory. llama.cpp is a git submodule and is built
by this script into build/llama.cpp only when MLP quantization is performed.
The staging manifest and intermediate source blob are temporary; pass
--manifest PATH only if a copy of the staging manifest should be kept.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LLAMA_CPP_DIR = ROOT / "third_party" / "llama.cpp"
LLAMA_CPP_BUILD_DIR = ROOT / "build" / "llama.cpp"
QUANT_RANK_PATH = ROOT / "tools" / "quant_rank.json"
MIB = 1 << 20
QK_K = 256

# GGML MLP types this tool can write.
TYPES = {
    "IQ3_XXS": (18, 98, "quantize_iq3_xxs", True),
    "IQ3_S": (21, 110, "quantize_iq3_s", True),
    "IQ4_XS": (23, 136, "quantize_iq4_xs", True),
    "Q4_K": (12, 144, "quantize_q4_K", False),
}
# Exact bytes per 19968 x 6656 (or transpose) MLP tensor.
TYPE_BYTES = {
    "IQ3_XXS": 50_878_464,
    "IQ3_S": 57_108_480,
    "IQ4_XS": 70_606_848,
    "Q4_K": 74_760_192,
}


def align_up(v: int, a: int) -> int:
    return (v + a - 1) // a * a


# ---------------------------------------------------------------------------
# Type-map planning


def plan_type_map(rank_path: Path, budget_mib: float, out_path: Path) -> None:
    if not rank_path.is_file():
        raise SystemExit(f"quantization error ranking not found: {rank_path}")
    rows = json.loads(rank_path.read_text())
    base_bytes = sum(TYPE_BYTES["IQ3_S"] for _ in rows)
    base_e = sum(x["err"]["IQ3_S"][0] for x in rows)
    delta = {}
    for x in rows:
        e = x["err"]
        delta[x["name"]] = {
            "IQ3_S": 0.0,
            "IQ3_XXS": e["IQ3_XXS"][0] - e["IQ3_S"][0],
            "IQ4_XS": e["IQ4_XS"][0] - e["IQ3_S"][0],
            "Q4_K": e["Q4_K"][0] - e["IQ3_S"][0],
        }

    def choose(lam: float):
        picked = []
        total_bytes = base_bytes
        total_e = base_e
        for x in rows:
            d = delta[x["name"]]
            t = min(TYPE_BYTES, key=lambda k: d[k] + lam * TYPE_BYTES[k] / MIB)
            picked.append((t, x["name"]))
            total_bytes += TYPE_BYTES[t] - TYPE_BYTES["IQ3_S"]
            total_e += d[t]
        return total_bytes, total_e, picked

    target = int(budget_mib * MIB)
    lo, hi = 0.0, 100.0
    for _ in range(100):
        mid = (lo + hi) / 2
        used, _, _ = choose(mid)
        if used > target:
            lo = mid
        else:
            hi = mid
    used, total_e, picked = choose(hi)

    type_map = {name: t for t, name in picked if t != "IQ3_S"}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(type_map, indent=2, sort_keys=True) + "\n")
    counts = {}
    for t, _ in picked:
        counts[t] = counts.get(t, 0) + 1
    print(f"[plan] {out_path}: used {used / MIB:.2f} MiB of {budget_mib:.2f} MiB; "
          f"types={dict(sorted(counts.items()))}", flush=True)


# ---------------------------------------------------------------------------
# BF16 MLP quantization (tooling only: llama.cpp is not linked by the engine)


def build_llama_cpp(threads: int) -> Path:
    """Build libggml-base.so from the llama.cpp submodule via CMake."""
    src = LLAMA_CPP_DIR
    if not (src / "CMakeLists.txt").is_file():
        raise SystemExit(
            f"llama.cpp submodule missing at {src}: run "
            "`git submodule update --init --recursive`")
    cmake = shutil.which("cmake")
    if not cmake:
        raise SystemExit("cmake is required to build llama.cpp for MLP quantization")
    build = LLAMA_CPP_BUILD_DIR
    build.mkdir(parents=True, exist_ok=True)
    if not (build / "CMakeCache.txt").is_file():
        print(f"[llama.cpp] configuring {src} in {build}", flush=True)
        subprocess.run([
            cmake, "-S", str(src), "-B", str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=ON",
            "-DGGML_CUDA=OFF",
            "-DGGML_VULKAN=OFF",
            "-DGGML_METAL=OFF",
            "-DGGML_BLAS=OFF",
            "-DGGML_OPENMP=ON",
            "-DGGML_NATIVE=ON",
            "-DLLAMA_BUILD_COMMON=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_TOOLS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=OFF",
            "-DLLAMA_BUILD_APP=OFF",
            "-DLLAMA_BUILD_MTMD=OFF",
        ], check=True)
    print(f"[llama.cpp] building ggml-base in {build}", flush=True)
    subprocess.run([cmake, "--build", str(build), "--target", "ggml-base",
                    "--parallel", str(max(1, threads))], check=True)
    bin_dir = build / "bin"
    candidates = [
        bin_dir / "libggml-base.so",
        bin_dir / "libggml-base.dylib",
        bin_dir / "ggml-base.dll",
    ]
    for p in candidates:
        if p.exists():
            return p
    matches = sorted(bin_dir.glob("libggml-base.so*"))
    if matches:
        return matches[0]
    raise SystemExit(f"llama.cpp build finished but libggml-base was not found in {bin_dir}")


def load_quant_lib(path: str):
    lib = ctypes.CDLL(path)
    lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    lib.ggml_quantize_init.restype = None
    args = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    for _, _, sym, _ in TYPES.values():
        fn = getattr(lib, sym)
        fn.argtypes = args
        fn.restype = ctypes.c_size_t
    for _, (tid, _, _, init) in TYPES.items():
        if init:
            lib.ggml_quantize_init(tid)
    return lib


def read_safetensors_header(path: Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def load_bf16_index(snapshot: Path):
    index_path = snapshot / "model.safetensors.index.json"
    if not index_path.is_file():
        raise SystemExit(f"{snapshot}: no model.safetensors.index.json")
    idx = json.loads(index_path.read_text())["weight_map"]
    headers = {}
    tensors = {}
    for fn in sorted(set(idx.values())):
        hdr, base = read_safetensors_header(snapshot / fn)
        headers[fn] = (hdr, base)
    for name, fn in idx.items():
        if ".mlp." not in name or not name.endswith("_proj.weight"):
            continue
        hdr, base = headers[fn]
        t = hdr[name]
        if t["dtype"] != "BF16":
            raise SystemExit(f"{name}: expected BF16, got {t['dtype']}")
        tensors[name] = {
            "path": str(snapshot / fn),
            "base": base,
            "offset": t["data_offsets"][0],
            "shape": t["shape"],
        }
    return tensors


def load_imatrix(path: Path | None):
    if path is None:
        return {}
    gguf_py = LLAMA_CPP_DIR / "gguf-py"
    if not (gguf_py / "gguf").is_dir():
        raise SystemExit(
            f"llama.cpp gguf-py missing at {gguf_py}: run "
            "`git submodule update --init --recursive`")
    if str(gguf_py) not in sys.path:
        sys.path.insert(0, str(gguf_py))
    try:
        from gguf import GGUFReader
    except Exception as e:
        raise SystemExit(f"cannot import llama.cpp gguf reader: {e}")
    reader = GGUFReader(str(path))
    sums, counts = {}, {}
    for t in reader.tensors:
        if t.name.endswith(".in_sum2"):
            sums[t.name[:-len(".in_sum2")]] = np.array(t.data, dtype=np.float32).reshape(-1)
        elif t.name.endswith(".counts"):
            counts[t.name[:-len(".counts")]] = np.array(t.data, dtype=np.float32).reshape(-1)
    out = {}
    for name, s in sums.items():
        c = counts.get(name)
        if c is None or c.size == 0:
            continue
        val = s / np.float32(c[0]) if c[0] > 0 else s
        if not np.isfinite(val).all():
            raise SystemExit(f"imatrix {name}: non-finite values")
        out[name] = np.ascontiguousarray(val, dtype=np.float32)
    return out


def pwrite_all(fd: int, data, offset: int) -> None:
    mv = memoryview(data).cast("B")
    done = 0
    while done < len(mv):
        n = os.pwrite(fd, mv[done:], offset + done)
        if n <= 0:
            raise OSError("short pwrite")
        done += n


def copy_file_region(src: Path, dst_fd: int, dst_off: int, size: int) -> None:
    sfd = os.open(src, os.O_RDONLY)
    try:
        done = 0
        while done < size:
            chunk = os.pread(sfd, min(64 << 20, size - done), done)
            if not chunk:
                raise OSError(f"short read {src}")
            pwrite_all(dst_fd, chunk, dst_off + done)
            done += len(chunk)
    finally:
        os.close(sfd)


def quantize_mlp(snapshot: Path, imatrix_path: Path, type_map_path: Path,
                 sidecar_path: Path, index_path: Path, lib_path: str,
                 threads: int, chunk_rows: int, cache_dir: Path | None) -> None:
    bf = load_bf16_index(snapshot)
    imatrix = load_imatrix(imatrix_path)
    type_map = json.loads(type_map_path.read_text())
    lib = load_quant_lib(lib_path)

    jobs = []
    for l in range(52):
        for part, hpart in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
            ggname = f"blk.{l}.ffn_{part}.weight"
            hfname = f"model.language_model.layers.{l}.mlp.{hpart}.weight"
            if hfname not in bf:
                raise SystemExit(f"BF16 snapshot lacks {hfname}")
            rows, cols = bf[hfname]["shape"]
            if cols % QK_K:
                raise SystemExit(f"{hfname}: width {cols} is not a multiple of {QK_K}")
            tname = type_map.get(ggname, "IQ3_S")
            if tname not in TYPES:
                raise SystemExit(f"{ggname}: unknown type {tname}")
            tid, blk, sym, _ = TYPES[tname]
            w = imatrix.get(ggname)
            if w is not None and w.size != cols:
                raise SystemExit(f"imatrix {ggname}: size {w.size} != {cols}")
            out_row = cols // QK_K * blk
            jobs.append({
                "name": ggname, "rows": rows, "cols": cols, "type": tname,
                "type_id": tid, "in_row": cols * 2, "out_row": out_row,
                "bytes": rows * out_row, "meta": bf[hfname], "imatrix": w,
            })

    out_off = 0
    for t in jobs:
        out_off = align_up(out_off, 256)
        t["out_offset"] = out_off
        out_off += t["bytes"]
    total_out = out_off

    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for t in jobs:
            d = cache_dir / t["type"]
            d.mkdir(parents=True, exist_ok=True)
            t["cache"] = d / (t["name"] + ".bin")
        pending = [t for t in jobs if not (t["cache"].is_file() and t["cache"].stat().st_size == t["bytes"])]
    else:
        for t in jobs:
            t["cache"] = None
        pending = jobs

    print(f"[mlp] {len(jobs)} tensors, {len(pending)} to quantize, "
          f"types={ {ty: sum(1 for t in jobs if t['type'] == ty) for ty in sorted(TYPES) if any(t['type'] == ty for t in jobs)} }",
          flush=True)

    def process_chunk(t, row0: int, n: int, fd_out: int, base_off: int):
        meta = t["meta"]
        cols = t["cols"]
        in_off = meta["base"] + meta["offset"] + row0 * t["in_row"]
        with open(meta["path"], "rb") as f:
            f.seek(in_off)
            raw = f.read(n * t["in_row"])
        if len(raw) != n * t["in_row"]:
            raise OSError(f"short read {t['name']} row {row0}")
        u = np.frombuffer(raw, dtype="<u2")
        x = (u.astype(np.uint32) << 16).view(np.float32).reshape(n, cols)
        dst = ctypes.create_string_buffer(n * t["out_row"])
        fn = getattr(lib, TYPES[t["type"]][2])
        w = t["imatrix"]
        wptr = w.ctypes.data_as(ctypes.c_void_p) if w is not None else None
        written = fn(x.ctypes.data_as(ctypes.c_void_p), dst, n, cols, wptr)
        if written != n * t["out_row"]:
            raise RuntimeError(f"{t['name']}: quantizer wrote {written}, expected {n * t['out_row']}")
        pwrite_all(fd_out, dst.raw, base_off + row0 * t["out_row"])

    t_start = time.time()
    if cache_dir is not None:
        with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
            for idx, t in enumerate(pending):
                t0 = time.time()
                fd = os.open(t["cache"], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                try:
                    os.ftruncate(fd, t["bytes"])
                    chunks = [(t, r0, min(chunk_rows, t["rows"] - r0), fd, 0)
                              for r0 in range(0, t["rows"], chunk_rows)]
                    list(ex.map(lambda c: process_chunk(*c), chunks))
                finally:
                    os.close(fd)
                dt = time.time() - t0
                if (idx + 1) % 8 == 0 or idx + 1 == len(pending) or dt > 5:
                    print(f"[mlp] {idx + 1}/{len(pending)} {t['name']} {t['type']} {dt:.1f}s "
                          f"(total {time.time() - t_start:.0f}s)", flush=True)

        fd_out = os.open(sidecar_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.ftruncate(fd_out, total_out)
            for t in jobs:
                copy_file_region(t["cache"], fd_out, t["out_offset"], t["bytes"])
        finally:
            os.close(fd_out)
    else:
        fd_out = os.open(sidecar_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.ftruncate(fd_out, total_out)
            with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
                for idx, t in enumerate(jobs):
                    t0 = time.time()
                    chunks = [(t, r0, min(chunk_rows, t["rows"] - r0), fd_out, t["out_offset"])
                              for r0 in range(0, t["rows"], chunk_rows)]
                    list(ex.map(lambda c: process_chunk(*c), chunks))
                    dt = time.time() - t0
                    if (idx + 1) % 8 == 0 or idx + 1 == len(jobs) or dt > 5:
                        print(f"[mlp] {idx + 1}/{len(jobs)} {t['name']} {t['type']} {dt:.1f}s "
                              f"(total {time.time() - t_start:.0f}s)", flush=True)
        finally:
            os.close(fd_out)

    index = {}
    for t in jobs:
        index[t["name"]] = {
            "offset": t["out_offset"], "bytes": t["bytes"], "type_id": t["type_id"],
            "type": t["type"], "rows": t["rows"], "cols": t["cols"],
        }
    tmp = index_path.with_suffix(index_path.suffix + ".tmp")
    tmp.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    tmp.replace(index_path)
    print(f"[mlp] wrote {sidecar_path} ({total_out} bytes) + {index_path} in {time.time() - t_start:.1f}s",
          flush=True)


# ---------------------------------------------------------------------------
# Raw-source conversion: BF16 model + NVFP4 assistant -> source bin + manifest

BASALT_CONVERT = ROOT / "third_party/basalt/tools/convert"
if str(BASALT_CONVERT) not in sys.path:
    sys.path.insert(0, str(BASALT_CONVERT))
BASALT_CUDA_SRC = BASALT_CONVERT / "fp4q_cuda.cu"


def _basalt_helpers():
    try:
        from fp8_fp4_codecs import UE4M3, fp4q_rows as cpu_fp4q_rows
        from checkpoint_experts import mxfp8_matrix
        return UE4M3, cpu_fp4q_rows, mxfp8_matrix
    except Exception as e:
        raise SystemExit(f"cannot import Basalt converter helpers from {BASALT_CONVERT}: {e}")


def scale_tiles(sc: np.ndarray) -> np.ndarray:
    rows, groups = sc.shape
    if rows % 128 or groups % 4:
        raise SystemExit(f"bad NVFP4 scale shape {sc.shape}")
    return np.ascontiguousarray(sc.reshape(rows // 128, 4, 32, groups // 4, 4).transpose(0, 3, 2, 1, 4)).reshape(-1)


def data_nbytes(data) -> int:
    if isinstance(data, np.ndarray):
        return data.nbytes
    return len(memoryview(data).cast("B"))


class HFStore:
    """Read-only mmap access to a Hugging Face safetensors snapshot (single file or indexed shards)."""

    def __init__(self, snapshot: Path):
        self.dir = Path(snapshot)
        if not self.dir.is_dir():
            raise SystemExit(f"snapshot directory not found: {self.dir}")
        idx_path = self.dir / "model.safetensors.index.json"
        if idx_path.is_file():
            wm = json.loads(idx_path.read_text())["weight_map"]
        else:
            single = self.dir / "model.safetensors"
            if not single.is_file():
                raise SystemExit(f"{self.dir}: no model.safetensors or model.safetensors.index.json")
            hdr, _ = read_safetensors_header(single)
            wm = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
        self.wm = wm
        self.headers = {}
        self.bases = {}
        self.mmaps = {}
        self._files = []
        for fn in sorted(set(wm.values())):
            p = self.dir / fn
            hdr, base = read_safetensors_header(p)
            self.headers[fn] = hdr
            self.bases[fn] = base
            f = open(p, "rb")
            self._files.append(f)
            self.mmaps[fn] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    def meta(self, name: str):
        if name not in self.wm:
            raise SystemExit(f"{self.dir}: no tensor {name}")
        fn = self.wm[name]
        t = self.headers[fn][name]
        off = self.bases[fn] + int(t["data_offsets"][0])
        nbytes = int(t["data_offsets"][1]) - int(t["data_offsets"][0])
        return fn, t, off, nbytes

    def raw_view(self, name: str):
        fn, t, off, nbytes = self.meta(name)
        return memoryview(self.mmaps[fn])[off:off + nbytes]

    def has(self, name: str) -> bool:
        return name in self.wm

    def raw_u8_view(self, name: str):
        fn, t, off, nbytes = self.meta(name)
        return np.frombuffer(self.mmaps[fn], dtype=np.uint8, count=nbytes, offset=off)

    def u8(self, name: str, shape=None):
        fn, t, off, nbytes = self.meta(name)
        if t["dtype"] not in ("U8", "F8_E4M3"):
            raise SystemExit(f"{name}: expected U8/F8_E4M3, got {t['dtype']}")
        sh = tuple(int(x) for x in t["shape"])
        if shape is not None and sh != tuple(shape):
            raise SystemExit(f"{name}: shape {sh}, expected {tuple(shape)}")
        a = np.frombuffer(self.mmaps[fn], dtype=np.uint8, count=nbytes, offset=off)
        return a.reshape(sh)

    def raw_bytes(self, name: str, want_nbytes: int | None = None):
        fn, t, off, nbytes = self.meta(name)
        if want_nbytes is not None and nbytes != want_nbytes:
            raise SystemExit(f"{name}: {nbytes} bytes, expected {want_nbytes}")
        return memoryview(self.mmaps[fn])[off:off + nbytes]

    def f32_bytes(self, name: str) -> bytes:
        fn, t, off, nbytes = self.meta(name)
        if t["dtype"] != "F32" or nbytes != 4:
            raise SystemExit(f"{name}: expected one F32, got {t['dtype']} {nbytes}")
        return bytes(self.mmaps[fn][off:off + 4])

    def bf16(self, name: str, shape=None):
        fn, t, off, nbytes = self.meta(name)
        if t["dtype"] != "BF16":
            raise SystemExit(f"{name}: expected BF16, got {t['dtype']}")
        sh = tuple(int(x) for x in t["shape"])
        if shape is not None and sh != tuple(shape):
            raise SystemExit(f"{name}: shape {sh}, expected {tuple(shape)}")
        return np.frombuffer(self.mmaps[fn], dtype="<u2", count=nbytes // 2, offset=off).reshape(sh)

    def bf16_bytes(self, name: str, shape=None, want_nbytes: int | None = None):
        fn, t, off, nbytes = self.meta(name)
        if t["dtype"] != "BF16":
            raise SystemExit(f"{name}: expected BF16, got {t['dtype']}")
        sh = tuple(int(x) for x in t["shape"])
        if shape is not None and sh != tuple(shape):
            raise SystemExit(f"{name}: shape {sh}, expected {tuple(shape)}")
        if want_nbytes is not None and nbytes != want_nbytes:
            raise SystemExit(f"{name}: {nbytes} bytes, expected {want_nbytes}")
        return memoryview(self.mmaps[fn])[off:off + nbytes]


class SourceFile:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        self.pos = 0

    def write(self, data) -> None:
        if isinstance(data, np.ndarray):
            data = memoryview(np.ascontiguousarray(data)).cast("B")
        elif isinstance(data, memoryview):
            data = data.cast("B")
        else:
            data = memoryview(data)
        total = len(data)
        done = 0
        while done < total:
            n = os.write(self.fd, data[done:])
            if n <= 0:
                raise OSError("short write")
            done += n
        self.pos += total

    def pad(self, align: int = 256) -> None:
        nxt = align_up(self.pos, align)
        if nxt > self.pos:
            self.write(b"\0" * (nxt - self.pos))

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


def _compile_fp4q(tmpdir: Path) -> Path | None:
    nvcc = shutil.which("nvcc")
    if not nvcc or not BASALT_CUDA_SRC.is_file():
        return None
    out = tmpdir / "libfp4q_cuda.so"
    inc = ROOT / "third_party/basalt/include"
    try:
        subprocess.run([nvcc, "-O3", "-fmad=false", "-arch=sm_120", "-I" + str(inc),
                        "-Xcompiler", "-fPIC", "--shared", "-o", str(out), str(BASALT_CUDA_SRC)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return out
    except Exception:
        return None


class NVFP4Quantizer:
    def __init__(self, lib_path: Path | None, ue: np.ndarray, cpu_fn):
        self.cpu_fn = cpu_fn
        self.lib = None
        self._ue = np.ascontiguousarray(ue, dtype=np.float32)
        if lib_path is not None:
            lib = ctypes.CDLL(str(lib_path))
            lib.fp4q_init.argtypes = [ctypes.c_void_p]
            lib.fp4q_init.restype = ctypes.c_int
            lib.fp4q_rows.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
                                      ctypes.c_void_p, ctypes.c_void_p]
            lib.fp4q_rows.restype = ctypes.c_int
            if lib.fp4q_init(self._ue.ctypes.data) != 0:
                raise RuntimeError("fp4q_init failed")
            self.lib = lib

    def quantize(self, u16: np.ndarray, cols: int, gs: np.float32):
        u16 = np.ascontiguousarray(u16)
        rows = int(u16.shape[0])
        if self.lib is not None:
            codes = np.empty((rows, cols // 2), dtype=np.uint8)
            scales = np.empty((rows, cols // 16), dtype=np.uint8)
            rc = self.lib.fp4q_rows(u16.ctypes.data, rows, cols, float(gs),
                                    codes.ctypes.data, scales.ctypes.data)
            if rc != 0:
                raise RuntimeError(f"fp4q_rows failed with rc={rc}")
            return codes, scales
        x = (u16.astype(np.uint32) << 16).view(np.float32)
        return self.cpu_fn(x, np.float32(gs))


def _amax_u16(u16: np.ndarray) -> np.float32:
    rows, cols = u16.shape
    mx = np.float32(0.0)
    step = max(1, min(4096, 8_000_000 // max(1, cols)))
    for r0 in range(0, rows, step):
        x = (np.asarray(u16[r0:r0 + step], dtype=np.uint32) << 16).view(np.float32)
        v = float(np.abs(x).max())
        if v > mx:
            mx = np.float32(v)
    return mx


def write_nvfp4_blob(sf: SourceFile, qz: NVFP4Quantizer, sources, padded_rows: int, cols: int,
                     tag: str = "") -> tuple[int, int, int]:
    if cols % 16 or padded_rows % 128:
        raise SystemExit(f"{tag}: bad NVFP4 dimensions {padded_rows}x{cols}")
    actual = sum(int(s.shape[0]) for s in sources)
    if actual > padded_rows:
        raise SystemExit(f"{tag}: {actual} source rows exceed padded {padded_rows}")
    amax = np.float32(0.0)
    for s in sources:
        if int(s.shape[1]) != cols:
            raise SystemExit(f"{tag}: source width {s.shape[1]} != {cols}")
        v = _amax_u16(s)
        if v > amax:
            amax = v
    gs = np.float32(amax) / np.float32(6.0 * 448.0) if amax > 0 else np.float32(1.0)
    sf.pad(256)
    off = sf.pos
    scales = np.zeros((padded_rows, cols // 16), dtype=np.uint8)
    step = max(1, min(4096, 4_000_000 // max(1, cols)))
    at = 0
    for s in sources:
        n = int(s.shape[0])
        for r0 in range(0, n, step):
            nr = min(step, n - r0)
            chunk = np.ascontiguousarray(s[r0:r0 + nr])
            codes, sc = qz.quantize(chunk, cols, gs)
            sf.write(codes)
            scales[at + r0:at + r0 + nr] = sc
        at += n
    if padded_rows > actual:
        sf.write(bytes((padded_rows - actual) * cols // 2))
    sf.write(scale_tiles(scales))
    nbytes = padded_rows * cols // 2 + padded_rows * cols // 16
    if sf.pos - off != nbytes:
        raise SystemExit(f"{tag}: wrote {sf.pos - off}, expected {nbytes}")
    sf.pad(4)
    aux = sf.pos
    sf.write(struct.pack("<f", float(gs)))
    return off, nbytes, aux


def write_precomputed_nvfp4(sf: SourceFile, codes: np.ndarray, scales: np.ndarray,
                            rows: int, cols: int, aux_bytes: bytes, tag: str = "") -> tuple[int, int, int]:
    if codes.shape != (rows, cols // 2) or scales.shape != (rows, cols // 16):
        raise SystemExit(f"{tag}: bad NVFP4 shapes {codes.shape}/{scales.shape} for {rows}x{cols}")
    sf.pad(256)
    off = sf.pos
    sf.write(np.ascontiguousarray(codes))
    sf.write(scale_tiles(np.ascontiguousarray(scales)))
    nbytes = rows * cols // 2 + rows * cols // 16
    if sf.pos - off != nbytes:
        raise SystemExit(f"{tag}: wrote {sf.pos - off}, expected {nbytes}")
    sf.pad(4)
    aux = sf.pos
    sf.write(aux_bytes)
    return off, nbytes, aux


TOKENIZER_META = """{
 "model": "gpt2",
 "pre": "museglimmer",
 "vocab_size": %d,
 "n_merges": %d,
 "special_ids": {
  "tokenizer.ggml.eos_token_id": %d,
  "tokenizer.ggml.padding_token_id": %d,
  "tokenizer.ggml.bos_token_id": %d
 },
 "add_bos_token": false,
 "pre_patterns": [
  "[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\\\p{N}{1,3}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n/]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+"
 ],
 "pre_pattern_source": "llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_GPT4O), applied in order"
}
""".rstrip("\n")


def build_config_lines(bf_cfg: dict, proc_cfg: dict, as_cfg: dict):
    tc, vc = bf_cfg["text_config"], bf_cfg["vision_config"]
    dc = as_cfg["dflash_config"]
    n_layers = int(tc["num_hidden_layers"])
    n_embd = int(tc["hidden_size"])
    n_ff = int(tc["intermediate_size"])
    n_vocab = int(tc["vocab_size"])
    n_head = int(tc["num_attention_heads"])
    n_kv = int(tc["num_key_value_heads"])
    hd = int(tc["head_dim"])
    vocab_rows = align_up(n_vocab, 128)

    def f32(v):
        return repr(float(np.float32(v)))

    swa = "".join("1" if x == "sliding_attention" else "0" for x in tc["layer_types"])
    vfull = "".join("1" if x == "full_attention" else "0" for x in vc["layer_types"])
    vals = [
        ("n_layers", n_layers), ("n_embd", n_embd), ("n_ff", n_ff), ("n_head", n_head), ("n_kv", n_kv),
        ("hd", hd), ("window", int(tc["sliding_window"])), ("n_vocab", n_vocab), ("vocab_rows", vocab_rows),
        ("eps", f32(tc["rms_norm_eps"])), ("post_eps", f32(tc["post_norm_eps"])),
        ("q_scale", f32(tc["qk_scale_factor"])), ("rope_base", repr(float(tc["rope_parameters"]["rope_theta"]))),
        ("out_mult", f32(tc["output_multiplier"])), ("softcap", f32(tc["final_logit_softcapping"])),
        ("swa", swa), ("eos_id", int(tc["eos_token_id"])), ("bos_id", int(tc["bos_token_id"])),
        ("image_token", int(bf_cfg["image_token_id"])),
        ("v_layers", int(vc["num_hidden_layers"])), ("v_width", int(vc["hidden_size"])),
        ("v_ff", int(vc["intermediate_size"])), ("v_heads", int(vc["num_attention_heads"])),
        ("v_patch", int(vc["patch_size"])), ("v_merge", int(vc["merge_size"])),
        ("v_temporal", int(vc["patch_temporal"])), ("v_grid", int(vc.get("pos_emb_height", 32))),
        ("v_proj_hidden", int(bf_cfg["projector_hidden_size"])),
        ("v_max_image_tokens", int(proc_cfg.get("image_processor", {}).get("max_image_tokens", 4096))),
        ("v_eps", f32(vc["layer_norm_eps"])), ("v_theta", repr(float(vc["rope_parameters"]["rope_theta"]))),
        ("v_full", vfull),
        ("d_layers", int(as_cfg["num_hidden_layers"])), ("d_block", int(dc["block_size"])),
        ("d_mask", int(dc["mask_token_id"])),
        ("d_taps", ",".join(str(int(x)) for x in dc["target_layer_ids"])),
        ("d_conv_group", int(dc["conv_group_size"])), ("d_rank", int(dc["selector_rank"])),
        ("d_top_k", int(dc["selector_top_k"])), ("d_window", int(as_cfg["sliding_window"])),
        ("d_n_head", int(as_cfg["num_attention_heads"])), ("d_n_kv", int(as_cfg["num_key_value_heads"])),
        ("d_hd", int(as_cfg["head_dim"])), ("d_n_ff", int(as_cfg["intermediate_size"])),
        ("d_rope_base", repr(float(as_cfg["rope_parameters"]["rope_theta"]))),
        ("d_eps", f32(as_cfg["rms_norm_eps"])),
    ]
    cfg = dict(vals)
    return cfg, [f"config {k} {v}" for k, v in vals]


def build_tokenizer_blobs(bf_store: HFStore, cfg: dict):
    p = bf_store.dir / "tokenizer.json"
    if not p.is_file():
        raise SystemExit(f"{bf_store.dir}: missing tokenizer.json")
    tok = json.loads(p.read_text())
    base = tok["model"]["vocab"]
    added = tok.get("added_tokens", [])
    vocab_size = int(cfg["n_vocab"])
    id2tok = {int(v): k for k, v in base.items()}
    for a in added:
        id2tok[int(a["id"])] = a["content"]
    if set(id2tok) != set(range(vocab_size)):
        raise SystemExit(f"tokenizer.json ids do not cover 0..{vocab_size - 1}")
    vocab = {id2tok[i]: i for i in range(vocab_size)}
    vocab_bytes = json.dumps(vocab, ensure_ascii=False).encode()
    merges = tok["model"]["merges"]
    merges_bytes = b"\n".join((" ".join(m)).encode() for m in merges)
    types = [1] * vocab_size
    for a in added:
        tid = int(a["id"])
        types[tid] = 3 if a.get("special", False) else 4
    types_bytes = json.dumps(types).encode()
    meta_bytes = (TOKENIZER_META % (vocab_size, len(merges), int(cfg["eos_id"]), 200018, int(cfg["bos_id"]))).encode()
    return {
        "vocab": vocab_bytes,
        "merges": merges_bytes,
        "token_types": types_bytes,
        "tokenizer_json": meta_bytes,
    }


def emit_target_text(bf_store: HFStore, qz: NVFP4Quantizer, sf: SourceFile, cfg: dict,
                     sidecar_index: dict, tensor_lines: list) -> None:
    E, F = cfg["n_embd"], cfg["n_ff"]
    n_layers, n_vocab_rows = cfg["n_layers"], cfg["vocab_rows"]
    qd = cfg["n_head"] * cfg["hd"]
    kd = cfg["n_kv"] * cfg["hd"]
    qgkv_rows = 2 * qd + 2 * kd

    def put_norm(key: str, hfname: str, cols: int, flag: int):
        nb = cols * 2
        view = bf_store.bf16_bytes(hfname, want_nbytes=nb)
        sf.pad(256)
        off = sf.pos
        sf.write(view)
        tensor_lines.append(f"tensor {key} norm_f32 0 {off} {nb} 1 {cols} 0 -1 {flag}")

    def put_nvfp4_from_hf(key: str, hfname: str, padded_rows: int, cols: int):
        u = bf_store.bf16(hfname)
        if int(u.shape[1]) != cols:
            raise SystemExit(f"{key}: {hfname} width {u.shape[1]} != {cols}")
        off, nbytes, aux = write_nvfp4_blob(sf, qz, [u], padded_rows, cols, key)
        tensor_lines.append(f"tensor {key} nvfp4 0 {off} {nbytes} {padded_rows} {cols} 0 {aux} 0")

    put_nvfp4_from_hf("embed.weight", "model.language_model.embed_tokens.weight", n_vocab_rows, E)
    put_nvfp4_from_hf("head.weight", "lm_head.weight", n_vocab_rows, E)
    put_norm("output_norm", "model.language_model.norm.weight", E, 0)

    for l in range(n_layers):
        P = f"model.language_model.layers.{l}."
        b = f"blk.{l}."
        put_norm(f"blk.{l}.attn_norm", P + "input_layernorm.weight", E, 1)
        put_norm(f"blk.{l}.post_attn_norm", P + "post_attention_layernorm.weight", E, 1)
        put_norm(f"blk.{l}.ffn_norm", P + "pre_feedforward_layernorm.weight", E, 1)
        put_norm(f"blk.{l}.post_ffw_norm", P + "post_feedforward_layernorm.weight", E, 1)

        q = bf_store.bf16(P + "self_attn.q_proj.weight", shape=(qd, E))
        g = bf_store.bf16(P + "self_attn.gate_proj.weight", shape=(qd, E))
        k = bf_store.bf16(P + "self_attn.k_proj.weight", shape=(kd, E))
        v = bf_store.bf16(P + "self_attn.v_proj.weight", shape=(kd, E))
        off, nbytes, aux = write_nvfp4_blob(sf, qz, [q, g, k, v], qgkv_rows, E, b + "attn_qgkv")
        tensor_lines.append(f"tensor {b}attn_qgkv nvfp4 0 {off} {nbytes} {qgkv_rows} {E} 0 {aux} 0")

        o = bf_store.bf16(P + "self_attn.o_proj.weight", shape=(E, qd))
        off, nbytes, aux = write_nvfp4_blob(sf, qz, [o], E, qd, b + "attn_output")
        tensor_lines.append(f"tensor {b}attn_output nvfp4 0 {off} {nbytes} {E} {qd} 0 {aux} 0")

        for part, rows, cols in (("gate", F, E), ("up", F, E), ("down", E, F)):
            gname = f"blk.{l}.ffn_{part}.weight"
            entry = sidecar_index.get(gname)
            if entry is None:
                raise SystemExit(f"MLP sidecar index lacks {gname}")
            if int(entry["rows"]) != rows or int(entry["cols"]) != cols:
                raise SystemExit(f"{gname}: sidecar shape {entry['rows']}x{entry['cols']} != {rows}x{cols}")
            tensor_lines.append(f"tensor blk.{l}.ffn_{part} ggml 1 {int(entry['offset'])} {int(entry['bytes'])} "
                                f"{rows} {cols} {int(entry['type_id'])} -1 0")


def emit_target_text_nvfp4(nv_store: HFStore, sf: SourceFile, cfg: dict,
                           sidecar_index: dict, tensor_lines: list) -> None:
    """Pack the released NVFP4 target text tensors (attention/embedding/head/norms)."""
    E, F = cfg["n_embd"], cfg["n_ff"]
    n_layers, n_vocab_rows = cfg["n_layers"], cfg["vocab_rows"]
    qd = cfg["n_head"] * cfg["hd"]
    kd = cfg["n_kv"] * cfg["hd"]
    qgkv_rows = 2 * qd + 2 * kd

    def put_norm(key: str, hfname: str, cols: int, flag: int):
        nb = cols * 2
        view = nv_store.bf16_bytes(hfname, want_nbytes=nb)
        sf.pad(256)
        off = sf.pos
        sf.write(view)
        tensor_lines.append(f"tensor {key} norm_f32 0 {off} {nb} 1 {cols} 0 -1 {flag}")

    def put_padded_nvfp4(key: str, base: str, padded_rows: int, cols: int):
        w = nv_store.u8(base + ".weight")
        sc = nv_store.u8(base + ".weight_scale")
        actual = int(w.shape[0])
        if actual > padded_rows:
            raise SystemExit(f"{key}: {actual} source rows exceed padded {padded_rows}")
        if w.shape != (actual, cols // 2) or sc.shape != (actual, cols // 16):
            raise SystemExit(f"{key}: bad NVFP4 shapes {w.shape}/{sc.shape} for cols={cols}")
        aux_bytes = nv_store.f32_bytes(base + ".weight_scale_2")
        sf.pad(256)
        off = sf.pos
        sf.write(w)
        if padded_rows > actual:
            sf.write(bytes((padded_rows - actual) * cols // 2))
        scales = np.zeros((padded_rows, cols // 16), dtype=np.uint8)
        scales[:actual] = sc
        sf.write(scale_tiles(scales))
        nbytes = padded_rows * cols // 2 + padded_rows * cols // 16
        if sf.pos - off != nbytes:
            raise SystemExit(f"{key}: wrote {sf.pos - off}, expected {nbytes}")
        sf.pad(4)
        aux = sf.pos
        sf.write(aux_bytes)
        tensor_lines.append(f"tensor {key} nvfp4 0 {off} {nbytes} {padded_rows} {cols} 0 {aux} 0")

    put_padded_nvfp4("embed.weight", "model.language_model.embed_tokens", n_vocab_rows, E)
    put_padded_nvfp4("head.weight", "lm_head", n_vocab_rows, E)
    put_norm("output_norm", "model.language_model.norm.weight", E, 0)

    for l in range(n_layers):
        P = f"model.language_model.layers.{l}."
        b = f"blk.{l}."
        put_norm(f"blk.{l}.attn_norm", P + "input_layernorm.weight", E, 1)
        put_norm(f"blk.{l}.post_attn_norm", P + "post_attention_layernorm.weight", E, 1)
        put_norm(f"blk.{l}.ffn_norm", P + "pre_feedforward_layernorm.weight", E, 1)
        put_norm(f"blk.{l}.post_ffw_norm", P + "post_feedforward_layernorm.weight", E, 1)

        parts = (("q_proj", qd), ("gate_proj", qd), ("k_proj", kd), ("v_proj", kd))
        scales = np.empty((qgkv_rows, E // 16), dtype=np.uint8)
        aux_bytes = None
        sf.pad(256)
        off = sf.pos
        row = 0
        for name, rows in parts:
            base = P + "self_attn." + name
            w = nv_store.u8(base + ".weight", shape=(rows, E // 2))
            sc = nv_store.u8(base + ".weight_scale", shape=(rows, E // 16))
            s2 = nv_store.f32_bytes(base + ".weight_scale_2")
            if aux_bytes is None:
                aux_bytes = s2
            elif s2 != aux_bytes:
                raise SystemExit(f"{b}attn_qgkv: {name} weight_scale_2 differs within fused group")
            sf.write(w)
            scales[row:row + rows] = sc
            row += rows
        sf.write(scale_tiles(scales))
        key = b + "attn_qgkv"
        nbytes = qgkv_rows * E // 2 + qgkv_rows * E // 16
        if sf.pos - off != nbytes:
            raise SystemExit(f"{key}: wrote {sf.pos - off}, expected {nbytes}")
        sf.pad(4)
        aux = sf.pos
        sf.write(aux_bytes)
        tensor_lines.append(f"tensor {key} nvfp4 0 {off} {nbytes} {qgkv_rows} {E} 0 {aux} 0")

        base = P + "self_attn.o_proj"
        w = nv_store.u8(base + ".weight", shape=(E, qd // 2))
        sc = nv_store.u8(base + ".weight_scale", shape=(E, qd // 16))
        s2 = nv_store.f32_bytes(base + ".weight_scale_2")
        off, nbytes, aux = write_precomputed_nvfp4(sf, w, sc, E, qd, s2, b + "attn_output")
        tensor_lines.append(f"tensor {b}attn_output nvfp4 0 {off} {nbytes} {E} {qd} 0 {aux} 0")

        for part, rows, cols in (("gate", F, E), ("up", F, E), ("down", E, F)):
            gname = f"blk.{l}.ffn_{part}.weight"
            entry = sidecar_index.get(gname)
            if entry is None:
                raise SystemExit(f"MLP sidecar index lacks {gname}")
            if int(entry["rows"]) != rows or int(entry["cols"]) != cols:
                raise SystemExit(f"{gname}: sidecar shape {entry['rows']}x{entry['cols']} != {rows}x{cols}")
            tensor_lines.append(f"tensor blk.{l}.ffn_{part} ggml 1 {int(entry['offset'])} {int(entry['bytes'])} "
                                f"{rows} {cols} {int(entry['type_id'])} -1 0")


def emit_dflash(as_store: HFStore, sf: SourceFile, cfg: dict, tensor_lines: list) -> None:
    E = cfg["n_embd"]
    n_layers, block, mask = cfg["d_layers"], cfg["d_block"], cfg["d_mask"]
    conv_group, rank, top_k = cfg["d_conv_group"], cfg["d_rank"], cfg["d_top_k"]
    n_head, n_kv, hd, n_ff = cfg["d_n_head"], cfg["d_n_kv"], cfg["d_hd"], cfg["d_n_ff"]
    n_vocab = cfg["n_vocab"]
    qd, kd = n_head * hd, n_kv * hd
    dyn = 4 * E // conv_group

    def put_norm(key: str, hfname: str, cols: int):
        nb = cols * 2
        view = as_store.bf16_bytes(hfname, want_nbytes=nb)
        sf.pad(256)
        off = sf.pos
        sf.write(view)
        tensor_lines.append(f"tensor {key} norm_f32 0 {off} {nb} 1 {cols} 0 -1 0")

    def put_bf16_raw(key: str, hfname: str, rows: int, cols: int):
        nb = rows * cols * 2
        view = as_store.bf16_bytes(hfname, want_nbytes=nb)
        sf.pad(256)
        off = sf.pos
        sf.write(view)
        tensor_lines.append(f"tensor {key} bf16_raw 0 {off} {nb} {rows} {cols} 0 -1 0")

    def put_nvfp4(key: str, base: str, rows: int, cols: int):
        codes = as_store.u8(base + ".weight", shape=(rows, cols // 2))
        scales = as_store.u8(base + ".weight_scale", shape=(rows, cols // 16))
        aux_bytes = as_store.f32_bytes(base + ".weight_scale_2")
        off, nbytes, aux = write_precomputed_nvfp4(sf, codes, scales, rows, cols, aux_bytes, key)
        tensor_lines.append(f"tensor {key} nvfp4 0 {off} {nbytes} {rows} {cols} 0 {aux} 0")

    # feature projection, cut by columns into one [E][E] matrix per target tap
    fc_codes = as_store.u8("fc.weight", shape=(E, 5 * E // 2))
    fc_scales = as_store.u8("fc.weight_scale", shape=(E, 5 * E // 16))
    fc_s2 = as_store.f32_bytes("fc.weight_scale_2")
    for j in range(5):
        cs = np.ascontiguousarray(fc_codes[:, j * (E // 2):(j + 1) * (E // 2)])
        ss = np.ascontiguousarray(fc_scales[:, j * (E // 16):(j + 1) * (E // 16)])
        key = f"dflash.fc.{j}"
        off, nbytes, aux = write_precomputed_nvfp4(sf, cs, ss, E, E, fc_s2, key)
        tensor_lines.append(f"tensor {key} nvfp4 0 {off} {nbytes} {E} {E} 0 {aux} 0")

    put_norm("dflash.hidden_norm", "hidden_norm.weight", E)
    put_norm("dflash.norm", "norm.weight", E)
    put_bf16_raw("dflash.selector.hidden", "candidate_selector.hidden_projection.weight", rank, E)
    put_bf16_raw("dflash.selector.pred", "candidate_selector.predecessor_codebook", n_vocab, rank)
    put_bf16_raw("dflash.selector.succ", "candidate_selector.successor_codebook", n_vocab, rank)

    for l in range(n_layers):
        P = f"layers.{l}."
        b = f"dflash.blk.{l}."
        put_norm(b + "attn_norm", P + "input_layernorm.weight", E)
        put_norm(b + "ffn_norm", P + "post_attention_layernorm.weight", E)
        put_norm(b + "q_norm", P + "self_attn.q_norm.weight", hd)
        put_norm(b + "k_norm", P + "self_attn.k_norm.weight", hd)
        put_norm(b + "base_a", P + "attention_conv.base_kernel", 4 * E)
        put_norm(b + "base_f", P + "mlp_conv.base_kernel", 4 * E)
        put_bf16_raw(b + "conv_a", P + "attention_conv.kernel_projection.weight", dyn, E)
        put_bf16_raw(b + "conv_f", P + "mlp_conv.kernel_projection.weight", dyn, E)
        put_nvfp4(b + "attn_q", P + "self_attn.q_proj", qd, E)
        put_nvfp4(b + "attn_k", P + "self_attn.k_proj", kd, E)
        put_nvfp4(b + "attn_v", P + "self_attn.v_proj", kd, E)
        put_nvfp4(b + "attn_output", P + "self_attn.o_proj", E, qd)
        put_nvfp4(b + "ffn_gate", P + "mlp.gate_proj", n_ff, E)
        put_nvfp4(b + "ffn_up", P + "mlp.up_proj", n_ff, E)
        put_nvfp4(b + "ffn_down", P + "mlp.down_proj", E, n_ff)


def emit_vision(bf_store: HFStore, qz: NVFP4Quantizer, mxfp8_matrix, sf: SourceFile,
                cfg: dict, cpu_records: dict) -> None:
    VIS = "model.vision_tower."
    W, F = cfg["v_width"], cfg["v_ff"]
    E, P = cfg["n_embd"], cfg["v_proj_hidden"]
    layers = cfg["v_layers"]

    def add_cpu(name: str, type_id: int, off: int, nbytes: int):
        if name in cpu_records:
            raise SystemExit(f"duplicate cpu tensor {name}")
        cpu_records[name] = (type_id, off, nbytes)

    def write_cpu_raw(name: str, type_id: int, data, want_bytes: int | None = None):
        nb = data_nbytes(data)
        if want_bytes is not None and nb != want_bytes:
            raise SystemExit(f"{name}: {nb} bytes, expected {want_bytes}")
        sf.pad(256)
        off = sf.pos
        sf.write(data)
        add_cpu(name, type_id, off, nb)

    def write_bf16_tensor(name: str, hfname: str, want_bytes: int | None = None):
        view = bf_store.bf16_bytes(hfname, want_nbytes=want_bytes)
        write_cpu_raw(name, 30, view, want_bytes)

    def write_mxfp8_tensor(name: str, items, rows: int, cols: int):
        parts = []
        for hfname, r, c in items:
            if c != cols:
                raise SystemExit(f"{name}: item width {c} != {cols}")
            u = bf_store.bf16(hfname, shape=(r, c))
            x = (u.astype(np.uint32) << 16).view(np.float32)
            parts.append(mxfp8_matrix(x))
        total = sum(len(p) for p in parts)
        want = rows * (cols // 128) * 132
        if total != want:
            raise SystemExit(f"{name}: MXFP8 bytes {total}, expected {want}")
        sf.pad(256)
        off = sf.pos
        for p in parts:
            sf.write(p)
        add_cpu(name, 46, off, want)

    # globals
    write_bf16_tensor("v.patch_embd", VIS + "patch_embedder.patch_embedding.weight",
                      want_bytes=W * (2 * 3 * cfg["v_patch"] ** 2) * 2)
    write_bf16_tensor("v.position_embd", VIS + "patch_embedder.position_embedding_table.weight",
                      want_bytes=(cfg["v_grid"] ** 2) * W * 2)
    write_bf16_tensor("v.ln_pre.weight", VIS + "ln_pre.weight", want_bytes=W * 2)
    write_bf16_tensor("v.ln_pre.bias", VIS + "ln_pre.bias", want_bytes=W * 2)
    write_bf16_tensor("v.ln_post.weight", VIS + "ln_post.weight", want_bytes=W * 2)
    write_bf16_tensor("v.ln_post.bias", VIS + "ln_post.bias", want_bytes=W * 2)
    write_bf16_tensor("v.adapter_fc1", "model.vision_adapter.fc1.weight", want_bytes=P * 4 * W * 2)
    write_bf16_tensor("v.adapter_fc2", "model.vision_adapter.fc2.weight", want_bytes=P * P * 2)
    write_bf16_tensor("v.projection", "model.vision_projection.weight", want_bytes=E * P * 2)

    for l in range(layers):
        Pn, b = f"{VIS}layers.{l}.", f"v.blk.{l}."
        write_bf16_tensor(b + "ln1.weight", Pn + "norm1.weight", want_bytes=W * 2)
        write_bf16_tensor(b + "ln1.bias", Pn + "norm1.bias", want_bytes=W * 2)
        write_bf16_tensor(b + "ln2.weight", Pn + "norm2.weight", want_bytes=W * 2)
        write_bf16_tensor(b + "ln2.bias", Pn + "norm2.bias", want_bytes=W * 2)
        write_bf16_tensor(b + "attn_out.bias", Pn + "attn.proj.bias", want_bytes=W * 2)
        write_bf16_tensor(b + "ffn_up.bias", Pn + "mlp.fc1.bias", want_bytes=F * 2)
        write_bf16_tensor(b + "ffn_down.bias", Pn + "mlp.fc2.bias", want_bytes=W * 2)

        biases = [bf_store.bf16_bytes(Pn + n + ".bias", want_nbytes=W * 2)
                  for n in ("attn.q_proj", "attn.k_proj", "attn.v_proj")]
        sf.pad(256)
        off = sf.pos
        for bv in biases:
            sf.write(bv)
        add_cpu(b + "attn_qkv.bias", 30, off, 3 * W * 2)

        write_mxfp8_tensor(b + "attn_qkv.weight", [
            (Pn + "attn.q_proj.weight", W, W),
            (Pn + "attn.k_proj.weight", W, W),
            (Pn + "attn.v_proj.weight", W, W),
        ], 3 * W, W)
        write_mxfp8_tensor(b + "attn_out.weight", [(Pn + "attn.proj.weight", W, W)], W, W)
        write_mxfp8_tensor(b + "ffn_down.weight", [(Pn + "mlp.fc2.weight", W, F)], W, F)

        u = bf_store.bf16(Pn + "mlp.fc1.weight", shape=(F, W))
        off, nbytes, aux = write_nvfp4_blob(sf, qz, [u], F, W, b + "ffn_up.weight")
        add_cpu(b + "ffn_up.weight", 45, off, nbytes)
        add_cpu(b + "ffn_up.scale", 0, aux, 4)


def emit_vision_nvfp4(nv_store: HFStore, sf: SourceFile, cfg: dict,
                      cpu_records: dict) -> None:
    """Pack the released NVFP4/MXFP8 vision tensors into the CPU mmproj layout."""
    VIS = "model.vision_tower."
    W, F = cfg["v_width"], cfg["v_ff"]
    E, P = cfg["n_embd"], cfg["v_proj_hidden"]
    layers = cfg["v_layers"]

    def add_cpu(name: str, type_id: int, off: int, nbytes: int):
        if name in cpu_records:
            raise SystemExit(f"duplicate cpu tensor {name}")
        cpu_records[name] = (type_id, off, nbytes)

    def write_cpu_raw(name: str, type_id: int, data, want_bytes: int | None = None):
        nb = data_nbytes(data)
        if want_bytes is not None and nb != want_bytes:
            raise SystemExit(f"{name}: {nb} bytes, expected {want_bytes}")
        sf.pad(256)
        off = sf.pos
        sf.write(data)
        add_cpu(name, type_id, off, nb)

    def write_bf16_tensor(name: str, hfname: str, want_bytes: int | None = None):
        view = nv_store.bf16_bytes(hfname, want_nbytes=want_bytes)
        write_cpu_raw(name, 30, view, want_bytes)

    def repack_mxfp8(base: str, rows: int, cols: int) -> np.ndarray:
        if cols % 128:
            raise SystemExit(f"{base}: MXFP8 width {cols} not divisible by 128")
        w = nv_store.u8(base + ".weight", shape=(rows, cols))
        sc = nv_store.u8(base + ".weight_scale_inv", shape=(rows, cols // 32))
        out = np.empty((rows, cols // 128, 132), dtype=np.uint8)
        out[:, :, :4] = sc.reshape(rows, cols // 128, 4)
        out[:, :, 4:] = w.reshape(rows, cols // 128, 128)
        return out.reshape(-1)

    def write_mxfp8_tensor(name: str, bases, rows: int, cols: int):
        parts = [repack_mxfp8(base, r, c) for base, r, c in bases]
        total = sum(p.nbytes for p in parts)
        want = rows * (cols // 128) * 132
        if total != want:
            raise SystemExit(f"{name}: MXFP8 bytes {total}, expected {want}")
        sf.pad(256)
        off = sf.pos
        for p in parts:
            sf.write(p)
        add_cpu(name, 46, off, want)

    # globals
    write_bf16_tensor("v.patch_embd", VIS + "patch_embedder.patch_embedding.weight",
                      want_bytes=W * (2 * 3 * cfg["v_patch"] ** 2) * 2)
    write_bf16_tensor("v.position_embd", VIS + "patch_embedder.position_embedding_table.weight",
                      want_bytes=(cfg["v_grid"] ** 2) * W * 2)
    write_bf16_tensor("v.ln_pre.weight", VIS + "ln_pre.weight", want_bytes=W * 2)
    write_bf16_tensor("v.ln_pre.bias", VIS + "ln_pre.bias", want_bytes=W * 2)
    write_bf16_tensor("v.ln_post.weight", VIS + "ln_post.weight", want_bytes=W * 2)
    write_bf16_tensor("v.ln_post.bias", VIS + "ln_post.bias", want_bytes=W * 2)
    write_bf16_tensor("v.adapter_fc1", "model.vision_adapter.fc1.weight", want_bytes=P * 4 * W * 2)
    write_bf16_tensor("v.adapter_fc2", "model.vision_adapter.fc2.weight", want_bytes=P * P * 2)
    write_bf16_tensor("v.projection", "model.vision_projection.weight", want_bytes=E * P * 2)

    for l in range(layers):
        Pn, b = f"{VIS}layers.{l}.", f"v.blk.{l}."
        write_bf16_tensor(b + "ln1.weight", Pn + "norm1.weight", want_bytes=W * 2)
        write_bf16_tensor(b + "ln1.bias", Pn + "norm1.bias", want_bytes=W * 2)
        write_bf16_tensor(b + "ln2.weight", Pn + "norm2.weight", want_bytes=W * 2)
        write_bf16_tensor(b + "ln2.bias", Pn + "norm2.bias", want_bytes=W * 2)
        write_bf16_tensor(b + "attn_out.bias", Pn + "attn.proj.bias", want_bytes=W * 2)
        write_bf16_tensor(b + "ffn_up.bias", Pn + "mlp.fc1.bias", want_bytes=F * 2)
        write_bf16_tensor(b + "ffn_down.bias", Pn + "mlp.fc2.bias", want_bytes=W * 2)

        biases = [nv_store.bf16_bytes(Pn + n + ".bias", want_nbytes=W * 2)
                  for n in ("attn.q_proj", "attn.k_proj", "attn.v_proj")]
        sf.pad(256)
        off = sf.pos
        for bv in biases:
            sf.write(bv)
        add_cpu(b + "attn_qkv.bias", 30, off, 3 * W * 2)

        write_mxfp8_tensor(b + "attn_qkv.weight", [
            (Pn + "attn.q_proj", W, W),
            (Pn + "attn.k_proj", W, W),
            (Pn + "attn.v_proj", W, W),
        ], 3 * W, W)
        write_mxfp8_tensor(b + "attn_out.weight", [(Pn + "attn.proj", W, W)], W, W)
        write_mxfp8_tensor(b + "ffn_down.weight", [(Pn + "mlp.fc2", W, F)], W, F)

        base = Pn + "mlp.fc1"
        w = nv_store.u8(base + ".weight", shape=(F, W // 2))
        sc = nv_store.u8(base + ".weight_scale", shape=(F, W // 16))
        s2 = nv_store.f32_bytes(base + ".weight_scale_2")
        off, nbytes, aux = write_precomputed_nvfp4(sf, w, sc, F, W, s2, b + "ffn_up.weight")
        add_cpu(b + "ffn_up.weight", 45, off, nbytes)
        add_cpu(b + "ffn_up.scale", 0, aux, 4)


def build_source_manifest(bf_store: HFStore, as_store: HFStore, nv_store: HFStore | None,
                          qz: NVFP4Quantizer | None, mxfp8_matrix, sf: SourceFile,
                          cfg_lines: list, cfg: dict, sidecar_path: Path,
                          sidecar_index: dict, manifest_path: Path,
                          source_path: Path) -> None:
    tensor_lines: list[str] = []
    cpu_records: dict[str, tuple[int, int, int]] = {}
    if nv_store is not None:
        emit_target_text_nvfp4(nv_store, sf, cfg, sidecar_index, tensor_lines)
        emit_dflash(as_store, sf, cfg, tensor_lines)
        emit_vision_nvfp4(nv_store, sf, cfg, cpu_records)
    else:
        emit_target_text(bf_store, qz, sf, cfg, sidecar_index, tensor_lines)
        emit_dflash(as_store, sf, cfg, tensor_lines)
        emit_vision(bf_store, qz, mxfp8_matrix, sf, cfg, cpu_records)
    blobs = build_tokenizer_blobs(bf_store, cfg)
    blob_offsets = []
    for name in ("vocab", "merges", "token_types", "tokenizer_json"):
        data = blobs[name]
        sf.pad(256)
        off = sf.pos
        sf.write(data)
        blob_offsets.append((name, off, len(data)))

    out = ["MUSE_MANIFEST 1", f"file 0 {source_path.resolve()}", f"file 1 {sidecar_path.resolve()}"]
    for name, off, nb in blob_offsets:
        out.append(f"blob {name} 0 {off} {nb}")
    out.extend(cfg_lines)
    out.extend(tensor_lines)
    for name in sorted(cpu_records):
        type_id, off, nb = cpu_records[name]
        out.append(f"cpu_tensor {name} {type_id} 0 {off} {nb}")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("\n".join(out) + "\n")
    print(f"[manifest] wrote {manifest_path}: {len(out)} lines", flush=True)


# ---------------------------------------------------------------------------
# Packing


def parse_manifest(path: Path):
    files = {}
    lines = path.read_text().splitlines()
    if not lines or not lines[0].startswith("MUSE_MANIFEST"):
        raise SystemExit(f"{path}: not a MUSE_MANIFEST")
    configs, blobs, tensors, cpu_tensors = [], [], [], []
    for line in lines[1:]:
        if not line.strip():
            continue
        p = line.split()
        tag = p[0]
        if tag == "file":
            files[int(p[1])] = p[2]
        elif tag == "blob":
            blobs.append({"name": p[1], "file": int(p[2]), "offset": int(p[3]), "bytes": int(p[4])})
        elif tag == "cpu_tensor":
            if len(p) != 6:
                raise SystemExit(f"bad cpu_tensor line: {line}")
            cpu_tensors.append({"name": p[1], "type_id": int(p[2]), "file": int(p[3]),
                                "offset": int(p[4]), "bytes": int(p[5])})
        elif tag == "config":
            configs.append(line)
        elif tag == "tensor":
            if len(p) != 11:
                raise SystemExit(f"bad tensor line: {line}")
            tensors.append({"key": p[1], "kind": p[2], "file": int(p[3]), "offset": int(p[4]),
                            "bytes": int(p[5]), "rows": p[6], "cols": p[7], "type_id": p[8],
                            "aux_offset": int(p[9]), "flag": p[10]})
        else:
            raise SystemExit(f"unknown manifest line: {line}")
    return files, configs, blobs, tensors, cpu_tensors


def copy_range(src_fd: int, src_off: int, dst_fd: int, dst_off: int, size: int,
               block: int = 64 << 20) -> None:
    done = 0
    while done < size:
        n = min(block, size - done)
        buf = os.pread(src_fd, n, src_off + done)
        if len(buf) != n:
            raise OSError(f"short source read at {src_off + done} ({len(buf)} != {n})")
        mv = memoryview(buf)
        w = 0
        while w < len(mv):
            k = os.pwrite(dst_fd, mv[w:], dst_off + done + w)
            if k <= 0:
                raise OSError("short pack write")
            w += k
        done += n


def pack_model(manifest_path: Path, out_path: Path) -> None:
    files, configs, blobs, tensors, cpu_tensors = parse_manifest(manifest_path)
    for fid, p in files.items():
        if not Path(p).is_file():
            raise SystemExit(f"source file {fid} missing: {p}")

    off = 0
    for t in tensors:
        off = align_up(off, 256)
        t["new_offset"] = off
        t["src"] = (files[t["file"]], t["offset"])
        off += t["bytes"]
    for b in blobs:
        off = align_up(off, 256)
        b["new_offset"] = off
        b["src"] = (files[b["file"]], b["offset"])
        off += b["bytes"]
    for c in cpu_tensors:
        off = align_up(off, 256)
        c["new_offset"] = off
        c["src"] = (files[c["file"]], c["offset"])
        off += c["bytes"]
    scale_jobs = []
    for t in tensors:
        t["new_aux"] = -1
        if t["kind"] == "nvfp4":
            if t["aux_offset"] < 0:
                raise SystemExit(f"{t['key']}: nvfp4 tensor without aux offset")
            off = align_up(off, 4)
            if off % 4:
                off += 4 - off % 4
            t["new_aux"] = off
            scale_jobs.append({"src_file": files[t["file"]], "src_off": t["aux_offset"],
                               "new_offset": off, "bytes": 4, "key": t["key"]})
            off += 4
    data_bytes = off

    out_lines = ["MUSE_MANIFEST 1", "file 0 __SELF__"]
    for b in blobs:
        out_lines.append(f"blob {b['name']} 0 {b['new_offset']} {b['bytes']}")
    for c in cpu_tensors:
        out_lines.append(f"cpu_tensor {c['name']} {c['type_id']} 0 {c['new_offset']} {c['bytes']}")
    out_lines.extend(configs)
    for t in tensors:
        out_lines.append(
            f"tensor {t['key']} {t['kind']} 0 {t['new_offset']} {t['bytes']} {t['rows']} {t['cols']} "
            f"{t['type_id']} {t['new_aux']} {t['flag']}")
    header = ("\n".join(out_lines) + "\n").encode("utf-8")
    data_off = align_up(32 + len(header), 4096)
    total = data_off + data_bytes

    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.ftruncate(fd, total)
    try:
        os.pwrite(fd, b"MUSEPACK" + struct.pack("<QQQ", len(header), data_off, data_bytes), 0)
        os.pwrite(fd, header, 32)
    except Exception:
        os.close(fd)
        raise

    src_fds = {}
    try:
        for fid, p in files.items():
            src_fds[p] = os.open(p, os.O_RDONLY)
        jobs = []
        for t in tensors:
            jobs.append((t["src"][0], t["src"][1], data_off + t["new_offset"], t["bytes"], t["key"]))
        for b in blobs:
            jobs.append((b["src"][0], b["src"][1], data_off + b["new_offset"], b["bytes"], "blob:" + b["name"]))
        for c in cpu_tensors:
            jobs.append((c["src"][0], c["src"][1], data_off + c["new_offset"], c["bytes"], "cpu:" + c["name"]))
        for s in scale_jobs:
            jobs.append((s["src_file"], s["src_off"], data_off + s["new_offset"], s["bytes"], "scale:" + s["key"]))

        done_bytes = 0
        total_copy = sum(j[3] for j in jobs)
        t0 = time.time()
        for i, (src_path, src_off, dst_off, size, what) in enumerate(jobs):
            copy_range(src_fds[src_path], src_off, fd, dst_off, size)
            done_bytes += size
            if (i + 1) % 128 == 0 or i + 1 == len(jobs):
                dt = max(time.time() - t0, 1e-6)
                print(f"[pack] {i + 1}/{len(jobs)} {what}: {done_bytes / 1e9:.2f}/{total_copy / 1e9:.2f} GB "
                      f"({done_bytes / dt / 1e6:.0f} MB/s)", flush=True)
    finally:
        os.close(fd)
        for sfd in src_fds.values():
            os.close(sfd)
    print(f"[pack] wrote {out_path}: {total} bytes (header {len(header)} B, data {data_bytes} B at {data_off})",
          flush=True)


# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bf16", required=True,
                    help="BF16 model snapshot directory (meta-models/Muse-Glimmer-1.5-30B)")
    ap.add_argument("--nvfp4", default="",
                    help="optional NVFP4 target snapshot directory "
                         "(meta-models/Muse-Glimmer-1.5-30B-NVFP4): pack released target "
                         "attention/embedding/head/norms + vision instead of BF16-derived")
    ap.add_argument("--assistant", required=True,
                    help="NVFP4 DFlash assistant snapshot directory "
                         "(meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)")
    ap.add_argument("--out", required=True, help="output self-contained .muse pack path")
    ap.add_argument("--manifest", default="",
                    help="optional path for the temporary staging manifest (default: in the staging directory)")
    ap.add_argument("--mlp-sidecar", required=True,
                    help="explicit path to the quantized MLP sidecar (read with --reuse-mlp, written otherwise)")
    ap.add_argument("--mlp-index", required=True,
                    help="explicit path to the sidecar JSON index (read with --reuse-mlp, written otherwise)")
    ap.add_argument("--reuse-mlp", action="store_true",
                    help="reuse the existing --mlp-sidecar/--mlp-index instead of quantizing the MLP")
    ap.add_argument("--imatrix", default="",
                    help="llama.cpp imatrix GGUF path (required unless --reuse-mlp)")
    ap.add_argument("--type-map", default="",
                    help="optional explicit type map JSON path (default: plan from tools/quant_rank.json; "
                         "if the path does not exist, plan and write it there)")
    ap.add_argument("--budget-mib", type=float, default=8700.0, help="MLP size budget when planning a type map")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--chunk-rows", type=int, default=64)
    ap.add_argument("--cache-dir", default="", help="optional per-tensor cache directory")
    args = ap.parse_args()

    bf_path = Path(args.bf16).resolve()
    nv_path = Path(args.nvfp4).resolve() if args.nvfp4 else None
    assistant = Path(args.assistant).resolve()
    out_abs = Path(args.out).resolve()
    sidecar = Path(args.mlp_sidecar).resolve()
    index = Path(args.mlp_index).resolve()
    if not bf_path.is_dir():
        raise SystemExit(f"BF16 snapshot directory not found: {bf_path}")
    if nv_path is not None and not nv_path.is_dir():
        raise SystemExit(f"NVFP4 snapshot directory not found: {nv_path}")
    if not assistant.is_dir():
        raise SystemExit(f"assistant snapshot directory not found: {assistant}")
    if not (bf_path / "config.json").is_file():
        raise SystemExit(f"missing {bf_path / 'config.json'}")
    if not (assistant / "config.json").is_file():
        raise SystemExit(f"missing {assistant / 'config.json'}")
    proc_path = bf_path / "processor_config.json"
    proc_cfg = json.loads(proc_path.read_text()) if proc_path.is_file() else {}

    if args.reuse_mlp:
        if args.imatrix:
            raise SystemExit("--imatrix cannot be combined with --reuse-mlp")
        if not sidecar.is_file() or not index.is_file():
            raise SystemExit(
                f"existing MLP sidecar/index not found ({sidecar}, {index}); "
                "omit --reuse-mlp and pass --imatrix to quantize it")
        print(f"[mlp] reusing {sidecar} + {index}", flush=True)
    else:
        if not args.imatrix:
            raise SystemExit("--imatrix PATH is required unless --reuse-mlp is given")
        imatrix = Path(args.imatrix).resolve()
        if not imatrix.is_file():
            raise SystemExit(f"imatrix not found: {imatrix}")
        type_map_tmp = None
        try:
            if args.type_map:
                type_map = Path(args.type_map).resolve()
                if not type_map.is_file():
                    plan_type_map(QUANT_RANK_PATH, args.budget_mib, type_map)
            else:
                type_map_tmp = Path(tempfile.mkdtemp(prefix="muse_typemap_"))
                type_map = type_map_tmp / "type_map.json"
                plan_type_map(QUANT_RANK_PATH, args.budget_mib, type_map)
            cache = Path(args.cache_dir).resolve() if args.cache_dir else None
            lib_path = build_llama_cpp(args.threads)
            quantize_mlp(bf_path, imatrix, type_map, sidecar, index, str(lib_path),
                         args.threads, args.chunk_rows, cache)
        finally:
            if type_map_tmp is not None:
                shutil.rmtree(type_map_tmp, ignore_errors=True)

    sidecar_index = json.loads(index.read_text())
    bf_cfg = json.loads((bf_path / "config.json").read_text())
    as_cfg = json.loads((assistant / "config.json").read_text())
    cfg, cfg_lines = build_config_lines(bf_cfg, proc_cfg, as_cfg)
    print(f"[config] layers={cfg['n_layers']} vision={cfg['v_layers']} drafter={cfg['d_layers']} "
          f"mlp={sidecar}", flush=True)

    bf_store = HFStore(bf_path)
    nv_store = HFStore(nv_path) if nv_path is not None else None
    as_store = HFStore(assistant)

    lib_tmp = Path(tempfile.mkdtemp(prefix="muse_fp4q_"))
    out_abs.parent.mkdir(parents=True, exist_ok=True)
    src_dir = Path(tempfile.mkdtemp(prefix=".muse_raw_", dir=str(out_abs.parent)))
    out_tmp = out_abs.with_name(f".{out_abs.name}.tmp.{os.getpid()}")
    try:
        qz = None
        mxfp8_matrix = None
        if nv_store is not None:
            print(f"[nvfp4] target: {nv_path} (released attention/embedding/head/norms + vision)",
                  flush=True)
        else:
            ue, cpu_fp4q_rows, mxfp8_matrix = _basalt_helpers()
            lib_path = _compile_fp4q(lib_tmp)
            qz = NVFP4Quantizer(lib_path, ue, cpu_fp4q_rows)
            print(f"[nvfp4] quantizer: {'CUDA helper' if qz.lib is not None else 'CPU fallback'}",
                  flush=True)
        manifest = Path(args.manifest).resolve() if args.manifest else src_dir / "model_final.manifest"
        source_path = src_dir / "raw_sources.bin"
        sf = SourceFile(source_path)
        try:
            t0 = time.time()
            build_source_manifest(bf_store, as_store, nv_store, qz, mxfp8_matrix, sf,
                                  cfg_lines, cfg, sidecar, sidecar_index, manifest, source_path)
            print(f"[convert] target/vision/drafter/tokenizer in {time.time() - t0:.1f}s", flush=True)
        finally:
            sf.close()
        pack_model(manifest, out_tmp)
        os.replace(out_tmp, out_abs)
        print(f"[done] {out_abs}: {out_abs.stat().st_size} bytes", flush=True)
    finally:
        if out_tmp.exists():
            out_tmp.unlink()
        shutil.rmtree(src_dir, ignore_errors=True)
        shutil.rmtree(lib_tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
