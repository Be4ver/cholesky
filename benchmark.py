#!/usr/bin/env python3
"""Measure device events and validate each process's final FP32 factor."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky
from scipy.linalg.blas import dsyrk

ROOT = Path(__file__).resolve().parent / "cholesky"
ORDERS = [128, 256, 512, 1024, 2048, 4096, 8192]
WARMUPS, SAMPLES = 6, 41
MIX_CORES = {512: 3, 1024: 7, 2048: 12, 4096: 12}
REF_CORES = {512: 9, 1024: 8, 2048: 16, 4096: 17}


def configurations(n):
    items = {
        "stream3": ("baselines/stream3", 20),
        "tuned": ("tuned/mix8192", 20),
        "final32": ("baselines/final32", 20),
        "ref": ("tuned/ref8192", 20),
    }
    if n in MIX_CORES:
        items["tuned_auto"] = ("tuned/mix8192", MIX_CORES[n])
        items["ref_auto"] = ("tuned/ref8192", REF_CORES[n])
    if n == 8192:
        items["peak"] = ("peak/mix8192", 20)
        items["dense"] = ("dense8192/mix8192", 20)
    return items


def balanced(keys):
    # Even-size Williams design. Every configuration visits every position.
    k = len(keys)
    offsets = [0] + [(i+1)//2 if i % 2 else k-i//2 for i in range(1, k)]
    for r in range(k):
        yield [keys[(i+r) % k] for i in offsets]


def digest(x):
    return hashlib.sha256(memoryview(x).cast("B")).hexdigest()


def metrics(x, ref):
    # Strictly positive reference factors on this input family.
    n = len(x)
    max_abs = max_rel = error2 = norm2 = 0.0
    abs_at = rel_at = [0, 0]
    wrong = 0
    for i in range(0, n, 128):
        j = min(n, i+128)
        a = ref[i:j, :j].astype(np.float64, order="C", copy=True)
        d = np.abs(x[i:j, :j] - a)
        upper = np.triu_indices(j-i, 1)
        a[:, i:j][upper] = 0.0
        d[:, i:j][upper] = 0.0
        norm2 += np.einsum("ij,ij->", a, a)
        error2 += np.einsum("ij,ij->", d, d)
        rel = np.divide(d, np.abs(a), out=np.zeros_like(d), where=a != 0)
        rel[(a == 0) & (d != 0)] = np.inf
        wrong += int(np.count_nonzero(rel >= 1e-3))
        if d.max() > max_abs:
            k = int(d.argmax())
            max_abs, abs_at = float(d.flat[k]), [i+k//j, k % j]
        if rel.max() > max_rel:
            k = int(rel.argmax())
            max_rel, rel_at = float(rel.flat[k]), [i+k//j, k % j]
    return dict(max_abs=max_abs, abs_at=abs_at, max_rel=max_rel, rel_at=rel_at,
                wrong=wrong, fro_rel=float(np.sqrt(error2/norm2)))


def residual(a, x):
    # DSYRK computes the lower triangle. Count off-diagonal terms twice.
    prod = dsyrk(1.0, x.astype(np.float64).T, lower=1, trans=1)
    norm2 = error2 = 0.0
    for i in range(0, len(a), 256):
        j = min(len(a), i+256)
        t = a[i:j, :j].astype(np.float64)
        d = prod[i:j, :j] - t
        upper = np.triu_indices(j-i, 1)

        def square(z):
            z[:, i:j][upper] = 0.0
            return 2*np.einsum("ij,ij->", z, z) - np.square(z[:, i:j].diagonal()).sum()

        norm2 += square(t)
        error2 += square(d)
    return float(np.sqrt(error2/norm2))


def verify(x, a, u, l64):
    if not np.isfinite(x).all() or not (x.diagonal() > 0).all():
        raise ValueError("Nonfinite factor or nonpositive pivot")
    gold = metrics(x, u.T)
    independent = metrics(x, l64)
    res = residual(a, x)
    return dict(generator=gold, fp64=independent, residual=res,
                min_diag=float(x.diagonal().min()),
                passed=(gold["wrong"] == independent["wrong"] == 0 and res < 1e-4))


def execute(work, exe, device, n, cores):
    out = work.parent / "output/A_gm.bin"
    if out.exists():
        out.unlink()
    args = [exe, device, n, n, cores, SAMPLES, WARMUPS]
    stdout = subprocess.check_output(list(map(str, args)), cwd=work, text=True, timeout=180)
    samples = []
    mode = None
    for line in stdout.splitlines():
        if line.startswith("sample "):
            _, idx, value = line.split()
            if int(idx) != len(samples):
                raise ValueError(line)
            samples.append(float(value))
        if line.startswith("mode "):
            mode = int(line.split()[1])
    if ("finish" not in stdout.splitlines() or len(samples) != SAMPLES
            or not np.isfinite(samples).all() or min(samples) <= 0):
        raise RuntimeError(stdout)
    x = np.fromfile(out, dtype=np.float32).reshape(n, n)
    # The legacy and padded kernels only specify the lower triangle.
    for i in range(n):
        x[i, i+1:] = 0
    return samples, mode, x


def run_order(n, opt, log, writer):
    variants = configurations(n)
    with tempfile.TemporaryDirectory(dir=opt.tmp) as temp:
        work = Path(temp) / "build"
        work.mkdir()
        generator = ROOT / "tuned/mix8192/scripts/gen_data.py"
        subprocess.run([sys.executable, generator, str(n), "--seed", "149"],
                       cwd=work, check=True)
        a = np.fromfile(work.parent / "input/A_gm.bin", np.float32).reshape(n, n)
        u = np.fromfile(work.parent / "output/result.bin", np.float32).reshape(n, n)
        if not np.array_equal(a, a.T):
            raise ValueError("Expected symmetric FP32 input")
        l64 = cholesky(a.astype(np.float64), lower=True, overwrite_a=True)
        identity = dict(n=n, seed=149, a_sha256=digest(a), u_sha256=digest(u))
        print(n, identity["a_sha256"], flush=True)
        cache = {}
        for r, order in enumerate(balanced(list(variants)), 1):
            for pos, name in enumerate(order, 1):
                project, cores = variants[name]
                exe = ROOT / project / "build/llt_main"
                samples, mode, x = execute(work, exe, opt.device, n, cores)
                key = digest(x)
                if key not in cache:
                    cache[key] = verify(x, a, u, l64)
                check = cache[key]
                row = dict(**identity, variant=name, cores=cores, round=r, position=pos,
                           mode=mode, factor_sha256=key, **check)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                if not check["passed"]:
                    raise ValueError(row)
                for i, us in enumerate(samples):
                    writer.writerow([n, name, cores, r, pos, i, us])
                print(n, r, pos, name, np.median(samples), "us PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--orders", type=int, nargs="+", choices=ORDERS, default=ORDERS)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--tmp", help="scratch directory for input and output binaries")
    opt = parser.parse_args()
    if len(set(opt.orders)) != len(opt.orders):
        parser.error("duplicate orders")
    lock = os.environ.get("LLT_RUN_LOCK", str(ROOT.parent / ".device.lock"))
    with open(lock, "a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        opt.out.mkdir(parents=True)
        with (opt.out / "checks.jsonl").open("x") as log, \
             (opt.out / "samples.csv").open("x", newline="", buffering=1) as data:
            writer = csv.writer(data, lineterminator="\n")
            writer.writerow(["n", "variant", "cores", "round", "position", "sample", "device_us"])
            for n in opt.orders:
                run_order(n, opt, log, writer)


if __name__ == "__main__":
    main()
