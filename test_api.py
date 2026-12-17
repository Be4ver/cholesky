#!/usr/bin/env python3
"""Numerical and memory checks for the optional ACL adapters. Run after build_api.sh."""
import argparse
import fcntl
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from benchmark import ROOT, metrics


def run(exe, cwd, *args):
    out = subprocess.check_output([str(exe), *map(str, args)], cwd=cwd,
                                  text=True, timeout=240)
    if "finish" not in out.splitlines() or "checked guards" not in out:
        raise RuntimeError(out)


def check(path, gold):
    x = np.fromfile(path, dtype="f4").reshape(gold.shape)
    if not np.isfinite(x).all() or not (x.diagonal() > 0).all():
        raise ValueError(path.name)
    stats = metrics(x, gold)
    if stats["wrong"]:
        raise ValueError(stats)
    print(path.name, "PASS", stats["max_rel"], flush=True)


def test(device, tmp):
    with tempfile.TemporaryDirectory(dir=tmp) as tmpdir:
        work = Path(tmpdir) / "build"
        work.mkdir()
        for n in [512, 8192]:
            subprocess.run([sys.executable, ROOT / "tuned/mix8192/scripts/gen_data.py",
                            str(n), "--upper-nan"], check=True, cwd=work)
            gold = np.fromfile(work.parent / "output/result.bin", dtype="f4").reshape(n, n).T
            if n == 512:
                for layout in [("dense", 7, 13), ("padded", 0, 0)]:
                    print("General", layout[0], flush=True)
                    run(ROOT / "api/build/llt_device_check", work, device, n, 20, 2, 1, *layout)
                    check(work.parent / "output/A_gm.bin", gold)
                continue
            diagonal = np.eye(n, dtype="f4")
            diagonal.tofile(work / "id.bin")
            for project in ("dense8192", "peak"):
                print(project, flush=True)
                run(ROOT / f"api8192/build-{project}/llt_direct_check", work,
                    device, work.parent / "input/A_gm.bin", work / "id.bin")
                for first in [0, 1]:
                    for i, ref in enumerate([gold, diagonal]):
                        path = work / f"L{first}_{i}.bin"
                        check(path, ref)
                        path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tmp")
    parser.add_argument("--device", type=int, default=0)
    opt = parser.parse_args()
    with open(os.environ.get("LLT_RUN_LOCK", ROOT.parent / ".device.lock"), "a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        test(opt.device, opt.tmp)
