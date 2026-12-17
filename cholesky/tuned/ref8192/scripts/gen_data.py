"""Generate the project's native FP32 input and FP32 reference U (L = U.T)."""
import argparse
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("n", type=int, nargs="?", default=32, help="square order, 1..8192")
parser.add_argument("--dtype", choices=("float32",), default="float32")
parser.add_argument("--seed", type=int, default=149)
parser.add_argument("--upper-nan", action="store_true", help="poison the unused strict upper input")
args = parser.parse_args()
n = args.n
if not 1 <= n <= 8192:
    parser.error("expected 1 <= N <= 8192")

rng = np.random.RandomState(args.seed)
u = np.triu(rng.rand(n, n) + 0.1).astype(np.float32)
np.fill_diagonal(u, rng.randint(50, 100, size=n).astype(np.float32))
a = u.T @ u
if args.upper_nan:
    for i in range(n):
        a[i, i+1:] = np.nan

# The executable uses the same paths relative to the build directory.
for directory in ("../input", "../output"):
    Path(directory).mkdir(exist_ok=True)
a.tofile("../input/A_gm.bin")
u.tofile("../output/result.bin")
print(f"Generated {n}x{n} FP32 A and U, seed={args.seed}, upper_nan={args.upper_nan}")
