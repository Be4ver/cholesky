import argparse
import os
import numpy as np

parser = argparse.ArgumentParser(description="Generate a Cholesky input matrix and reference factor.")
parser.add_argument("n", type=int, nargs="?", default=32, help="square matrix dimension")
parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
args = parser.parse_args()
n = args.n
dtype = np.float16 if args.dtype == "float16" else np.float32
print(n)

# A fixed seed keeps generated cases reproducible. Scaling the FP16
# off-diagonal factor entries keeps A well-conditioned after input rounding.
rng = np.random.RandomState(149)
U = np.triu(rng.rand(n, n) + 0.1).astype(np.float32)
if dtype == np.float16:
    U *= np.float32(1.0 / np.sqrt(n))
diag_vals = rng.randint(50, 100, size=n).astype(np.float32)
np.fill_diagonal(U, diag_vals)

# Compute in float32, then serialize the requested interface dtype.
A = (U.T @ U).astype(dtype)
U = U.astype(dtype)
if dtype == np.float16 and (not np.isfinite(A).all() or np.max(np.abs(A)) > 65504):
    raise ValueError("generated FP16 input is non-finite or exceeds 65504")

# 创建必要的目录
os.makedirs("../input", exist_ok=True)
os.makedirs("../output", exist_ok=True)

# 写入 A_gm.bin
with open("../input/A_gm.bin", "wb") as f:
    f.write(A.tobytes())

# 写入 result.bin（上三角矩阵 U）
with open("../output/result.bin", "wb") as f:
    f.write(U.tobytes())

print(f"Generated {n}x{n} {args.dtype} matrices: U (upper triangular) and A = U^T U (positive definite)")
