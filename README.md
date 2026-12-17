# Ascend 910B3 混合精度 Cholesky

在 Ascend 910B3 上将实对称正定矩阵 $A$ 分解为 $LL^\mathsf{T}$。输入和因子均为 FP32。通用版支持 1 至 8192 阶，两个 8192 阶专用版分别面向连续矩阵和只消费下三角的应用。

[性能报告](REPORT.md) · [交互报告下载](results/report.html) · [算子源码](cholesky/) · [C++ 接口](cholesky/README.md) · [测试程序](benchmark.py)

## 实测摘要

同一张 Ascend 910B3 上，8192 阶通用混合版将设备中位时间由 3299.91 μs 降至 1895.99 μs，固定 20 核加速 **1.740×**。专用版 peak 为 1880.10 μs，连续布局 dense8192 为 1975.12 μs。固定 20 核的通用版在 128 至 1024 阶变慢。全部 212 份进程输出通过项目因子、FP64 分解和重构残差检查。

![设备耗时对比](results/speedup.svg)

[完整报告](REPORT.md) 列出分位数、按阶选核、纯 FP32 对照和最大误差。下载 [独立 HTML](results/report.html) 并在本地打开，可切换配置、点击阶数查看逐轮数据。

## 选择实现

|项目|适用场景|设备输出|
|:---|:---|:---|
|[tuned/mix8192](cholesky/tuned/mix8192/)|通用混合精度，1 至 20 个 AIC|每行 $128\lceil n/128\rceil+64$ 个 FP32 元素，只定义下三角|
|[dense8192/mix8192](cholesky/dense8192/mix8192/)|8192 阶，20 个 AIC，行主序连续存储|行距 8192，设备将严格上三角清零|
|[peak/mix8192](cholesky/peak/mix8192/)|8192 阶，20 个 AIC，应用可接受填充|行距 8256，只定义下三角|
|[tuned/ref8192](cholesky/tuned/ref8192/)|原生 FP32 性能对照|与通用混合精度版相同的外部布局|

保留 [stream3](cholesky/baselines/stream3/) 和 [final32](cholesky/baselines/final32/) 作为优化前的混合精度与原生 FP32 基线。构建脚本显式选择两个基线的 FP32 输入。数值验收使用项目因子和 SciPy 的 FP64 分解。

## 复现实测

验证环境为 Linux AArch64、Ascend 910B3、CANN 8.2.RC1、Bisheng 15.0.5、GCC 9.4、Python 3.9.2、NumPy 1.26.4 和 SciPy 1.13.1。需要 CMake 和可用的 Ascend 驱动。脚本从 `/usr/local/Ascend/ascend-toolkit/set_env.sh` 加载环境。在仓库根目录运行下面的命令。

```bash
bash build.sh
bash run.sh --device 0 --out local-run --tmp /dev/shm
python3 summarize.py local-run
python3 plot.py local-run
```

- `build.sh` 编译六个项目并运行各自的调度测试。用 `LLT_JOBS=4` 控制编译并发。
- `--out` 指向新目录。省略 `--tmp` 会使用系统临时目录。若只想试跑小矩阵，可加 `--orders 128 256`。默认测试 128、256、512、1024、2048、4096 和 8192 阶。
- 比较同一设备的多个作业时可将环境变量 `LLT_RUN_LOCK` 指向同一锁文件。默认锁定当前仓库。8192 阶需要数 GiB 可用内存以生成输入和计算 FP64 参考。
- `samples.csv` 保存每次 ACL 设备事件时间，单位为微秒。`checks.jsonl` 保存每个进程末次输出的双参考误差、最差坐标、残差、模式和 SHA-256。`summarize.py` 检查轮次、顺序、样本数、输入一致性与验收结果，然后生成 `rounds.csv` 和 `summary.csv`。

## 只构建通用版并分解一个矩阵

下列命令在一个临时目录中生成 1024 阶输入并写出因子。已有输入时，跳过生成器，在运行 `llt_main` 前将原生 FP32 矩阵保存为 `$demo/input/A_gm.bin`，并把行数和列数改成对应的阶数。

```bash
root=$PWD
solver="$root/cholesky/tuned/mix8192"
(cd "$solver" && bash scripts/remote_build.sh)
source "$solver/scripts/llt_env.sh"
demo=$(mktemp -d)
mkdir -p "$demo"/{input,output,build}
cd "$demo/build"
python3 "$solver/scripts/gen_data.py" 1024
"$solver/build/llt_main" 0 1024 1024 20
echo "$demo/output/A_gm.bin"
```

文件均为无头、行主序、连续的 $n\times n$ 个小端 FP32 数。命令行参数依次为设备号、行数、列数和 AIC 数。分解入口读取下三角。通用版写文件前在主机上将严格上三角清零。直接使用设备指针请见 [ACL 接入说明](cholesky/README.md)。
