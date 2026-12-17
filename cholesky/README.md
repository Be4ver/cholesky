# 算子与 ACL 接口

原生 FP32 输入，直接输出 FP32 Cholesky 因子。A 必须对称正定。只读取其有效下三角。应用应保证输入满足前提，并为每条同时执行的流提供独立的计划和工作空间。误差随矩阵的条件数、尺度和符号分布变化。

## 通用版的分工

- [主机调度器](tuned/mix8192/llt_custom_tiling.cpp) 根据 128 列条带数和 AIC 数构造任务描述符以及每轮的任务范围。调度表可以在同一配置下复用。8192 阶、20 核使用专门调度。
- [MIX 内核](tuned/mix8192/llt_custom.cpp) 为每个逻辑核启动 1 个 AIC 和 2 个 AIV。[AIV 路径](tuned/mix8192/llt_aiv.hpp) 读取下三角，维护负 Schur 补，处理 64 阶对角面板、精度拆分和因子写回。[AIC 路径](tuned/mix8192/llt_aic.hpp) 负责面板求解、关键行和后续 128×128 块的更新。
- [stream3](baselines/stream3/) 将操作数拆成 FP16 高位和余项，后台更新包含高位乘积及两个交叉项，使用 FP32 累加。[通用混合版](tuned/mix8192/) 保留完整的 FP32 因子，依据输入统计量选择更新算法。对本项目的正因子输入，在满足分流条件时可以压缩后台乘积。设备上的筛查和必要的重算都在同一次 MIX 调用中完成。
- 每个项目使用各自的布局、调度和内核静态库。不同变体导出相同的内核符号，请在一个可执行文件中只链接一个求解器。API 需要关闭 `LLT_TRACE_PHASES`。

## 编译

从仓库根目录执行 `bash build.sh`，然后运行 `bash build_api.sh`。第二个脚本分别构建通用检查程序 `cholesky/api/build/llt_device_check` 和两个 8192 专用检查程序 `cholesky/api8192/build-{dense8192,peak}/llt_direct_check`。调用方需先初始化 ACL 上下文和流，持有设备输入、输出和工作空间，直到流上工作完成。三块内存不能重叠，工作空间至少 32 字节对齐。

构建完成后，可在仓库根目录验证适配器。在同一个 shell 中加载 CANN，并让 Python 找到驱动库。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
python3 test_api.py --device 0 --tmp /dev/shm
```

[检查脚本](../test_api.py) 在 512 阶验证连续接口的行距间隙和填充接口，在 8192 阶交替提交项目正定矩阵和单位矩阵。正定矩阵的输入上三角填入 NaN，以检测意外使用。此项检查的样本独立于设备基准表。

## 1 至 8192 阶

下游 CMake 用 `add_subdirectory` 加入 [api](api/)，链接 `llt_device_api`。该接口默认选择 `tuned/mix8192`。下面的 `a` 和 `l` 是设备上的 FP32 指针，`lda` 和 `ldl` 均以元素计，至少为 `n`。示例中的 `check` 表示调用方的 ACL 错误检查函数。

```cpp
#include "llt_device.hpp"

llt910::Plan plan(n, 20);
void *workspace = nullptr;
size_t bytes = plan.DenseWorkspaceBytes();
check(aclrtMalloc(&workspace, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
plan.Bind(workspace, bytes);
plan.DenseAsync(stream, a, lda, l, ldl);
check(aclrtSynchronizeStream(stream));
check(aclrtFree(workspace));
```

`DenseAsync` 依次提交下三角打包、分解和写回。输出上三角为正零，保留行末间隙。常规性能表只测其中的分解内核。

若已有填充布局，改用 `PaddedWorkspaceBytes()` 和 `PaddedAsync(stream, a, l)`。两个矩阵起始地址至少 32 字节对齐，均分配 `PaddedMatrixBytes()` 字节。将 A 的虚拟行和列补零。此调用只发射一次 MIX 内核，设备 L 只定义有效下三角。可参阅 [完整检查程序](api/check.cpp)。

## 8192 阶专用接口

CMake 设置 `LLT_VARIANT` 为 `dense8192` 或 `peak`，加入 [api8192](api8192/) 并链接 `llt_direct_api`。两种布局都使用 20 个 AIC。A 和 L 各分配 `DirectPlan::MatrixBytes()` 字节并至少 32 字节对齐。`Stride()` 分别返回 8192 和 8256。连续版在设备上保证上三角为正零，填充版只定义下三角。

```cpp
#include "llt_direct.hpp"

llt910::DirectPlan plan;
void *workspace = nullptr;
size_t bytes = plan.WorkspaceBytes();
check(aclrtMalloc(&workspace, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
plan.Bind(workspace, bytes);
plan.Enqueue(stream, a, l);
check(aclrtSynchronizeStream(stream));
check(aclrtFree(workspace));
```

两个 API 都可以在同一条流上重复提交，工作空间只需绑定一次。可在同步之后用 `ReadMode()` 读取最近一次的设备模式。[专用检查程序](api8192/check.cpp) 在同一流上连续提交两次，并检查输入未被更改、内存边界和输出布局。
