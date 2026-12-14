# T4 服务器环境准备与实验规范

[返回总计划](README.md)

## 设备定位

T4 是 Turing 架构 GPU，compute capability 为 7.5，常见显存配置为 16 GB。它适合学习 TorchInductor 的 CUDA/Triton 路径、融合、归约、动态形状和 FP16 矩阵计算。

- 前四周优先 float32，减少精度变量；第五周再加入 FP16 对照。
- T4 没有原生 BF16/TF32 Tensor Core 路径，不把这两种格式的硬件加速作为本计划目标。
- FP16 张量不代表所有计算都会使用 Tensor Core；需要结合运算类型、形状及实际实现判断。
- 是否能运行取决于所安装的 PyTorch、Triton、CUDA runtime 与驱动组合对该 GPU 的支持。通过最小编译实验确认，不仅检查 `torch.cuda.is_available()`。

## 环境准备

1. 在服务器独立的 venv/conda 环境中安装 PyTorch，保留原有工作环境。
2. 使用 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/) 选择适用于服务器驱动的 CUDA 构建，确认所选版本仍支持 T4。
3. 优先使用该 PyTorch 安装方式配套的 Triton，避免随意单独升级造成组合不匹配。
4. 用 `nvidia-smi` 记录驱动、GPU、显存与占用情况。
5. 冻结本次学习环境的依赖版本。六周内尽量保持版本一致；若升级，重新运行基线并标注产物版本。

`nvidia-smi` 显示的 CUDA 版本表示驱动支持的 CUDA 版本上限，并不等于 PyTorch 使用的 CUDA runtime 版本。后者通过 `torch.version.cuda` 记录。标准二进制安装通常自带所需用户态 runtime，是否需要额外系统 toolkit 取决于安装方式及扩展编译需求。

## 最小环境检查

在服务器保存为 `check_t4.py`，执行 `python check_t4.py`。这段代码尚未在你的服务器运行，需要以服务器结果为准。

```python
import importlib.metadata
import platform
import torch

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("PyTorch CUDA runtime:", torch.version.cuda)
print("Triton:", importlib.metadata.version("triton"))
assert torch.cuda.is_available(), "CUDA unavailable"
print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))

def f(x, b):
    return torch.relu(x + b) * 0.5

x = torch.randn(128, 256, device="cuda")
b = torch.randn(256, device="cuda")
compiled = torch.compile(f, backend="inductor", fullgraph=True)
with torch.no_grad():
    expected = f(x, b)
    actual = compiled(x, b)
    torch.testing.assert_close(expected, actual)
    compiled(x, b)
torch.cuda.synchronize()
print("CUDA + Inductor smoke check passed")
```

检查通过后，可用 `TORCH_COMPILE_DEBUG=1 python check_t4.py` 收集产物。若缓存命中而缺少完整文件，可为该次实验设置独立的 `TORCHINDUCTOR_CACHE_DIR`，记录缓存位置与是否为空。

若失败，按顺序区分：CUDA 不可用、eager CUDA 运算失败、Inductor 编译失败。保留完整异常、版本和驱动信息，再针对故障处理，避免一次更换多个组件。

## 本地与服务器分工

- 本地：编辑脚本、阅读 Markdown、对照已有 CPU 产物、整理报告。
- T4 服务器：运行 CUDA 实验、编译生成 Triton 代码、性能测量与 GPU profiler。
- 用 Git 同步已提交代码，或用 SSH/rsync 同步工作文件；服务器保留独立的实验输出目录。
- 每次输出按周次、实验、设备和时间分目录，避免 CPU/GPU 产物及不同版本互相覆盖。
- 保存脚本版本、环境信息、运行命令、正确性结果、日志、IR、生成代码与 benchmark 原始数据。

当前没有服务器连接信息，本计划只调整实验安排，没有连接服务器或安装软件。

## GPU 计时规则

1. 输入提前创建在 GPU 上，计时不包含随机输入创建及 CPU/GPU 拷贝，除非明确测端到端过程。
2. 测首次调用墙钟时间时，在计时前后调用 `torch.cuda.synchronize()`，避免异步执行漏计。
3. 稳定执行先预热，再使用支持 CUDA 同步的 `torch.utils.benchmark`；或采用 CUDA events 并明确计时口径。
4. 同步墙钟时间更接近调用端观察到的延迟；CUDA events 主要反映设备时间线上的耗时。两者分别报告，不混用计算加速比。
5. 记录 GPU 是否被其他任务占用、温度与功耗状态，选择负载稳定的时间测量，报告波动。
6. 初期使用默认编译模式。研究 `reduce-overhead`、CUDA graphs 或 autotuning 时单独分组，避免同时改变多个因素。
7. CPU 线程实验保留为选学；GPU 性能主要关注规模、kernel launch、访存、归约与矩阵计算。

## T4 上的六周重点

| 周次 | T4 实验重点 |
| --- | --- |
| 第 1 周 | 当前模型在 CUDA 上复现；对照本地 CPU wrapper 与 GPU wrapper |
| 第 2 周 | pointwise/broadcast/reduction 的 Triton 索引、mask 与融合；matmul 外部调用 |
| 第 3 周 | CUDA 输入 shape/stride/dtype 变化和动态 shape guards |
| 第 4 周 | 公共 lowering/IR/scheduler 路径，重点阅读 `codegen/triton.py` 及相关模块 |
| 第 5 周 | GPU 同步计时、规模扫描、float32/float16 对照、CUDA profiler |
| 第 6 周 | LayerNorm 的 Triton 归约案例；时间允许再扩展到 CUDA MLP 训练 |

## 环境验收

- [ ] 已记录 PyTorch、Triton、CUDA runtime、驱动和 GPU 信息。
- [ ] eager CUDA 运算与最小 Inductor 编译均成功。
- [ ] 正确性检查通过，至少获得一组 GPU 生成代码。
- [ ] 知道如何区分首次调用与稳定 GPU 执行时间。
- [ ] 能同步代码并保留可复现的实验输出。
