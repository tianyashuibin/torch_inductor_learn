# TorchInductor 六周学习计划

本计划以仓库中的 `compile_expriment.py` 为起点，目标是能够解释 TorchInductor 如何把 PyTorch 运算转换成可执行代码，并用实验说明优化效果与性能瓶颈。

## 时间与学习方式

- 每周安排 5 次学习，每次 60–90 分钟，总计约 5–7 小时。
- 每次按“提出问题 → 预测结果 → 运行实验 → 对照产物 → 写结论”推进。
- 以 T4 服务器上的 CUDA 后端为主要实验环境；本地 CPU 产物用于对照。第一周熟悉链路，第二周开始阅读 GPU 生成代码。
- 若某周验收没有完成，优先补齐核心实验，再进入下一周。

## 六周路线

| 周次 | 主题 | 核心产出 |
| --- | --- | --- |
| [第 1 周](week-01-compilation-pipeline.md) | 编译链路与调试产物 | 当前模型从 Python 到生成代码的对应表 |
| [第 2 周](week-02-fusion-and-memory.md) | 融合、归约与内存 | 四类算子的融合及 buffer 分析 |
| [第 3 周](week-03-graph-breaks-and-dynamic-shapes.md) | 断图、guards 与动态形状 | 编译行为实验矩阵及日志解释 |
| [第 4 周](week-04-source-code.md) | 核心源码阅读 | 一个小算子的源码调用路径 |
| [第 5 周](week-05-performance.md) | 性能测量与归因 | 可复现的性能报告 |
| [第 6 周](week-06-capstone.md) | 综合案例 | 一个训练或 GPU 案例的完整分析 |

## 编译链路

```text
Python / PyTorch
  → TorchDynamo：捕获 FX 图，建立 guards
  → AOTAutograd：处理前向/反向图，进行相关图转换
  → TorchInductor：lowering → IR → scheduling/fusion → codegen
  → 生成的 wrapper + CPU C++ / GPU Triton 等 kernel 或外部算子调用
```

这是学习用的概览。实际阶段和图转换受 PyTorch 版本、推理/训练模式及后端影响。Dynamo 捕获的图与 Inductor 接收到的图可能不同，不能把两者混为一谈。

## 当前仓库的起点

先完成 [T4 服务器环境准备与实验规范](t4-server.md)，确认 eager、CUDA 和 Inductor/Triton 最小实验均能运行，再开始第一周。

- `compile_expriment.py`：模型、eager/compile 对比、Dynamo explain、FX 可视化与 ONNX 导出。
- `torch_compile_experiment/`：已有 Dynamo FX 图和 ONNX 文件。
- `torch_compile_debug/`：已有 Inductor 图、融合前后 IR、生成代码。
- 现有 CPU 产物中，矩阵乘法与 bias 使用 `extern_kernels.addmm`，ReLU 与乘法生成融合的 C++ kernel，并复用输出 buffer。这是需要逐步解释的观察，不是所有环境下都固定成立的结果。

现有脚本包含 Graphviz、ONNX 等附加环节。学习主链路时，可新增最小实验脚本，只保留模型、输入、编译、正确性检查和需要的调试配置，减少附加依赖。

## 建议的实验与笔记目录

以下为建议结构，按学习进度创建；本次只提供计划文档。

```text
experiments/
  week01/
  week02/
  week03/
  week04/
  week05/
  week06/
notes/
  week01.md
  ...
  week06.md
```

每个实验记录：PyTorch 版本、Python 版本、操作系统、设备、dtype、shape、stride、线程数、编译参数和启动命令。有 GPU 时补充 GPU 型号、CUDA 版本。

## 通用实验规则

1. 每个最小实验尽量使用独立进程，避免前一次编译、缓存和全局配置干扰。
2. 调试配置在导入 PyTorch 前设置；不要假设每次运行都生成完整的新调试文件，缓存命中可能影响产物。
3. 每次比较都先验证正确性。容差应与 dtype、运算和输入规模匹配，不要求浮点结果逐位相同。
4. 前五周默认使用推理模式，保持 eager 与 compiled 的梯度模式一致；第六周训练实验再开启梯度。
5. 调试与性能测量分开运行，测量时关闭不必要的日志和调试输出。
6. 调试日志、内部 API 和源码路径可能随版本变化。先查看本地安装版本，再核对对应版本文档与源码。
7. 无法解释的现象先记录输入和产物，不急于归纳成通用规则。

## 笔记模板

```markdown
# 实验名称

## 问题与预测
本次只回答什么问题？预期发生什么？

## 环境与复现
版本、设备、输入、编译参数、运行命令。

## 观察证据
Python 表达式、FX 图、IR、生成代码、必要的日志或性能数据。

## 解释
观察是否支持预测？还有什么其他解释？

## 结论与边界
本实验能证明什么？哪些结论还需要其他输入或设备验证？
```

## 参考入口

- [torch.compile 文档](https://pytorch.org/docs/stable/generated/torch.compile.html)
- [torch.compiler 文档](https://pytorch.org/docs/stable/torch.compiler.html)
- [torch.compiler 故障排查](https://pytorch.org/docs/stable/torch.compiler_troubleshooting.html)
- [PyTorch 源码](https://github.com/pytorch/pytorch)：阅读时切换到与本地版本对应的 tag/commit。
- [torch.utils.benchmark 文档](https://pytorch.org/docs/stable/benchmark_utils.html)
- [Triton 教程](https://triton-lang.org/main/getting-started/tutorials/index.html)：第二周查阅索引与归约，第四周结合 codegen 阅读，第六周综合使用。

stable 文档可能比本地安装版本更新。出现行为差异时，以本地运行结果和对应版本源码为准。
