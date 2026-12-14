# 第 1 周：看懂编译链路与产物

[返回总计划](README.md)

## 本周目标

用当前 `SimpleModel` 解释“Python 运算 → FX 图 → Inductor IR → 最终执行代码”，理解各类产物分别回答什么问题。

本周不要求深入源码，也不把性能作为主要目标。

## T4 执行安排

先完成 [服务器检查](t4-server.md)，再将当前模型的输入放在 `cuda` 上运行。GPU 产物作为本周主线，本地已有 CPU 产物作为对照。

第 4 次先读 GPU wrapper，查找实际的外部调用、生成 kernel、分配与复用，再对照下面的 CPU 阅读任务。GPU 不保证使用与 CPU 相同的 `addmm` 和融合组合，必须按新产物填写对应表。Triton kernel 本周只识别调用、load、计算和 store；第二周再分析索引与 mask。

## 学习安排

| 次数 | 时间 | 任务 | 当日产出 |
| --- | --- | --- | --- |
| 第 1 次 | 60 分钟 | 记录环境；阅读当前脚本；识别首次编译与后续执行 | 环境表和模型运算清单 |
| 第 2 次 | 60–90 分钟 | 阅读 Dynamo FX 图及 explain 信息 | 每个 FX 节点的输入、输出与作用 |
| 第 3 次 | 60–90 分钟 | 对照 Inductor 接收的图及融合前后 IR | 图转换与融合变化记录 |
| 第 4 次 | 90 分钟 | 阅读 `output_code.py` 的 wrapper 与 C++ kernel | Python 到执行代码对应表 |
| 第 5 次 | 60 分钟 | 用最小脚本复现；整理四个关键问题 | `notes/week01.md` |

## 第 1 次：建立实验基线

1. 记录 `torch.__version__`、`torch.__file__`、Python 版本、设备和线程数。
2. 阅读 `compile_expriment.py`，列出 `matmul`、bias 加法、ReLU、乘法四个运算。
3. 区分三个动作：调用 `torch.compile` 创建可调用对象、首次执行触发编译、后续执行复用编译结果。
4. 运行脚本或新增最小版本，保留 eager/compiled 正确性检查。
5. 理解 `fullgraph=True` 的作用：要求捕获完整图，遇到不支持的断图情况通常报错；它不意味着生成单个 kernel。

当前实验使用 `no_grad()`，属于推理实验。ONNX 导出和 Graphviz 图片只作为辅助，优先确保主编译实验可以独立运行。

## 第 2 次：阅读 Dynamo FX 图

从 `torch_compile_experiment/fx_graph_0.txt` 开始，逐个标注：

- `placeholder`：输入是什么？shape 是什么？
- `call_function` 等计算节点：对应哪个 Python 运算？
- `output`：输出结构是什么？
- 节点依赖：哪些输入是张量，哪些参数是常数？

阅读 `torch._dynamo.explain(model)(x, w, b)` 输出，记录图数量与 graph break 数。explain 本身会执行分析，不应把它作为正式计时的一部分。

画一张简单数据流图，能从 `x、w、b` 沿着依赖关系走到输出即可。

## 第 3 次：区分图转换与融合

在对应的 `torch_compile_debug/run_.../torchinductor/model_.../` 下阅读：

1. `fx_graph_readable.py`：编译流程中的可读图。
2. `fx_graph_transformed.py`：转换后的图。
3. `ir_pre_fusion.txt`：融合前调度 IR。
4. `ir_post_fusion.txt`：融合后调度 IR。

这些文件属于不同阶段，不要仅凭文件名认定每种转换发生的确切位置。记录每个阶段可见的算子，并找出 `mm + add` 到 `addmm` 的变化在哪两个观察点之间发生。

在 IR 中先关注计算节点、读写 buffer、依赖、循环范围及融合分组，不必一次读懂全部字段。

## 第 4 次：阅读生成代码

从 `output_code.py` 的 `call` 开始，按执行顺序查找：

1. 输入 shape/stride 的检查。
2. 输出 buffer 的分配。
3. `extern_kernels.addmm` 的输入顺序与语义。
4. `cpp_fused_mul_relu_0` 的调用。
5. `buf1 = buf0` 对内存复用的含义。
6. 最终返回值。

再阅读 C++ kernel：循环上界如何对应元素总数？向量宽度是多少？ReLU 和乘法在哪里实现？OpenMP 如何分配循环工作？

注意：wrapper 中的 shape/stride 检查与 Dynamo guards 分属不同层次，第三周再系统比较。

## 第 5 次：复现并归纳

新增最小实验，仍使用 `y = relu(x @ w + b) * 0.5`。固定输入，验证结果，并生成新的调试产物。

整理对应表：

| Python 运算 | Dynamo 图表示 | Inductor 图/IR 表示 | 最终执行位置 | 中间 buffer |
| --- | --- | --- | --- | --- |
| `x @ w` | 根据实测填写 | 根据实测填写 | 根据实测填写 | 根据实测填写 |
| `+ b` | 根据实测填写 | 根据实测填写 | 根据实测填写 | 根据实测填写 |
| `relu` | 根据实测填写 | 根据实测填写 | 根据实测填写 | 根据实测填写 |
| `* 0.5` | 根据实测填写 | 根据实测填写 | 根据实测填写 | 根据实测填写 |

## 验收标准

- [ ] 能解释 Dynamo、AOTAutograd 和 Inductor 的基本分工。
- [ ] 能区分 Dynamo 捕获图与后续转换图。
- [ ] 能说明当前产物中 `addmm` 与融合 C++ kernel 的作用。
- [ ] 有 T4 上的正确性结果和 GPU 产物，能指出一项 CPU/GPU 实现差异。
- [ ] 能说明至少一个 buffer 分配与复用的位置。
- [ ] 能回答为什么完整图仍可能包含多个 kernel 或外部算子调用。
- [ ] 笔记中的每个关键结论都指向具体产物。

## 常见误区

- 把 FX 图节点数量当成最终 kernel 数量。
- 把最终使用 `addmm` 直接归因于 scheduler fusion，而没有核对中间图。
- 认为调用了 `torch.compile` 就已经完成编译。
- 把当前 CPU 代码生成结果当作 GPU 后端的固定行为。
