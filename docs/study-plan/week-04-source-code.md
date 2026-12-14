# 第 4 周：沿一个算子阅读核心源码

[返回总计划](README.md)

## 本周目标

以 T4 上的 `torch.relu(x + 1.0) * 0.5` 为线索，找出编译入口、lowering、IR、调度与 Triton codegen 的关键关系。重点建立可验证的路径，不要求通读整个目录。

## T4 源码主线

公共的编译入口、lowering、IR 与 scheduler 阅读任务保持不变。第 4 次以 `codegen/triton.py` 和当前版本相关的 GPU scheduling 模块为主，追踪索引、mask、load/store、kernel 配置及 wrapper 调用生成。下面 CPU codegen 的任务作为本地对照选学。

最终路径图用 `Triton kernel codegen + CUDA wrapper` 替换 CPU codegen，并将一个真实生成的 mask 或索引表达式对应到源码。CPU/GPU 共用哪些阶段、在哪个接口分派到不同后端，是本周新增的核心问题。

## 学习安排

| 次数 | 时间 | 任务 | 当日产出 |
| --- | --- | --- | --- |
| 第 1 次 | 60 分钟 | 确定源码版本和编译入口 | 版本信息与入口调用关系 |
| 第 2 次 | 90 分钟 | 跟踪 pointwise lowering | 一个 ATen 算子到 IR 的记录 |
| 第 3 次 | 60–90 分钟 | 阅读 IR 与 realization | 计算表达式和 buffer 的关系 |
| 第 4 次 | 90 分钟 | 阅读 scheduler 与 codegen | 融合与代码生成路径 |
| 第 5 次 | 60 分钟 | 回到产物核对推断 | `notes/week04.md` |

## 第 1 次：定位入口

1. 用 `torch.__file__` 找到当前安装包，记录 `torch.__version__` 与 `torch.version.git_version`。
2. 优先阅读本地 Python 源码；需要在线阅读时，选择对应 tag/commit。
3. 用 `rg` 搜索 `torch/_inductor/compile_fx.py` 中的编译入口函数。
4. 找出图进入 Inductor、创建图 lowering 对象、触发编译的衔接位置。
5. 只记录主路径，先跳过缓存、分布式、特殊设备和复杂异常处理。

常见阅读入口如下，名称与位置需要按版本核对：

| 模块 | 要回答的问题 |
| --- | --- |
| `compile_fx.py` | 图如何进入 Inductor 编译流程？ |
| `graph.py` | FX 节点如何被解释并转成内部表示？ |
| `lowering.py` | 某个 ATen 运算对应什么 lowering？ |
| `ir.py` | 计算、buffer 与 layout 如何表示？ |
| `scheduler.py` | 依赖、融合与调度如何处理？ |
| `codegen/cpp.py` 等 | CPU 循环和表达式如何生成？ |
| wrapper 相关 codegen | 分配、调用与返回代码如何生成？ |

## 第 2 次：跟踪 lowering

从 Inductor 图中实际出现的 ATen target 出发，避免只按 Python API 名称搜索。

1. 找到 `add` 或 ReLU 对应的 lowering 注册位置。
2. 追踪 pointwise 辅助函数，观察输入如何转换为 loader/索引访问。
3. 查找生成 pointwise IR 的位置。
4. 记录运算表达式与输出 shape/dtype 的处理方式。
5. 用两三段关键代码解释路径，避免整页复制源码。

若 ReLU 已被改写成其他 ATen 运算，按转换图里的实际 target 继续查找。

## 第 3 次：理解 IR 与 realization

围绕 pointwise、buffer、layout 相关类回答：

- 一个计算是否一创建就必须分配内存？
- 什么时候只是可组合的计算表达式？
- 什么情况下需要把结果 materialize/realize 成 buffer？
- size 与 stride 在哪里影响索引？
- 最终输出的存储要求怎样进入处理流程？

将单输出函数与第二周多输出变体对照。不要把 lowering IR、调度 IR 和生成代码当成同一种表示。

## 第 4 次：scheduler 与 codegen

1. 在 `scheduler.py` 找到节点依赖与融合相关入口。
2. 阅读一个 pointwise 融合相关的判断路径，记录它检查的条件。
3. 找出融合后节点交给 CPU codegen 的衔接位置。
4. 在 CPU codegen 中定位循环、load/store、向量化表达式的生成位置。
5. 找出 wrapper 分配输出和调用生成 kernel 的位置。

不要仅靠函数名称推断实际调用关系。用调用点、日志或可选断点验证至少一段路径。

断点与插桩为选学；若修改本地源码，先使用单独的源码 checkout 或可恢复副本，避免直接改动日常使用的安装包。

## 第 5 次：形成可复核的说明

整理一张实际调用路径图，至少包含：

```text
编译入口 → 图处理 → 算子 lowering → 计算 IR
  → 必要的 buffer realization → scheduler/fusion
  → CPU kernel codegen + wrapper codegen
```

每个节点标注对应版本的文件与函数，并注明“已从调用点确认”或“仍是推断”。最后回到 IR 与 `output_code.py`，解释一个具体 load、计算和 store 是如何出现的。

## 验收标准

- [ ] 源码与本地实验版本匹配。
- [ ] 能追踪至少一个实际 ATen target 的 lowering。
- [ ] 能区分计算表达式、buffer 与调度节点。
- [ ] 能指出一个融合判断条件及其来源。
- [ ] 能把生成代码中的关键表达式对应到源码阶段。
- [ ] 笔记包含函数调用证据，不只是模块简介。

## 常见误区

- 从头通读大文件，却没有具体问题。
- 用最新版源码解释旧版本实验产物。
- 认为所有融合逻辑都集中在一个函数。
- 看到一个名为 `compile` 的函数就把它当作全部编译过程。
