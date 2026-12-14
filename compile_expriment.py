import os

# 开启 TorchInductor 调试信息
# 建议在 import torch 之前设置
os.environ["TORCH_COMPILE_DEBUG"] = "1"

import torch
import torch.nn as nn
from pathlib import Path
import sys
import tempfile


# macOS conda 环境中，让 Inductor 与 PyTorch 使用同一份 OpenMP 库。
# 头文件取自 conda，动态库取自 PyTorch，避免重复加载 libomp.dylib。
if sys.platform == "darwin" and "CONDA_PREFIX" in os.environ:
    omp_include = Path(os.environ["CONDA_PREFIX"]) / "include"
    torch_omp = Path(torch.__file__).parent / "lib" / "libomp.dylib"
    if (omp_include / "omp.h").is_file() and torch_omp.is_file():
        # 保持临时目录存活，直到实验结束。
        omp_directory = tempfile.TemporaryDirectory(prefix="torch-omp-")
        omp_prefix = Path(omp_directory.name)
        (omp_prefix / "include").symlink_to(omp_include, target_is_directory=True)
        (omp_prefix / "lib").mkdir()
        (omp_prefix / "lib" / "libomp.dylib").symlink_to(torch_omp)
        os.environ["OMP_PREFIX"] = str(omp_prefix)


# ============================================================
# 1. 定义模型
# ============================================================

class SimpleModel(nn.Module):
    def forward(self, x, w, b):
        y = x @ w
        y = y + b
        y = torch.relu(y)
        y = y * 0.5
        return y


model = SimpleModel()

# 输入形状
# x: [512, 1024]
# w: [1024, 1024]
# b: [1024]

device = "cuda" if torch.cuda.is_available() else "cpu"

x = torch.randn(512, 1024, device=device)
w = torch.randn(1024, 1024, device=device)
b = torch.randn(1024, device=device)

print("=" * 60)
print("Device:", device)
print("PyTorch:", torch.__version__)
print("=" * 60)


# ============================================================
# 2. Eager 模式
# ============================================================

print("\n[1] Eager Mode")

with torch.no_grad():
    eager_output = model(x, w, b)

print("Eager output shape:", eager_output.shape)


# ============================================================
# 3. Compile 模式
# ============================================================

print("\n[2] Compile Mode")

compiled_model = torch.compile(
    model,
    backend="inductor",
    fullgraph=True,
)

with torch.no_grad():
    # 第一次运行会触发编译
    compiled_output = compiled_model(x, w, b)

    # 再运行一次，执行已经编译好的代码
    compiled_output = compiled_model(x, w, b)

print("Compile output shape:", compiled_output.shape)


# ============================================================
# 4. 对比输出结果
# ============================================================

print("\n[3] Compare Outputs")

torch.testing.assert_close(
    eager_output,
    compiled_output,
    rtol=1e-3,
    atol=1e-3,
)

print("Eager and Compile outputs are close!")


# ============================================================
# 5. 查看 Dynamo 捕获的 FX Graph
# ============================================================

print("\n[4] Dynamo FX Graph")

explanation = torch._dynamo.explain(model)(x, w, b)

print("Graph count:", explanation.graph_count)
print("Graph breaks:", explanation.graph_break_count)
print("Op count:", explanation.op_count)

output_dir = Path("torch_compile_experiment")
output_dir.mkdir(exist_ok=True)

for idx, graph_module in enumerate(explanation.graphs):

    graph_file = output_dir / f"fx_graph_{idx}.txt"

    with open(graph_file, "w", encoding="utf-8") as f:
        f.write(str(graph_module.graph))

    print(f"\n--- FX Graph {idx} ---")
    print(graph_module.graph)

    # 输出更详细的表格
    print("\n--- FX Graph Tabular ---")
    graph_module.graph.print_tabular()


# ============================================================
# 6. 将 FX Graph 转换成 PNG 图片
#    需要安装 Python graphviz + 系统 Graphviz
# ============================================================

print("\n[5] FX Graph Visualization")

try:
    from graphviz import Digraph

    for idx, graph_module in enumerate(explanation.graphs):

        dot = Digraph(
            name=f"FXGraph{idx}",
            format="png",
        )

        dot.attr(rankdir="LR")
        dot.attr("node", shape="box")

        nodes = list(graph_module.graph.nodes)

        for node in nodes:
            label = (
                f"{node.name}\n"
                f"op={node.op}\n"
                f"target={node.target}"
            )

            dot.node(node.name, label=label)

        for node in nodes:
            for input_node in node.all_input_nodes:
                dot.edge(input_node.name, node.name)

        output_path = output_dir / f"fx_graph_{idx}"

        dot.render(
            filename=str(output_path),
            cleanup=True,
        )

        print(f"Graph saved: {output_path}.png")

except ImportError:
    print("Graphviz Python package not installed.")
    print("Install it to generate PNG graph.")


# ============================================================
# 7. 导出 ONNX，使用 Netron 查看
# ============================================================

print("\n[6] Export ONNX")

onnx_path = output_dir / "simple_model.onnx"

torch.onnx.export(
    model,
    (x, w, b),
    str(onnx_path),
    input_names=["x", "w", "b"],
    output_names=["output"],
    opset_version=17,
    dynamo=False,
)

print("ONNX saved:", onnx_path)


# ============================================================
# 8. 输出实验结果
# ============================================================

print("\n" + "=" * 60)
print("Experiment completed!")
print("Output directory:", output_dir.resolve())
print("=" * 60)
