---
title: Execution Backends
aliases:
  - ORT and Native Backends
  - Backend Selection
tags:
  - execution
  - onnx-runtime
  - nxrt
  - architecture
status: maintained
lang: zh-CN
created: 2026-08-17
updated: 2026-12-19
---

# Execution Backends

> [!summary] 回答的问题
> 原生 nxrt 和 ONNX Runtime 有什么区别？选了后端以后，怎样选择设备？

## 三个容易混淆的概念

| 概念 | 含义 |
|---|---|
| 生成引擎 | 处理 prompt、调度、采样以及对话状态 |
| 执行后端 | 决定由原生 nxrt 还是 ONNX Runtime 来执行模型 |
| 执行提供方（execution provider，EP） | 为 CPU、GPU 或其他设备提供可执行的内核，并声明能执行哪些图节点或分区 |

“原生 CUDA”和“ORT CUDA”都可以用 NVIDIA GPU，但前者的图由 nxrt 执行，
后者由 ONNX Runtime 执行。比较这两条路径时，要同时说清后端和 EP。

## ORT 后端

在 ORT 差分测试中，`nxrt-ort` 把图执行交给 ONNX Runtime。生成引擎仍负责
token 循环和采样。这个后端适合使用已有的 ORT provider，也常用于和原生执行比较结果。
运行时与相应 provider 需要单独安装，见 [CLI 使用说明](../../crates/nxrt-cli/README.md)。

## 原生 nxrt 后端

CLI 默认使用原生后端，典型本地配置从 CPU 开始：

```text
模型 → 加载、形状推断与图优化
     → Session 选择 EP、组织分区和传输
     → Executor 编译并运行选定的图
     → EP 提供设备内核
```

这条路径可以直接控制图优化、设备放置、缓冲区和 CUDA 图回放等机制。实际速度取决于
模型形状、内核覆盖、硬件和内存策略；使用同一块 GPU 也不意味着两条路径的执行计划相同。

## Execution provider

CPU、CUDA 和 QNN 是工作区内的原生 EP；Drift、Linux AMD GPU 和 Apple Neural
Engine（ANE）也有可由原生 Session 加载的动态插件。不同插件能否通过 ORT 的插件
接口接入、以及能用到哪些功能，取决于各自的 ABI 和设备能力。

EP 负责能力判断、内核编译和设备工作提交。原生 Session 可以按指定的 EP 顺序挑选
执行方，也能在配置了异构放置时为不同分区选择不同 EP。调用方可以在构建会话时提供
放置约束和已标定的成本模型。比如，一个加速器能运行矩阵乘但不能运行某个形状算子；
如果配置允许混合放置，Session 可以把剩余工作交给 CPU，并安排跨分区的数据传输。

### 在 Linux 上使用 AMD GPU

原生 Session 可以加载 AMD GPU 插件，并在严格设备模式下执行受支持的图，不回退到 CPU。
在 `gfx942` 上，可以另行启用针对带掩码的 Flash Attention 的 HIP Graph 路径。它要求
掩码转换和使用 FP16 KV 缓存的注意力能交给同一个封闭分区，不支持该分区时直接报错。

调用级模式每次执行时录图，不跨调用复用。另有显式启用的保留回放路径：对符合条件的
聚合分区，可在解码步之间复用 HIP Graph，KV 留在设备端，确认完成后才返回主机
输出。两种路径都不捕获整个模型，普通 ROCm 设备选择的默认行为不变。参见
[AMD GPU 插件加载和 HIP Graph 配置](../../docs/architecture/EP_PLUGIN_ABI.md#runtime-discovery-for-the-amd-gpu-plugin)。

### 在 Apple Silicon 上使用 ANE

ANE 是独立于 Drift Metal 的设备后端，需要显式启用。ANE 插件接收静态形状的
FP16 张量，只接手它能完整编译的分区；调用方通过 Host 张量传入输入并取得输出。
如果应用需要保留 FP32 输入和输出，可显式使用进程内编译入口。该入口仍在 ANE 上
以 FP16 计算，不能用端口类型判断计算精度；分类等任务应使用代表性输入核对结果。

要在同一应用中组合 ANE 与 Drift，可按实际负载校准分区，再由 Apple 放置层配置
执行方案；加载 ANE 插件本身不会自动启用这套方案。参见
[ANE 构建与验证](../../crates/nxrt-ep-ane/README.md)和
[Apple 混合放置](../../crates/nxrt-apple-placement/README.md)。

## 后端/设备选择

先选择图执行后端，再为它选择可用的设备和 provider。使用原生 CUDA 需要相应的
构建 feature、兼容硬件和运行库；使用动态插件需要匹配的插件库。会话在加载时绑定
执行策略，更换后端或 EP 要重新加载会话。要确认模型确实跑在目标设备上，可以查看
实际分区和回退报告，而不是只看启动参数。

## 正确地比较性能

比较原生与 ORT 时，先固定模型产物、精度、设备、批大小和上下文长度，再报告图回放、
线程和内存策略。这样读者才能判断差异来自哪里。

从这里开始:

- [`docs/benchmarks/README.md`](../../docs/benchmarks/README.md)
- [原生 CUDA 与 ORT CUDA 的构建选择](../../docs/architecture/build-features.md)
- [`docs/execution/CUDA_EP_STATUS.md`](../../docs/execution/CUDA_EP_STATUS.md)
- [`docs/execution/EP_CONFORMANCE.md`](../../docs/execution/EP_CONFORMANCE.md)

## 相关笔记

- [[execution/Drift Execution Provider]]
- [[execution/QNN Execution Provider and Heterogeneous NPU Placement]]
- [[execution/Plugin Execution Providers]]
- [[architecture/Crate Architecture]]
- [[architecture/Inference Request Lifecycle]]
- [[memory/Memory Management for Beginners]]
