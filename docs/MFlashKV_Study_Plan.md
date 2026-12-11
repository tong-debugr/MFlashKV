# MFlashKV 论文与源码精读计划（vLLM & KVCache Target Offload 方向）

> **目标论文**：*MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving*（MiniMax，[MFlashKV-MiniMax.pdf](./MFlashKV-MiniMax.pdf)）  
> **研究视角**：面向 `vLLM` 推理引擎与 `KVCache Target Offload`（远端分离式存储卸载），采用 **“论文 + MFlashKV 源码 + 本地 vLLM 源码”三线合一** 的精读策略，重系统架构与存储通路，模型训练细节放第二轮。

---

## 一、核心总问题与两条学习主线

### 1. 贯穿全程的终极问题
> **当推理引擎知道缺哪些 KV 之后：谁负责分配并保护在途的 HBM 槽位？谁把 4 KiB 块从远端 SSD 搬进正确槽位（且不打断 CUDA Graph 和异步 CPU 调度）？Attention 又凭什么确认数据已真正落地 HBM 可以读取？**

### 2. 两条主线
1. **主线 A（推理引擎侧：KV 块生命周期）**：对标 vLLM 的 `Scheduler`、`BlockManager`、`KVConnector`、`Worker`，严格区分 **请求级卸载** 与 **逐层稀疏 Decode** 两种读取模式。
2. **主线 B（存储 Target 侧：一次 4 KiB 远程读写全路径）**：以论文 **Figure 12** 为轴，结合本仓库 CUDA Initiator 与 Linux Kernel Target 源码，直接对照 **SPDK Target**，厘清“构造命令、提交命令、数据中转、完成确认”四件事的归属。

---

## 二、四阶段精读路线总览

| 阶段 | 阅读范围（论文 + 源码） | 精力占比 | 核心关注点 | 读完必须能回答的问题 |
| :--- | :--- | :---: | :--- | :--- |
| **阶段 1**<br>建模与边界 | **§2 → §3 → §4**<br>+ **§5.1–5.3 速览** | 20% | • 分清三对象：Indexer 扫的 / Attention 读的 / SSD 存的<br>• §3 的 I/O 与 Indexer 实测瓶颈（Profiling 方法）<br>• §4.2 逐层时间预算公式<br>• §5.1–5.3 **只抓 3 条模型契约**（提前 1.5 层给最终块号；索引压缩 14.2× 常驻 HBM；无二次修正读） | 1. 模型哪一层给出最终块号？目标层何时消费？<br>2. 留给缓存规划和远端 I/O 的窗口有多长？<br>3. 哪些设计能直接迁进黑盒 vLLM，哪些强依赖改模型？ |
| **阶段 2**<br>存储与缓存深挖<br>**（重中之重）** | **§5.4 → §6 → §7**<br>+ **MFlashKV 本地源码**<br>（`DESIGN.md`、`read.cc`、`batch.cuh`、`mflashkv_target.c`） | **45%** | • **§5.4**：16-token 块如何严格对齐 1 个 4 KiB SSD 页<br>• **§6**：Global Exact-LRU vs Per-layer 分区、无 per-slot pin 的防驱逐保护、Ring of 3 Block Tables、Prefill Tail Warm-up<br>• **§7 + 源码**：**Figure 12 全链路**、GPU 单边 RDMA 写 SQ/敲 Doorbell、`submit_batches`/`finish_batches` 拆波、**CUDA Graph 与异步 CPU 调度兼容** | 1. 一个逻辑 KV 块如何映射到 SSD LBA 和目的 HBM 槽？<br>2. 一层选中很多块，去重+缓存后实际发出多少次 SSD 读？<br>3. 对比 SPDK Target，远端 CPU 如何退出逐 I/O 路径，但数据为何仍经过 Target staging buffer？<br>4. “SSD 写 CQE”与“数据到达 HBM”两个完成时点之间差了什么？ |
| **阶段 3**<br>vLLM 源码对照 | **本地 vLLM 源码**<br>（`offloading_connector.py` 及 Scheduler / Worker 链路） | 20% | • 追踪 Scheduler 如何确定可复用 KV、分配块并产出 Connector 元数据<br>• 追踪 Worker 如何调用 `start_load_kv()` / `wait_for_layer_load()` 并回报完成<br>• 对照 MFlashKV，定位当前 vLLM 在 CUDA Graph、异步调度、在途块保护上的缺口 | 1. 哪些元数据在请求调度时就有，哪些要等模型运行到某一层才出现？<br>2. 传输在途时，谁负责保护目的 HBM 块不被驱逐？<br>3. 请求级卸载与逐层稀疏卸载如何共享底层 Target 远端读能力？ |
| **阶段 4**<br>收益归因与硬件视野 | **§8.2, §8.3, §8.5**<br>+ **§9 Discussion** | 15% | • §8.2：对比 HiCache / MFlashKV-DRAM (HiSparse) / Janus，重点看**分离式 SSD 池释放 DP 负载均衡**的洞察<br>• §8.3：Cache Quota 消融与为何 Per-layer LRU 在低配额下不可行<br>• §8.5：批量摊薄、拆分 `issue`/`finish`、链式提交微基准<br>• §9：为何 HBM–SSD 可省 DRAM（PCIe 墙）+ NIC-attached SSDs 拓扑 | 1. 性能收益分别有多少来自“少读块（§6）”、“提前发读（§5）”、“去两端 CPU 协调（§7）”？<br>2. 这些改进最终把 Attention 等待（Read Stall）压低了多少？<br>3. 为什么单机 DRAM 缓存反而拖慢了多节点集群吞吐？ |

> **第一轮明确跳过 / 延后内容**：
> - **§5.5**（两阶段继续训练与 KL 蒸馏）和 **§8.4**（模型质量与 SFT 评估）：放到第二轮按需阅读。
> - **§10 Related Work**：当作文献索引表使用，重点关注 `HiCache`、`HiSparse`、`ECHO`、`LMCache`、`Mooncake`、`Strata`、`FlatCake`、`Tutti`、`Janus`、`SolidAttention`、`GNoF`、`CoPilotIO`。

---

## 三、随身对照卡

### 对照卡 1：Target Offload 四步拆解（读 §6–§7 与 Figure 12 用）

沿着一次 **4 KiB KV 缺失读** 将缓存规划与远端 Target 通路串联起来，并与熟悉的 **SPDK Target** 对照职责归属：

1. **谁决定读什么**
   - `Indexer` 给出目标层要用的逻辑块 ID；`Cache Planner` 查 HBM Exact-LRU，对缺失块确定 SSD LBA 位置并预留目的 HBM 槽位。
   - **移交边界**：到 I/O 引擎接手时，**读哪里（LBA）** 和 **写到哪里（目的 HBM 槽）** 已经完全明确。
2. **谁向 SSD 提交命令（对照 SPDK Target）**
   - **初始化阶段**：Target 端内核模块 `mflashkv_target.ko`（`create_io_queues()`）接管 NVMe 控制器，建立 NVMe SQ/CQ，并将 SQ、CQ、Staging Buffer 以及 SQ-tail / CQ-head Doorbell 注册导出为 5 块 RDMA 区域。
   - **运行时阶段**：推理 GPU 通过单边 RDMA 直接写远端 SQ，再经 fenced RDMA Write 更新 SQ-tail Doorbell（PCIe P2P 寄存器写），SSD 控制器自主取走并执行命令。
   - **对照视角**：梳理“构造 NVMe 命令、提交命令、处理完成”三件事在 MFlashKV 与 SPDK Target 中分别由谁承担。
3. **数据实际经过哪里**
   - SSD 将 4 KiB 页 DMA 写入存储节点的 **staging slot**（Host 固定内存或存储节点 GPU HBM）。
   - 推理端再通过 RDMA 将数据从 staging slot 拉回预留的 HBM 槽位。
   - **关键细节**：**远端 CPU 退出了逐 I/O 路径，但数据仍会经过 Target 端缓冲区**。
4. **什么时候才算可用**
   - **完成时点 1**：SSD 写出 NVMe CQE → 仅代表数据已到达 Target 端 staging slot。
   - **完成时点 2**：推理端 `finish` 校验 CQE 状态，并通过 fenced RDMA Read 确认 4 KiB 页已落入目的 HBM 槽位，且整批最慢块全部就绪 → Attention 才能安全消费。
   - **评估重点**：这两个完成时点之间的时间差，是评估 Target offload 尾延迟时最值得单独测量的区间。

---

### 对照卡 2：vLLM 两种 KV 读取场景边界对比

| 维度 | 场景 1：请求级 KV 卸载<br>（请求恢复 / 前缀复用 / P-D 交接） | 场景 2：逐层稀疏 Decode 卸载<br>（MFlashKV 模式） |
| :--- | :--- | :--- |
| **读哪些块由谁决定** | `Scheduler` + `KVConnector` 根据请求已有 KV、外部命中及本地块分配在执行前确定传输范围 | 模型在当前 decode step 内为目标层动态选出 Top-$k$，`Planner` 现场筛出 HBM 缺失块 |
| **本地 vLLM 切入点** | `OffloadingConnector.start_load_kv()` 按 Connector 元数据启动传输（当前实现中 `wait_for_layer_load()` 为空函数） | 需追踪模型在哪里产出 Top-$k$、Attention 在哪里消费块，以及如何把设备端 I/O 封进 CUDA Graph |
| **隐藏 I/O 的窗口** | 请求调度到 Prefill/执行前，或跨层流水线加载 | 受限于模型前瞻深度（MFlashKV 通过 2-layer lookahead 留出第 $\ell-1$ 层计算窗口） |
| **核心观测指标** | 请求等待 KV 耗时、恢复/交接延迟、**TTFT** | 每层缺失块数、整批最后一个块到达时间、Attention Read Stall、**TPOT** |

> **接入启示**：两种场景可以**共享底层远端读能力**（Target 端 4 KiB 块读），但**给出块号的时点**和**用于隐藏 I/O 的窗口**完全不同，决定了上层控制面（Scheduler/Connector vs GPU-native Planner）的架构差异。

---

## 四、关键论文与源码索引

### 1. 论文与设计文档
- 论文全文：[docs/MFlashKV-MiniMax.pdf](./MFlashKV-MiniMax.pdf)
- 传输层设计说明：[DESIGN.md](../DESIGN.md)
- IoLink API 与所有权规范：[API_IOLINK.md](../API_IOLINK.md)
- Target 配置说明：[target/README.md](../target/README.md)

### 2. MFlashKV 核心源码（结合阶段 2 精读）
- **CUDA 读示例（入口，`submit_batches` / `finish_batches` 拆分）**：[examples/cuda/read.cc](../examples/cuda/read.cc)（line 15 起）
- **GPU 提交与完成逻辑（`submit_wave` 等）**：[src/cuda/batch.cuh](../src/cuda/batch.cuh)（line 30 起）
- **CUDA 侧 RDMA 与 Kernel 实现**：[src/cuda/batch_kernels.cu](../src/cuda/batch_kernels.cu)、[src/cuda/rdma.cuh](../src/cuda/rdma.cuh)
- **Linux Kernel Target 建队列（`create_io_queues`）**：[target/mflashkv_target.c](../target/mflashkv_target.c)（line 203 起）
- **Target DMA Slot 与 Verbs 传输**：[target/dma_slots.h](../target/dma_slots.h)、[target/transport_verbs.h](../target/transport_verbs.h)

### 3. 本地 vLLM 源码对照（结合阶段 3 精读）
- 本地 OffloadingConnector：`D:/project/vllm-main/vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py`（line 120 起）
- vLLM 官方 KVConnector v1 接口说明：`https://docs.vllm.ai/en/stable/api/vllm/distributed/kv_transfer/kv_connector/v1/base/`

---

## 五、精读进度追踪

- [x] **Abstract & §1 Introduction**（P1–P5）：明确多轮 Agent KV 痛点、DRAM 上限、黑盒 SSD 三大挑战与 MFlashKV 四大协同组件。
- [x] **阶段 1.1：§2 Foundation of Sparse Attention**（P5–P7）——带着 3 个问题读：Indexer 扫什么、Attention 读什么、逻辑块如何变 4 KiB SSD 读。
- [x] **阶段 1.2：§3 Motivation**（P7–P10）——吃透 Observation 1–3 与 Profiling 数据。
- [x] **阶段 1.3：§4 Overview & §5.1–5.3 速览**（P10–P14）——掌握 PD 生命周期、§4.2 时间预算公式与模型 3 条契约。
- [x] **阶段 2.1：§5.4 页对齐布局 & §6 Cache Planner**（P14–P18）——吃透 4 KiB 对齐、Global Exact-LRU、无 pin 防驱逐、Prefill 预热。
- [x] **阶段 2.2：§7 GPU-Driven Cross-Node I/O + MFlashKV 源码实战**（P19–P21）——精读 Figure 12、CUDA Graph 兼容，并对照 `read.cc` / `batch.cuh` / `mflashkv_target.c`。
- [ ] **阶段 3：对照本地 vLLM 源码**——追踪 `Scheduler` / `OffloadingConnector` / `Worker` 边界与改造切入点。
- [ ] **阶段 4：§8.2, §8.3, §8.5 评估消融 & §9 Discussion**（P21–P30）——完成性能归因分析与硬件拓扑认知。
