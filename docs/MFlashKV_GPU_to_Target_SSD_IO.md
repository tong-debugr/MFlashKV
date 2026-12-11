# MFlashKV GPU 到 Target SSD 端到端 I/O 流程与源码深度解析

> **参考来源**：[MFlashKV-MiniMax.pdf](./MFlashKV-MiniMax.pdf)（§7 GPU-Driven Access Across Nodes，Figure 12）及本仓库 CUDA Initiator / Linux Kernel Target 源码。  
> **核心目标**：彻底打通 **推理 GPU → 本地 RNIC → 远端 RNIC → Target NVMe SSD → 推理 GPU HBM** 的全链路硬件事务、源码实现细节，并明确与常规 **SPDK NVMe-oF / NVMf Target Offload** 的本质区别。

---

## 一、架构定位：为什么抛弃常规 SPDK NVMe-oF / NVMf Target Offload？

在稀疏注意力推理（如 MFlashKV）或高并发小块（4 KiB）KV Offload 场景下，I/O 引擎必须同时满足三条硬约束：
1. **整批低尾延迟且无 CPU 瓶颈**：两端 CPU 均不能参与逐 I/O 处理（实测 4 KiB 随机读用主机 CPU 驱动，消耗 42 核仍远不如 GPU 直驱）。
2. **数据在途零 GPU 算力争抢**：SSD 读盘期间不能像 BaM 一样留 GPU 线程死等轮询，必须立即释放 SM 去算模型。
3. **100% 兼容 CUDA Graph 与异步 CPU 调度**：每层缺失块数动态变化，GPU 必须自己消费显存里的 miss list 发起 I/O，绝不能触发 `GPU → CPU` 同步。

### 1.1 架构对比图：常规 SPDK NVMe-oF vs MFlashKV

```mermaid
flowchart LR
    subgraph SPDK_PATH["路径 A: 常规软件 SPDK NVMe-oF (RDMA) — 双边协议 + 远端 CPU 中转"]
        direction LR
        S_INIT["推理节点 (CPU / GPU)"]
        S_CPU["Target SPDK Reactor CPU (100% 满载轮询)"]
        S_SSD["本地 NVMe SSD"]
        S_INIT -- "1. RDMA SEND (NVMe-oF Capsule)" --> S_CPU
        S_CPU -- "2. 解析协议 + 分配槽 + 重造 PCIe SQE + 敲门铃" --> S_SSD
        S_SSD -- "3. PCIe DMA 读盘 + 写 CQ (CPU 轮询)" --> S_CPU
        S_CPU -- "4. RDMA WRITE (4KiB) + RDMA SEND (Rsp)" --> S_INIT
    end

    subgraph MFLASH_PATH["路径 B: MFlashKV GPU-Driven Target — 纯单边 RDMA + 硬件 P2P (运行态 0 CPU)"]
        direction LR
        M_GPU["推理 GPU Warp (显存拼 64B PCIe SQE)"]
        M_RNIC["存储节点 RNIC (5 块有界 FastReg MR)"]
        M_BUF["Target SQ / CQ / Staging Buffer"]
        M_SSD["本地 NVMe SSD (中断已关死)"]
        M_GPU -- "1. 单边 RDMA Write (SQ) + 8B Read 保序" --> M_RNIC
        M_RNIC -- "PCIe DMA Write" --> M_BUF
        M_GPU -- "2. 4B 单边 RDMA Write [FENCE] (SQ-tail DB)" --> M_RNIC
        M_RNIC -- "3. PCIe P2P MMIO Write 直敲 BAR0 门铃" --> M_SSD
        M_SSD -- "4. 自主 DMA 取 SQE / 写 4KiB Staging / 写 CQE" --> M_BUF
        M_BUF -- "5. 推理 GPU 主动单边 RDMA Read 拉回 CQ + 数据" --> M_GPU
    end
```

### 1.2 三种方案核心维度深度对比

| 对比维度 | 常规软件 SPDK NVMe-oF (RDMA) | 网卡硬件 NVMf Target Offload (如 BlueField / ConnectX 卸载) | MFlashKV Target (`mflashkv_target.ko` + DOCA GPUNetIO) |
| :--- | :--- | :--- | :--- |
| **网络协议模型** | **双边消息 (Two-sided)**：`SEND` Capsule + `WRITE` + `SEND` 响应 | **双边消息 (Two-sided)**：网卡/DPU 硬件解析 NVMe-oF Capsule | **纯单边 RDMA (One-sided)**：直接跨网读写远端内存与 PCIe MMIO 寄存器 |
| **谁构造 NVMe SQE** | 客户端造 Capsule，**Target CPU 重新翻译构造本地 PCIe SQE** | 客户端造 Capsule，**远端网卡硬件翻译构造本地 PCIe SQE** | **推理 GPU Warp 直接在显存拼出原生 64B PCIe NVMe SQE** |
| **谁向 SSD 敲门铃** | Target SPDK Reactor CPU 核 | 远端网卡/DPU 硬件引擎 | **推理 GPU 发 4B RDMA Write → 远端 RNIC 经 PCIe P2P 直写 BAR0** |
| **谁处理 NVMe 完成** | Target SPDK CPU 轮询 CQ 并回推数据与响应 | 远端网卡硬件轮询并回传 | **推理 GPU `finish` Kernel 主动单边 RDMA Read 拉回 CQ 验签并更新 CQ 门铃** |
| **Target 端 CPU 占用** | 极高（4 KiB 随机小读极易打满数十个核） | 极低（卸载到专用 DPU/ASIC） | **绝对为 0%**（建连后 0 线程、0 中断、0 轮询） |
| **硬件门槛** | 通用 RDMA 网卡 | 强依赖特定网卡/DPU 专有 NVMf 卸载固件，队列数受限 | **只需标准 RoCEv2 单边 RDMA + PCIe P2P**（网卡无需懂 NVMe 协议） |
| **CUDA Graph 兼容性** | 发起端常在 Host CPU / GDS 库，每层需 GPU-CPU 同步，**打断 Graph** | 发起端同样难以在 GPU Graph 内按显存动态标量拆 `issue`/`finish` | **100% 兼容**：显存标量 `*count` 驱动，拆波异步执行，Graph 无损重放 |

> **一句话本质**：`mflashkv_target.ko` 不是传统“处理 I/O 的存储服务端”，而是**只负责在建连时把本地 SSD 的 SQ/CQ/Staging 与 BAR0 门铃寄存器焊死到网卡 RDMA 页表（`ib_mr`）里的内核桥接模块**；建连完成即退场，运行态全由 4 块硬件芯片直接对话。

---

## 二、Target 侧全景与源码深度解析

Target 端（存储节点）由 3 个轻量组件组成，核心代码不足 1,000 行：
* **内核模块 `mflashkv_target.ko`**（[mflashkv_target.c](../target/mflashkv_target.c)、[transport_verbs.h](../target/transport_verbs.h)、[dma_slots.h](../target/dma_slots.h)、[nvme_qos.h](../target/nvme_qos.h)）：接管最多 8 块离线 NVMe SSD（每盘最多 160 对独占队列，深度 `256 / 512 / 1024 / 2048`），暴露 `/dev/mflashkv_target` 控制接口。
* **控制工具 `target_ctl`**（[target_ctl.c](../target/target_ctl.c)）：一次性 CLI 工具，发 `ioctl` 完成 `prepare / connect / query / stop` 并读写 `target.bin` / `peer.bin`，执行完毕即退出。
* **HBM 托管进程 `target_hbm`**（[target_hbm.c](../target/target_hbm.c)）：仅在 `hbm=1` 模式使用，申请本机 GPU HBM 导出 `dma_buf_fd` 给内核，运行态仅 `sleep(1)` 持有显存所有权。

### 2.1 运行态“0 线程、0 中断、0 轮询”的源码铁证

1. **霸占控制器并校验序列号（防误劫系统盘）** — [mflashkv_target.c:236-288](../target/mflashkv_target.c#L236-L288)
   * 先确认原生 `nvme` 驱动已解绑（`if (t->ssd->driver) return -EBUSY`），通过 `pci_request_region(t->ssd, 0, ...)` 独占 BAR0。
   * 建一个极简的同步 Admin 队列（[admin_submit, L179-202](../target/mflashkv_target.c#L179-L202)），发 `Identify Controller` 核验硬盘硬件序列号与模块参数 `serials` 严格一致。
2. **双保险关死 SSD 中断（0 次中断）**
   * 控制器级全局屏蔽：[mflashkv_target.c:268](../target/mflashkv_target.c#L268) 执行 `writel(~0U, t->bar + NVME_REG_INTMS)`，向中断屏蔽寄存器写全 `1`。
   * 队列级关闭中断：[create_io_queues, L210](../target/mflashkv_target.c#L210) 建 CQ 时仅设 `NVME_QUEUE_PHYS_CONTIG`，刻意不置 `NVME_CQ_IRQ_ENABLED`。
   * **网卡侧同样 0 中断**：远端全发单边 RDMA Read/Write，由 Target 网卡硬件直接应答，不产生 Target 端 RDMA CQE。
3. **0 线程、0 轮询**
   * 模块中无任何 `kthread` 或 `workqueue`。建连日志明确声明（[transport_verbs.h:244](../target/transport_verbs.h#L244)）：`5 bounded MRs active; no request polling worker`。

### 2.2 Target 完整状态机与“防炸机三步停机”铁律

```mermaid
stateDiagram-v2
    [*] --> INITIALIZING : insmod mflashkv_target.ko
    INITIALIZING --> READY : nvme_start() 劫持SSD / 核验序列号 / 关中断 / 配WRR
    INITIALIZING --> RECOVERY_ONLY : 启动异常且无法排干DMA

    state READY {
        [*] --> NVME_READY
        NVME_READY --> HBM_BOUND : (HBM模式) ioctl SET_HBM 绑定 dma_buf_fd
        NVME_READY --> PREPARED : ioctl PREPARE (DRAM模式)
        HBM_BOUND --> PREPARED : ioctl PREPARE (create_io_queues + 准备5个MR)
        PREPARED --> CONNECTED : ioctl CONNECT (resolve_peer 解析MAC + REG_MR烧表)
        CONNECTED --> CONNECTED : 运行态 (0线程 / 0中断 / 0轮询)
        PREPARED --> FAULTED : 建连失败
        CONNECTED --> FAULTED : QP异步硬件错误 (qp_event)
    }

    READY --> STOPPING : ioctl STOP 或 target_hbm 退出触发 target_release
    state STOPPING {
        [*] --> Step1_NetStop : 1. transport_stop() 先毁QP并注销5个MR (切断远端写)
        Step1_NetStop --> Step2_SsdDrain : 2. CC=0 + pci_clear_master + 等PCIe在途事务排干
        Step2_SsdDrain --> Step3_FreeMem : 3. 确认排干后释放 DRAM / HBM / BAR0
    }
    STOPPING --> [*] : 安全回收完成
    STOPPING --> RECOVERY_ONLY : 排干失败 (宁可扣留内存不释放，绝不触发内核Panic!)
```

> **停机顺序铁律**（[target_stop, mflashkv_target.c:438-473](../target/mflashkv_target.c#L438-L473) & [transport_stop, transport_verbs.h:251-273](../target/transport_verbs.h#L251-L273)）：必须严格按 **断网（杀 QP/MR）→ 停盘排干（`CC=0` + `pci_clear_master` + `pci_wait_for_pending_transaction`）→ 放内存** 执行。任何一步失败，模块转入 `RECOVERY_ONLY` 扣住内存防止野指针 DMA 炸毁物理机。

### 2.3 核心机制：同一块内存的“双 DMA 视角”与 5 块有界 `ib_mr`

Target 端一个深度 2048 的 Staging Buffer 需要 `2048 × 4 KiB = 8 MiB`。为避免大块连续物理内存分配失败，DRAM 模式下将其切为 8 块不连续的 1 MiB Chunk（[mflashkv_target.c:328-336](../target/mflashkv_target.c#L328-L336)），HBM 模式下则可能对应分散的 GPU 物理页。同一块 Staging Buffer 同时暴露给 **SSD** 和 **RDMA 网卡** 两个设备，采用精妙的**双视角映射**：

```mermaid
flowchart LR
    subgraph REMOTE["远端推理节点"]
        GPU["推理 GPU (1 Warp / IoLink)"]
    end

    subgraph TARGET["存储节点 (运行态 CPU = 0%)"]
        RNIC["存储节点 RNIC (mlx5 HCA)"]

        subgraph MRS["5 块有界限 FastReg MR (烧录于网卡硬件页表 MTT)"]
            MR0["MR0: SQ (WRITE | READ)"]
            MR1["MR1: CQ (仅 READ)"]
            MR2["MR2: Data Staging (FastReg 将碎片拼成连续 IOVA)"]
            MR3["MR3: SQ-tail Doorbell (严格 4B MMIO)"]
            MR4["MR4: CQ-head Doorbell (严格 4B MMIO)"]
        end

        subgraph BUF["物理内存 (DRAM 1MiB 碎片 Chunk 或 GPU HBM dma-buf)"]
            SQ["NVMe SQ (物理连续 PC=1)"]
            CQ["NVMe CQ (物理连续 PC=1)"]
            STG["4 KiB Staging Slots (允许底层物理分散)"]
        end

        subgraph NVME["本地 NVMe SSD (INTMS=~0U, IEN=0)"]
            BAR0["PCIe BAR0 Doorbell 寄存器"]
            CTRL["SSD 控制器 + 硬件 WRR (读16 : 写1)"]
        end
    end

    GPU -- "单边 RDMA Read / Write" --> RNIC
    RNIC --> MR0 & MR1 & MR2 & MR3 & MR4

    MR0 -- "NIC 视角: 连续 IOVA" --> SQ
    MR1 -- "NIC 视角: 连续 IOVA" --> CQ
    MR2 -- "NIC 视角: data.addr + i*4096" --> STG
    MR3 -- "PCIe P2P MMIO Write" --> BAR0
    MR4 -- "PCIe P2P MMIO Write" --> BAR0

    BAR0 --> CTRL
    CTRL -- "SSD 视角: sq_dma / cq_dma" --> SQ & CQ
    CTRL -- "SSD 视角: 逐页查表 data_dma[i] 填 PRP1" --> STG
```

**5 块有界 RDMA MR 注册明细**（[transport_verbs.h:144-158](../target/transport_verbs.h#L144-L158)）：

| MR 索引 | `mflashkv_endpoint` 字段 | 映射目标 | 字节大小 | 远端访问权限 | 底层内核映射 API |
| :---: | :--- | :--- | :--- | :--- | :--- |
| `0` | `ep.sq` | NVMe SQ 环形队列 | `depth × 64 B` | `REMOTE_WRITE \| REMOTE_READ`（Read 供 8B 保序回读） | `ib_dma_map_single` / `prepare_hbm_mr` |
| `1` | `ep.cq` | NVMe CQ 环形队列 | `depth × 16 B` | `REMOTE_READ`（只读） | `ib_dma_map_single` / `prepare_hbm_mr` |
| `2` | `ep.data` | Staging Buffer | `depth × 4 KiB` | `REMOTE_READ \| REMOTE_WRITE` | `prepare_data_mr` (FastReg SGL) / `prepare_hbm_mr` |
| `3` | `ep.sqdb` | BAR0 SQ-tail 门铃 | **严格 4 B** | `REMOTE_WRITE`（越界硬件直接拒收） | `dma_map_resource(..., mmio=true)` |
| `4` | `ep.cqdb` | BAR0 CQ-head 门铃 | **严格 4 B** | `REMOTE_WRITE`（越界硬件直接拒收） | `dma_map_resource(..., mmio=true)` |

> **关键细节**：**远端 CPU 退出了逐 I/O 路径，但 4 KiB 数据依然会经过 Target 端缓冲区（Staging Buffer）**，且其容量仅取决于队列深度（深度 256 仅需 `1 MiB` 数据槽 + `20 KiB` SQ/CQ），与 PB 级 KV 历史总量无关。

### 2.4 DRAM Staging vs GPU HBM (`dma-buf`) Staging 模式与硬件 WRR QoS

```mermaid
flowchart LR
    subgraph MODE_A["模式 A: DRAM Staging (默认，适合纯存储节点)"]
        direction LR
        A_SSD["NVMe SSD"] -- "PCIe DMA Write" --> A_DRAM["Host Pinned DRAM Staging"]
        A_DRAM -- "PCIe DMA Read (经 CPU Root)" --> A_NIC["Target NIC"]
    end

    subgraph MODE_B["模式 B: HBM Staging (hbm=1，适合 8-GPU 节点兼作存储池)"]
        direction LR
        B_SSD["NVMe SSD"] -- "PCIe P2P DMA Write" --> B_HBM["本机 GPU HBM (dma-buf 钉死)"]
        B_HBM -- "PCIe P2P DMA Read (绕开 Host DRAM)" --> B_NIC["Target NIC"]
    end
```

* **HBM 模式安全绑定**（[target_hbm.c](../target/target_hbm.c) + [mflashkv_target.c:352-432, 521-539](../target/mflashkv_target.c#L352-L432)）：
  * `target_hbm` 用 `cuMemGetHandleForAddressRange(..., CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD)` 导出显存 fd 经 `ioctl(MFLASHKV_SET_HBM)` 交给内核；
  * 内核以 `.allow_peer2peer = true` 分别映射给 SSD（校验 SQ/CQ 连续）和 NIC（切片建 3 个 FastReg MR）；
  * 内核把 `t->hbm_owner` 绑定到文件句柄：一旦 `target_hbm` 异常退出，Linux 关闭 fd 自动触发 `target_release()` → **先强制 `target_stop()` 停网停盘，再放显存**，彻底杜绝野指针 DMA。
* **硬件级 WRR QoS（保读压写）**（[nvme_qos.h](../target/nvme_qos.h) & [mflashkv_target.c:289-303](../target/mflashkv_target.c#L289-L303)）：
  * 支持 `arbitration=wrr`，通过 NVMe 控制器原生 `CC.AMS = WRRU` 与 `Set Features(NVME_FEAT_ARBITRATION)` 设置 **High 读队列权重 = 16 : Low 写队列权重 = 1**，由 SSD 固件硬件仲裁确保异步写回绝不抢占关键路径读窗口。

---

## 三、Initiator（推理 GPU）侧全景与源码深度解析

### 3.1 初始化铺路：GPU 如何获得“直控本地网卡”的能力？

CUDA Kernel 之所以能完全绕开本地 CPU 发 RDMA，靠的是 [host.cc](../src/cuda/host.cc) 建连阶段完成的 3 步铺路：
1. **硬件校验**（[create_context, host.cc:449-515](../src/cuda/host.cc#L449-L515)）：要求 GPU $\ge$ Hopper (`SM90+`)、支持 `CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER`，并打开 QP 的 `OOO_RW`（乱序读提升多路径吞吐）。
2. **映射本地网卡控制面到 GPU 地址空间**（[configure_nic, host.cc:228-346](../src/cuda/host.cc#L228-L346) & [map_gpu, host.cc:147-178](../src/cuda/host.cc#L147-L178)）：
   * 通过 DOCA GPUNetIO 开启 `external_datapath_en = 1`；
   * 用 **`cudaHostRegister(..., cudaHostRegisterMapped | cudaHostRegisterIoMemory)`** 把本地 mlx5 网卡的 **NIC SQ、NIC CQ、DBREC、以及 8B UAR 门铃寄存器** 全部映射成 GPU 可直接读写的设备指针，从而支持 `GPU_SM_DB` 模式（GPU SM 直接写 WQE 并敲本地网卡门铃）。
3. **打通 GPUDirect RDMA 内存保序并组装 `DeviceLink`**（[prepare_link, host.cc:516-589](../src/cuda/host.cc#L516-L589) & [register_buffer, host.cc:390-421](../src/cuda/host.cc#L390-L421)）：
   * 对 `LocalStorage` 控制暂存区以及调用方注册的 KV Cache 显存统一设置 **`CU_POINTER_ATTRIBUTE_SYNC_MEMOPS = 1`**（确保 GPU 写显存对 NIC DMA 立即有序可见），向本地 NIC `ibv_reg_mr()` 获取 `lkey`。

```mermaid
flowchart TB
    subgraph DEVLINK["DeviceLink — 驻留在推理 GPU HBM 的单链路总控档案 (cuda_link.hpp)"]
        direction LR
        subgraph LOCAL["1. 本地控制暂存区 (LocalStorage + lkey)"]
            L1["nvme_sq_staging[depth] (64B 命令暂存)"]
            L2["nvme_cq_snapshot[depth] (16B CQE 快照)"]
            L3["sq_doorbell_value / cq_doorbell_value (各 4B)"]
        end
        subgraph REMOTE["2. 远端 Target 档案 (来自 target.bin)"]
            R1["RemoteNvme: nsid, qid, lba_bytes, depth, block_count"]
            R2["5 个远端 MR: sq, cq, data, sqdb, cqdb (addr + rkey)"]
            R3["data_dma[0..depth-1]: 远端 Staging 对 SSD 的物理 DMA 地址"]
        end
        subgraph NIC["3. 本地网卡直通句柄 (RdmaQueue)"]
            N1["doca_gpu_dev_verbs_qp: 映射后的 NIC SQ / CQ / UAR 门铃"]
            N2["ordering_scratch (8B 保序回读落地缓冲)"]
        end
        subgraph STATE["4. 实时运行状态机 (LinkStateDevice)"]
            S1["NvmeState: sq_tail, cq_head, cq_phase(初始=1), next_cid"]
            S2["NicState: sq_reclaim_index, sq_pending_blocks (WQEBB数)"]
            S3["SubmitState: 当前在途波次 {count, base_cid, op, deadline_ns}"]
            S4["fault: 链路独立熔断标志"]
        end
    end
```

### 3.2 线程模型、Warp 分工与波次（Wave）机制

* **输入结构**（[batch.hpp:25-40](../include/mflashkv/batch.hpp#L25-L40)）：应用层按目标 SSD 把缺失块分成 `n` 个 `IoBatch`，每个 `IoBatch` 含 1 个 `DeviceLink*`、请求数组 `items[]`（每项 24B：`{block_id, HBM address, lkey}`）、**显存标量指针 `uint32_t* count`**、以及 64B 对齐的 `IoStatus results[]`。
* **极克制的 GPU 资源占用**（[batch_kernels.cu:68-93](../src/cuda/batch_kernels.cu#L68-L93)）：
  * `issue<<<n, 32, 0, stream>>>(batches, op)`
  * `finish<Pipelined><<<n, 32, 0, stream>>>(batches)`
  * **1 条链路 = 1 个 CUDA Block = 1 个 Warp（32 线程）**：全体 32 线程并行拼装 64B SQE、并行填 SGL、并行验 CQE；0 号班长线程（`L.rank == 0`）串行推进指针、调 `ring()` 敲本地网卡门铃、收本地 NIC CQE，并用 `bcast()`（`__syncwarp + __shfl_sync`）同步内存屏障。
* **波次接力（Wave）**（[nvme.hpp:57-60](../include/mflashkv/nvme.hpp#L57-L60) & [batch_kernels.cu:12, 34-54](../src/cuda/batch_kernels.cu#L34-L54)）：
  * 每波最多发射 **`depth - 1`** 个请求（环形队列经典留空 1 格区分空/满）。
  * 当 `*count > depth - 1` 时，`issue` 先发**第 1 波**便立刻返回让 GPU 算模型；`finish` 收完第 1 波后在循环里自动调 `submit_wave()` 发并收完剩余波次。

### 3.3 端到端完整时序图（Figure 12 + 源码函数映射）

```mermaid
sequenceDiagram
    autonumber
    participant GPU as 推理 GPU (1 Warp / Link)
    participant LNIC as 本地 RNIC (DOCA)
    participant RNIC as 存储节点 RNIC
    participant MEM as Target SQ / CQ / Staging
    participant SSD as Target NVMe SSD

    Note over GPU,LNIC: Stage 1: issue Kernel — submit_wave() [batch.cuh:30]
    GPU->>GPU: 参数安检 + NIC WQEBB 容量预检
    GPU->>GPU: 32线程并行 nvme::fill_rw() 拼 64B SQE (PRP1 = data_dma[i])
    GPU->>LNIC: publish_nvme_sq() [rdma.cuh:160] 排 3 类 unsignaled WQE + ring()
    Note over GPU: issue 立刻退出！释放 GPU SM 全力计算第 ℓ-1 层

    LNIC->>RNIC: RDMA Write: 写 SQE 到远端 SQ (环形回绕时拆 2 笔)
    RNIC->>MEM: PCIe DMA Write 到 SQ 内存
    LNIC->>RNIC: 8B RDMA Read: 回读尾条 SQE (PCIe 读冲刷前序写)
    RNIC-->>LNIC: 返回 8B 到 ordering_scratch (确认 SQ 内存可见)
    Note over LNIC: 硬件 FENCE 解锁，发出 Doorbell Write
    LNIC->>RNIC: 4B RDMA Write [FENCE]: 写 SQ-tail Doorbell
    RNIC->>SSD: PCIe Peer-to-Peer MMIO Write 敲响 BAR0 门铃

    Note over MEM,SSD: 存储节点 CPU 全程 0 线程 / 0 中断 / 0 轮询
    SSD->>MEM: PCIe DMA Read 取走 64B SQE (硬件 WRR 读高优)
    SSD->>MEM: PCIe DMA Write 写入 4 KiB 页到 Staging[0..n-1]
    SSD->>MEM: PCIe DMA Write 写入 16B CQE 到 CQ (完成时点 1: 仅到达 Target)

    Note over GPU,LNIC: Stage 2: finish Kernel — finish_wave(Fused) [batch.cuh:190]
    GPU->>LNIC: 排合并链: RDMA Read(CQ) + [FENCE] 16-SGE Read(Staging) [SIGNAL]
    LNIC->>RNIC: RDMA Read 拉取远端 CQ 快照
    RNIC-->>LNIC: 返回 CQ 快照到 nvme_cq_snapshot
    LNIC->>RNIC: RDMA Read [FENCE] 从 Staging 连续读 64 KiB
    RNIC-->>GPU: SGL 硬件散射直写进 Planner 预留的零散 HBM 槽 (零拷贝!)
    LNIC-->>GPU: 返回全链唯一 1 个 NIC CQE (await_nic 一次性回收整链 WQE)
    GPU->>GPU: consume_cq() [batch.cuh:94]: Warp 位运算校验 Phase / CID / Status
    GPU->>LNIC: 4B RDMA Write (默认 unsignaled): 更新远端 CQ-head Doorbell
    LNIC->>RNIC: RDMA Write CQ-head Doorbell
    RNIC->>SSD: PCIe P2P Write 回收 CQ 槽位
    Note over GPU: finish 返回 (完成时点 2: 数据落入 HBM 且验签) — Attention ℓ 安全开算!
```

### 3.4 四大源码级核心细节

#### 细节 1：`publish_nvme_sq()` 的“三明治链式保序”（[rdma.cuh:160-174](../src/cuda/rdma.cuh#L160-L174)）
```mermaid
flowchart LR
    W1["WQE 1: RDMA Write (前段 SQE, unsignaled)"] --> W2["WQE 2: RDMA Write (回绕后段 SQE, 可选, unsignaled)"]
    W2 --> W3["WQE 3: 8B RDMA Read (读回尾条 SQE, 触发 PCIe 读冲刷前序写, unsignaled)"]
    W3 -- "本地 NIC 硬件自动等 WQE 3 完成返回" --> W4["WQE 4: 4B RDMA Write [FENCE] (写远端 SQ-tail Doorbell, unsignaled)"]
```
* **为什么必须夹 8B Read？** 远端 SQ 在主机内存/HBM（走普通内存写通道），Doorbell 在 SSD BAR0（走 PCIe P2P MMIO 通道）。若连发两笔 Write，Doorbell 可能抢先到达 SSD，导致 SSD 读到旧命令。
* **为什么快 3.4×（55.26 μs → 16.22 μs）？** 利用 **PCIe 读冲刷前序 Posted Write** 规则 + 网卡 **`MLX5_WQE_CTRL_FENCE`** 硬件栅栏，把全部 WQE 设为 `unsignaled` 一次塞进 NIC，GPU 填完即撤，保序与等待全由网卡硬件接力完成。
* **零开销 Staging 槽绑定**：因同链路每时刻仅 1 个 wave 在途，第 `i` 个请求的 `PRP1` 直接静态绑定 `data_dma[i]`（[batch.cuh:60](../src/cuda/batch.cuh#L60)），免去任何动态槽分配器；且 CID 按 `% 65535` 避开 NVMe 规范忌讳的 `0xFFFF`（[nvme.hpp:40-52](../include/mflashkv/nvme.hpp#L40-L52)）。

#### 细节 2：两个完成时点与 `Fused` 合并链 + 16-SGE 散射直写（[batch.cuh:190-248](../src/cuda/batch.cuh#L190-L248) & [rdma.cuh:91-131](../src/cuda/rdma.cuh#L91-L131)）
* **严格区分两个完成时点**：
  * **时点 1（Target 完成）**：SSD 写完 4 KiB 到 Staging 并写出 CQE → 数据**仅到达存储节点**；
  * **时点 2（推理可用）**：`finish` 完成 CQE 验签且 4 KiB 页落入目的 HBM 槽 → Attention 才能安全读。
* **`ReadPolicy::Fused`（默认快路径）**：因隔了整整第 $\ell-1$ 层，99% 情况下 SSD 已完成。`finish_wave` 一次性排 `RDMA Read(CQ)` + **`[FENCE]` `RDMA Read(Staging)`**，只需 **1 个网络 RTT** 即可拿回 CQ 和数据！
  * **正确性证明**：SSD 保证“先写数据再写 CQE” + NIC `FENCE` 保证“先读 CQ 再读 Staging” → 只要 CQ 验签有效，紧随其后拉回的页在数学上 100% 是最新有效数据！若极个别慢盘未完，下一轮循环用 `__ballot_sync` + `__ffs`/`__clz` 精准收缩 `[begin, end)` 仅重读未完成区间。
  * **16-SGE 硬件散射（`prepare_sgl`）**：每 16 个连续远端 Staging 槽合为 **1 个 WQE**（`kReadSge = 16`），本地带 16 个各自独立的 `{HBM address, 4096, lkey}`，由本地网卡直接散射 DMA 进 16 个零散 HBM 缓存槽，**零显存拷贝**；且**仅尾条 WQE 置 `signal = true`**，靠 RC QP 按序特性 1 个 NIC CQE 回收整个 `issue + finish` 的全部 WQE！
* **`ReadPolicy::Pipelined`（保守路径）**：先只读 CQ，确认哪些槽已就绪后再调 `fetch_ready()`（[batch.cuh:148-185](../src/cuda/batch.cuh#L148-L185)）分窗拉页，适合 `issue` 与 `finish` 间隔极短的场景。

#### 细节 3：`consume_cq()` Warp 硬件位运算秒验 32 条 CQE（[batch.cuh:94-140](../src/cuda/batch.cuh#L94-L140)）

每个 16B NVMe CQE 的后 8 字节由 Warp 32 线程各做一次 64-bit `volatile` 读取，精确位域如下：

| 位区间 (后 8 字节) | 宽度 | 字段 | 校验逻辑 |
| :--- | :---: | :--- | :--- |
| `bit [15:0]` | 16 bit | `sq_head` | 必须 `< depth` |
| `bit [31:16]` | 16 bit | `sq_id` | 必须 `== remote.nvme.qid` |
| `bit [47:32]` | 16 bit | `cid` | 通过 `cid_slot(cid, base_cid)` 映射回请求下标 `i`（支持 SSD 乱序完成），并用共享内存位图 `atomicOr(&seen[i/32], bit)` 防重放 |
| `bit [48]` | 1 bit | **`Phase Tag (P)`** | 必须 `== (phase ^ (head + pos >= depth))`（自动处理环形 CQ 回绕后的奇偶圈翻转！） |
| `bit [63:49]` | 15 bit | `status` 错误码 | `status >> 1` 非零则记录 `NvmeError` 及 `(sct, sc)` |

32 线程用 `live = __ballot_sync(mask, valid)` + `prefix = ~live ? __ffs(~live) - 1 : 32u` **一条硬件指令算出连续有效前缀长度**；收尾写 `CQ-head Doorbell` 在 NIC SQ 尚有余量时同样设为 `unsignaled`（`ack = false`），不等回包直接交棒给 Attention！

#### 细节 4：异步写回与故障熔断
* **写回完全复用同一条链**（[batch.cuh:51-54, 59](../src/cuda/batch.cuh#L51-L54)）：仅在 `publish_nvme_sq` 前先把 4 KiB 页 RDMA Write 到远端 Staging（连续 HBM 合并 1 笔大 Write，零散则走 SGL），后面的 `Write SQ + 8B Readback + Fenced Doorbell` 顺手连数据可见性也一起保序！写命令自动置 **`FUA` (`1 << 14`)** 确保真落盘，并走低优 WRR 队列。
* **超时与单链熔断**：用 GPU 硬件全局纳秒时钟 `%globaltimer` 判超时；任何 NIC 错误、非法 CQE 或超时仅置位本链 `q->state.fault = 1`，绝不污染其他 SSD 链路或已完成的波次。

---

## 四、为什么 100% 兼容 CUDA Graph 与异步 CPU 调度？（对标 vLLM 关键点）

```mermaid
flowchart TB
    subgraph CPU_IO["传统 CPU 发起 I/O (如常规 vLLM OffloadingConnector / SPDK Initiator)"]
        direction LR
        C1["GPU 跑完 Indexer + Planner"] --> C2["强制 cudaMemcpyDtoH (把动态 miss list 同步给 CPU)"]
        C2 --> C3["CPU 发起 I/O (CUDA Graph 被切碎成 68 次 Launch!)"]
        C3 --> C4["CPU 被拉回每层关键路径 (异步超前调度崩溃!)"]
    end

    subgraph GPU_IO["MFlashKV GPU 自主 I/O (CUDA Graph + Async Scheduler 完美保活)"]
        direction LR
        G1["GPU Planner 把 items[] 和标量 *count 写进固定显存地址"] --> G2["Graph Replay: issue Kernel 自己读显存 *count 发起 RDMA"]
        G2 --> G3["GPU 全力计算第 ℓ-1 层 (同时 CPU 超前异步调度 Step t+1!)"]
        G3 --> G4["Graph Replay: finish Kernel 收割数据 → Attention ℓ"]
    end
```

* 核心秘诀就藏在 [batch.hpp:30-34](../include/mflashkv/batch.hpp#L30-L34) 的 `RequestView` 中：**`count` 是一个驻留在 GPU 显存里的指针（`const uint32_t* count`），而不是由 Host 传入的 Kernel 启动参数！**
* 如 [examples/cuda/read.cc:14-17](../examples/cuda/read.cc#L14-L17) 所示，每步某块盘哪怕 miss 数量从 `0`（自动空转跳过）动态跳到 `500`，**CUDA Graph 的启动参数、网格尺寸、显存指针纹丝不动，直接无脑 Replay**，Host CPU 全程无需知道任何一层的 I/O！

---

## 五、源码调用栈全景速查图

```mermaid
flowchart TB
    subgraph INIT_PHASE["初始化阶段 (两端 CPU 仅执行一次)"]
        direction LR
        subgraph T_INIT["Target 端 (target/)"]
            TI1["target_init() → nvme_start() [mflashkv_target.c:221]"]
            TI2["(可选) target_hbm → set_hbm() [mflashkv_target.c:387]"]
            TI3["target_ctl prepare → create_io_queues() + transport_prepare() [transport_verbs.h:115]"]
            TI4["target_ctl connect → transport_connect() 烧录 5 个 MR [transport_verbs.h:203]"]
            TI1 --> TI2 --> TI3 --> TI4
        end
        subgraph G_INIT["GPU Initiator 端 (src/cuda/)"]
            GI1["create_context() [host.cc:449]"]
            GI2["prepare_link() → configure_nic() + map_gpu() 映射本地 NIC [host.cc:228,516]"]
            GI3["register_buffer() 注册 KV HBM 拿 lkey [host.cc:390]"]
            GI1 --> GI2 --> GI3
        end
        TI3 -. "导出 target.bin" .-> GI2
        GI2 -. "回传 peer.bin" .-> TI4
    end

    subgraph RUN_PHASE["运行态数据面 (100% GPU + 网卡 + SSD 硬件执行，两端 CPU 均为 0%)"]
        direction TB
        R1["submit_batches() → issue<<<n, 32>>> [batch_kernels.cu:7]"]
        R2["submit_wave() 拼 64B SQE + (写时传数据) [batch.cuh:30]"]
        R3["publish_nvme_sq() 排 Write SQ + 8B Read + Fenced Doorbell [rdma.cuh:160]"]
        R4["GPU 计算第 ℓ-1 层 │ 远端 SSD 自主 DMA 写 Staging + 写 CQE"]
        R5["finish_batches() → finish<<<n, 32>>> [batch_kernels.cu:24]"]
        R6["finish_wave() 排 CQ Read + Fenced 16-SGE Staging Read [batch.cuh:190]"]
        R7["await_nic() + consume_cq() Warp 校验 + 写 CQ Doorbell [batch.cuh:82,94]"]
        R1 --> R2 --> R3 --> R4 --> R5 --> R6 --> R7
        R7 -. "若 count > depth-1，循环下一波" .-> R2
    end

    INIT_PHASE --> RUN_PHASE
```

### 关键源码文件速查索引
* **调用示例（含 CUDA Graph 录制）**：[examples/cuda/read.cc](../examples/cuda/read.cc)、[examples/cuda/common.hpp](../examples/cuda/common.hpp)
* **公共描述符与 NVMe 协议布局**：[include/mflashkv/batch.hpp](../include/mflashkv/batch.hpp)、[include/mflashkv/nvme.hpp](../include/mflashkv/nvme.hpp)、[include/mflashkv/cuda_link.hpp](../include/mflashkv/cuda_link.hpp)、[include/mflashkv/target_uapi.h](../include/mflashkv/target_uapi.h)
* **CUDA Initiator 核心实现**：[src/cuda/host.cc](../src/cuda/host.cc)、[src/cuda/batch_kernels.cu](../src/cuda/batch_kernels.cu)、[src/cuda/batch.cuh](../src/cuda/batch.cuh)、[src/cuda/rdma.cuh](../src/cuda/rdma.cuh)
* **Linux Kernel Target 核心实现**：[target/mflashkv_target.c](../target/mflashkv_target.c)、[target/transport_verbs.h](../target/transport_verbs.h)、[target/dma_slots.h](../target/dma_slots.h)、[target/nvme_qos.h](../target/nvme_qos.h)、[target/target_hbm.c](../target/target_hbm.c)、[target/target_ctl.c](../target/target_ctl.c)
