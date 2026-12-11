# MFlashKV 源码精读：GPU 怎样从远端 SSD 读回一页 KV

一次 4 KiB 远端 READ 分两段搬运。**SSD 先把 KV 写到存储节点的 staging 页，推理 GPU 再驱动网卡把这一页拉进自己的 HBM。** SSD 发布 NVMe 完成项时，第一段刚结束。直到 GPU 确认本次磁盘读成功、网络搬运完成，并满足消费层的执行依赖，Attention 才能使用这页 KV。

本文对应论文 §7（第 19–21 页），按仓库版本 `d9abc9d` 的 **CUDA + RoCEv2、Target DRAM staging、默认 Fused 读取**展开。函数行为来自源码，下面的块号与队列状态用于演算。论文的模型执行图在提交和收取之间安排一层计算；仓库的独立示例验证单页读，消费者是把结果写入文件的程序。[论文 Figure 12，第 20 页](MFlashKV-MiniMax.pdf#page=20) · [CUDA 读示例](../examples/cuda/read.cc#L13)

## 1. 固定一笔读：块 42 → HBM 槽位 s0

第 ℓ 层 Attention 选中历史块 `X`。Cache Planner 已经完成去重和缓存查找，确定 `X` 在远端 SSD 上，并为它预留推理 GPU 的 HBM 槽位 `s0`。在论文的 KV 布局里，一层的 16 个 token 共占 `16 × 256 B = 4096 B`。下层 I/O 引擎接手时，源块和目的槽位都已确定。

| 本例参数 | 取值 | 在代码中的含义 |
|---|---:|---|
| 链路起始块 / 请求块号 | 0 / 42 | `first_block` 和 `block_id` 都以 4 KiB 为单位 |
| SSD 逻辑扇区 | 512 B | 一页占 8 个 LBA，范围是 336–343 |
| NVMe 队列 | 新队列，QID 1，深度 256 | 初始 `sq_tail=0`、`cq_head=0`、`cq_phase=1`、`next_cid=0` |
| 本批请求 | 1 个 | 使用该批的 staging 槽 0，结果写入 `results[0]` |
| 推理端目的页 | `s0` | 已向本地网卡注册的 4 KiB GPU 内存 |

`block_id=42` 标识磁盘上的内容，`CID=0` 标识这笔命令，`staging[0]` 是本批临时占用的传输位置，`s0` 则由缓存规划器分配。它们分别服务于寻址、匹配完成、暂存和模型消费。[请求描述符](../include/mflashkv/batch.hpp#L25) · [队列初始状态](../include/mflashkv/cuda_link.hpp#L85)

## 2. 读之前：两端怎样准备执行环境？

### 2.1 Target CPU 建立物理 NVMe 队列

`target_init()` 调用 `nvme_start()` 初始化指定控制器，读取命名空间的 LBA 大小，为各个 QID 分配资源。DRAM 路径用 `dma_alloc_coherent()` 分配供 SSD 访问的队列和 staging。深度为 256 时，每条队列使用 **16 KiB SQ**（256 × 64 B）、**4 KiB CQ**（256 × 16 B）以及 **1 MiB 数据槽**（256 × 4 KiB）。容量由队列深度决定，与 SSD 保留了多少历史 KV 无关。

接着，`create_io_queues()` 通过 Admin Queue 先创建 I/O CQ，再创建指向它的 I/O SQ，将相应队列内存的 DMA 地址交给 SSD。这里的 `admin_submit()` 确实由 Target CPU 敲门铃并轮询管理命令完成。稍后读取块 42 使用的是刚建好的 **I/O Queue**，由推理 GPU 经 RDMA 驱动。[分配队列和数据页](../target/mflashkv_target.c#L319) · [创建 CQ 和 SQ](../target/mflashkv_target.c#L203) · [Admin 命令提交](../target/mflashkv_target.c#L179)

### 2.2 Target 把五个区域导出给 RNIC

`transport_prepare()` 准备 RDMA 可靠连接（RC）队列对和内存区域（MR）。下表是 endpoint 里推理端会用到的五个区域：

| 区域 | 实际指向 | 本次 READ 对它的操作 |
|---|---|---|
| `sq` | 存储节点上的 NVMe SQ | 写入 64 B 命令，回读 8 B 保序 |
| `cq` | 存储节点上的 NVMe CQ | 读回 16 B 完成项快照 |
| `data` | 注册给 RNIC 的 staging 池 | 从第 0 页拉取 4 KiB |
| `sqdb` | SSD PCI BAR 中的 SQ-tail doorbell | 写入新 tail，通知 SSD 取命令 |
| `cqdb` | SSD PCI BAR 中的 CQ-head doorbell | 写入新 head，通知 SSD 完成项已被消费 |

同一份 staging 有两个地址视角。SSD 使用 `endpoint.data_dma[i]` 做 DMA，RNIC 使用 `endpoint.data.addr + i × 4096` 和该区域的 `rkey` 访问同一页。前者逐页导出，后者把底层可能分块分配的内存映射成一段逻辑连续的 RDMA 区域。GPU 因而既能给 SSD 填正确的指针，也能给网卡填正确的远端地址。[endpoint 定义](../include/mflashkv/target_uapi.h#L27) · [staging 的 RDMA 映射](../target/transport_verbs.h#L61) · [队列与门铃的注册](../target/transport_verbs.h#L149)

### 2.3 推理端取得链路，并注册 HBM 目的页

`prepare_link()` 导入 Target endpoint。`configure_nic()` 将**本地 RNIC** 的工作队列、完成队列和门铃映射为 GPU 可访问的地址。主机随后把本地网卡控制信息、远端五个区域和 SSD 参数装入设备端的 `DeviceLink`。Target 收到对端连接信息后，`transport_connect()` 把 QP 转入可用状态，提交五个 `IB_WR_REG_MR` 并检查注册完成。这一阶段代码中的 `ib_poll_cq()` 等的是注册操作；正常逐页读由硬件和推理端 kernel 推进。[导入远端 endpoint](../src/cuda/host.cc#L350) · [映射本地 RNIC](../src/cuda/host.cc#L308) · [Target 完成建连和注册](../target/transport_verbs.h#L203)

示例随后在 HBM 分配一页，通过 `register_buffer()` 向本地 RNIC 注册，得到目的地址和本地键 `lkey`。下面三行将各端资源连在一起：

```cpp
input.request = {block_id, buffer.view.address, buffer.view.lkey};
input.count = 1;
input.batch = {link.device, {&device->request, &device->count, 1}, &device->result};
```

在本例中，`input.request` 就是“从该链路读块 42，写入 `s0`”。`IoBatch` 还携带设备端请求数和逐请求结果数组。实际模型可以在设备上更新缺失列表和计数，重放同一张执行图。[示例构造请求](../examples/cuda/common.hpp#L74) · [注册 GPU 缓冲区](../src/cuda/host.cc#L390)

## 3. Figure 12 全链路：从 submit 到 Attention

图中 ①–⑧ 对应论文 Figure 12。左侧 GPU 构造两类描述符：**NVMe SQE** 告诉 SSD 读哪里以及将数据写到哪里；**RDMA WQE** 告诉本地 RNIC 如何把命令送过去、把完成和页取回来。

```mermaid
sequenceDiagram
    participant G as 推理 GPU
    participant N as 本地 RNIC
    participant R as 远端 RNIC
    participant M as 远端 SQ、CQ、staging
    participant S as NVMe SSD
    Note over G,S: Planner 已确定块 42，HBM 槽 s0 已预留
    G->>G: issue → submit_wave，构造 CID 0 的 READ
    G->>N: publish_nvme_sq，提交一串网卡操作
    N->>R: ① RDMA WRITE 64 B SQE
    R->>M: 写入 SQ 第 0 项
    N->>R: 从刚写的 SQ 项回读 8 B
    R-->>N: 读回完成
    N->>R: ② 带 fence 写 SQ-tail doorbell
    R->>S: PCIe MMIO 写 tail = 1
    par 模型计算
        G->>G: issue 退出，执行中间层
    and SSD 执行
        S->>M: ③ 取 SQE，从 LBA 336 开始读 8 个扇区
        S->>M: ④ DMA 写入 staging 第 0 页
        S->>M: ⑤ 写入 CID 0 的 NVMe CQE
    end
    loop Fused 模式直到取得本次有效完成，或出错退出
        G->>N: ⑥ finish_wave 提交 CQ 读和页读
        N->>R: RDMA READ 远端 CQ，再读 staging 页
        R-->>N: 返回 CQ 快照和 4 KiB 数据
        N-->>G: CQ 快照落入本地缓冲，页数据 DMA 到 s0
        G->>G: await_nic 检查网卡完成，consume_cq 校验 SSD 完成
    end
    G->>N: ⑦ 提交 CQ-head doorbell 写
    N->>R: RDMA WRITE 新的 CQ head
    R->>S: 通知 SSD 回收完成项
    G->>G: ⑧ 本层必需页读成功且 finish 依赖满足，Attention 使用 s0
```

图中并行区域表达 SSD 工作可与中间层计算重叠。如果 `finish` 先于 SSD 完成到达，下面的完成循环会继续等待。⑦负责队列回收；⑧依据数据读取结果和 CUDA 执行依赖放行。[论文 §7.2 与图 12](MFlashKV-MiniMax.pdf#page=20)

## 4. submit 源码：哪次写敲的是哪一个门铃？

`submit_batches()` 在给定 stream 上启动 `issue` kernel，每条链路由一个 warp 驱动。`issue` 从设备端读取请求数，计算本次可提交的第一批（wave），再调用 `submit_wave()`。本例只需一个 wave。[CUDA 提交入口](../src/cuda/batch_kernels.cu#L68) · [issue kernel](../src/cuda/batch_kernels.cu#L7)

```cpp
// submit_wave 中为第 i 个请求填写命令的核心语句
nvme::fill_rw(cmd, write ? nvme::kWrite : nvme::kRead, nvme::advance_cid(cid, i), nvme.nsid,
              q->remote.memory.data_dma[i], nvme.first_block + req[i].block_id, lbas);
q->local.storage->nvme_sq_staging[i] = cmd;
results[i] = {IoCode::Pending, 0, 0, 0};
```

`lbas = 4096 / 512 = 8`。`fill_rw()` 得到 `SLBA=336`、`NLB=7`（零基计数，实际读 8 个 LBA）、`CID=0`、`PRP1=data_dma[0]`。此处有两份名称相似的 staging：推理端的 `nvme_sq_staging[0]` 暂存 **64 B 命令**；存储端的 `data_dma[0]` 指向 **4 KiB 数据页**。HBM 目的地址 `req[0].address` 此时仍保存在请求里，供 `finish` 搬运 payload 时使用。[构造 NVMe 命令](../src/cuda/batch.cuh#L55) · [fill_rw 的字段赋值](../include/mflashkv/nvme.hpp#L67)

`publish_nvme_sq()` 将三个 WQE 排在同一条可靠连接上：

1. **RDMA WRITE，64 B。** 本地 RNIC 把 SQE 写到远端 `SQ[0]`。
2. **RDMA READ，8 B。** 从刚写的 SQ 区域回读。这个小读取在 Target 的 PCIe 路径上建立顺序。
3. **带 fence 的 RDMA WRITE，4 B。** 等前面的读取完成后，远端 RNIC 才写 SSD 的 SQ-tail 门铃。SSD 观察到 `tail=1` 时，命令已可见。

安排好这串 WQE 后，GPU 调用 `ring()` 通知**本地 RNIC**开始执行。第三个 WQE 最终敲的是**远端 SSD** 的门铃。随后 GPU 保存本批的起始 CID、数量、操作类型和截止时间，`issue` 退出，让 GPU 计算资源回到模型。API 返回成功表示 kernel 已入队，单笔读结果仍是 `Pending`。[SQ 发布与保序](../src/cuda/rdma.cuh#L155) · [本地网卡提交](../src/cuda/rdma.cuh#L69)

## 5. finish 源码：怎样判定 HBM 里的页有效？

SSD 取命令后，先将数据 DMA 到 staging，再发布成功的 NVMe CQE。此时磁盘端已完成。从推理端看，还要完成**回传和验证**。`finish_batches()` 默认选择 `ReadPolicy::Fused`，启动 `finish<false>`，进入 `finish_wave()`。[读取策略默认值](../include/mflashkv/cuda.hpp#L73) · [finish kernel 分派](../src/cuda/batch_kernels.cu#L77)

**取数的地址。** 代码先排入读取远端 NVMe CQ 快照的操作，再由 `scatter_pages()` 排入页读。第一个数据读带 fence。对单页请求，远端源地址是 `remote.memory.data.addr + 0 × 4096`，使用远端 `rkey`；本地目的地址和注册键来自 `req[0].address`、`req[0].lkey`。本地 RNIC 把返回数据通过 GPUDirect RDMA 写入 `s0`。[构造页读的远端地址和本地 SGE](../src/cuda/rdma.cuh#L91)

**两道完成检查。** 两个读放在一次网卡提交中。代码先等网卡工作完成，再解释 CQ 快照：

```cpp
ring(q, L);
if (!await_nic(q, L, wave.deadline_ns) ||
    !consume_cq(q, L, wave, seen, results, pipelined, completed, errors))
    return WaveResult::TransportError;
```

| 检查 | 读取的对象 | 成功说明什么 |
|---|---|---|
| `await_nic()` | 推理端本地 **RNIC CQ** | 这轮 RDMA 工作已完成，CQ 快照和相应页读已经返回 |
| `consume_cq()` | 拉回来的远端 **NVMe CQ 快照** | 检查 phase、CID、队列信息和状态，识别属于这次请求的有效完成。成功 CQE 对应的页才可标为 `Success` |

**为什么要循环？** 如果 `finish` 来早了，网卡可能已经把 staging 里的旧内容写进 `s0`，同时带回一个旧 CQE。网卡完成本身是真的，但快照的 phase 尚未显示本轮完成，`completed` 不增加。代码继续读取，直到获得匹配的有效 CQE 及其后按序取得的数据，或遇到超时、错误。这也是缓存规划器必须在传输和消费期间保留 `s0` 的原因。[完成循环](../src/cuda/batch.cuh#L190) · [NVMe CQE 校验](../src/cuda/batch.cuh#L94)

| 读取策略 | GPU 如何收取数据 | 代价 |
|---|---|---|
| **Fused，默认** | 在同一轮网卡提交中读 CQ 和页，再校验 | SSD 已完成时能节省一次往返；轮询期间可能重复读取尚未就绪的页 |
| **Pipelined** | 先读 CQ，再由 `fetch_ready()` 取确认成功的页，页 DMA 完成后写 `Success` | 把数据带宽集中在已就绪页，需要分阶段提交 |

当本批的 NVMe 完成项已处理，GPU 提交 CQ-head 门铃更新。回写的作用是允许 SSD 复用队列项。消费这页 KV 的条件是**读取成功、数据对 GPU 可见，并且消费者在 `finish` 之后执行**。仓库在初始化时检查 GPU 的 GPUDirect RDMA 写入排序能力。同一 CUDA stream 可依靠顺序，跨 stream 可用 event 或 graph edge。模型里要等该层所有必需队列就绪；单页示例则同步 stream，检查 `IoCode::Success`，最后把 HBM 页复制到主机保存。[逐页结果与 CUDA 依赖](../API_IOLINK.md#L55) · [设备可见性检查](../src/cuda/host.cc#L475) · [示例中的结果检查](../examples/cuda/common.hpp#L85)

## 6. 同一笔 READ 放进另外两条路径

下图仍使用本地 PCIe NVMe SSD 作为 Target 后端。为单独比较存储端职责，两种标准 NVMe-oF/RDMA 方案都取推理端主存接收的配置：`b` 是 Target 缓冲区，`h` 是 Initiator 已注册的主存，`s0` 仍是 Attention 的 HBM 目的页。

### 6.1 常规 SPDK NVMe-oF/RDMA

```mermaid
sequenceDiagram
    participant I as 推理端 Initiator
    participant N as Target RNIC
    participant T as Target CPU / SPDK
    participant B as Target 缓冲区 b
    participant S as NVMe SSD
    participant G as 推理 GPU
    I->>N: SEND 标准 READ 胶囊，给出 h 的地址和 rkey
    N-->>T: SPDK poll 线程取得 RECV 完成
    T->>S: 经 bdev 和 PCIe 驱动写物理 SQ、更新 SQ tail
    S->>B: DMA 写入 4 KiB
    S-->>T: 发布物理 NVMe CQE，由 SPDK 轮询并检查
    T->>N: 排入数据 RDMA WRITE，随后排入响应 SEND
    B->>N: 网卡读取 b 中的 X
    N->>I: RDMA WRITE 将 X 写入 h
    N-->>I: SEND 成功响应，Initiator 匹配 CID
    I->>G: 安排 h 到 s0 的 H2D 复制
    G->>G: 复制完成且依赖满足，Attention 使用 s0
```

Target CPU 的 poll 线程推进请求状态，经 `nvmf_bdev_ctrlr_read_cmd()` 向块设备提交读，并消费后端完成。返回时，RDMA transport 的 `request_transfer_out()` 将数据 RDMA WRITE 排在携带完成响应的 SEND 前。CPU 负责调度，SSD 和 RNIC 各自 DMA 同一个 Target 缓冲区。[SPDK Target 编程指南](https://spdk.io/doc/nvmf_tgt_pg.html) · [SPDK RDMA transport 源码](https://github.com/spdk/spdk/blob/master/lib/nvmf/rdma.c)

### 6.2 ConnectX-5 NVMe-oF Target Offload

```mermaid
sequenceDiagram
    participant I as 推理端 Initiator
    participant N as Target ConnectX-5
    participant B as Target staging b
    participant S as NVMe SSD
    participant G as 推理 GPU
    Note over N,S: Target 软件预先配置卸载队列、namespace 映射和 staging
    I->>N: SEND 标准 READ 胶囊，给出 h 的地址和 rkey
    N->>S: 网卡解析胶囊，填物理 SQ，经 PCIe 敲 SQ 门铃
    S->>B: DMA 写入 4 KiB
    S-->>N: 发布物理 NVMe CQE，由网卡轮询并推进 CQ head
    B->>N: 网卡取出本次成功读回的 X
    N->>I: RDMA WRITE 将 X 写入 h
    N-->>I: SEND 成功响应，Initiator 匹配 CID
    I->>G: 安排 h 到 s0 的 H2D 复制
    G->>G: 复制完成且依赖满足，Attention 使用 s0
```

ConnectX-5 接过普通 READ 的 Target 端职责，包括解析胶囊、提交后端命令、处理物理 CQ、回传数据和响应。staging 由网卡管理，Initiator 继续通过标准 NVMe-oF 完成响应获知结果。[NVIDIA Target Offload 说明](https://networking-docs.nvidia.com/mlnxofedswum/584150lts/nvme-of-nvm-express-over-fabrics) · [Mellanox 对 READ 快路径的逐步说明](https://marc.info/?l=linux-rdma&m=151420769028628&w=2)

### 6.3 对照 Figure 12

| 职责 | 常规 SPDK | ConnectX-5 Target Offload | MFlashKV |
|---|---|---|---|
| 谁向物理 SSD 提交命令 | Target CPU / PCIe 驱动 | Target 网卡 | 推理 GPU 构造 SQE 经 RDMA 发布 |
| 谁检查物理 NVMe CQ | Target CPU | Target 网卡 | 推理 GPU 拉回 CQ 快照并校验 |
| 谁发起跨网 payload 搬运 | Target CPU 安排网卡 RDMA WRITE | Target 网卡 RDMA WRITE | 推理 GPU 安排网卡 RDMA READ |
| 本例数据经过哪里 | SSD → Target b → 推理主存 h → HBM s0 | SSD → Target b → 推理主存 h → HBM s0 | SSD → Target staging → HBM s0 |
| 推理端可消费时点 | 成功响应已确认、H2D 完成、CUDA 依赖满足 | 同左 | 逐页读取成功、本层所需数据就绪、finish 依赖满足 |

如果标准 Initiator 支持把 HBM 直接注册为 RDMA 目的缓冲区，前两种设计也可以让 Target RNIC 直接写 `s0`，省掉 `h → s0`。此时仍需确认请求成功，且数据写入对消费 GPU 可见。**Target 端由谁驱动 SSD、跨网数据由谁发起、推理端是否直接收到 HBM，是三个可以独立选择的设计点。**

## 7. 回到 vLLM：为什么把 submit 和 finish 分开？

**缺失列表产生在哪里，决定谁最早能发读。** 在论文的稀疏 decode 中，第 ℓ 层要读哪些块，是模型运行期间在 GPU 上算出来的。Cache Planner 又在 GPU 上把每个缺失块配上 HBM 目的槽位。让 GPU 直接提交，就省去了每层把列表交给 CPU、再由 CPU 发起 I/O 的同步。

**Attention 需要数据的时刻，决定在哪里等待。** `issue` 发出首批读就退出，SSD 处理期间 GPU 可以算第 ℓ−1 层。到第 ℓ 层消费前才执行 `finish`。当一层的缺失块分布在多块 SSD 时，按目标队列批量提交，等待时间取决于最后就绪的必需页。Target Offload 可以降低存储端逐 I/O 的处理成本，模型侧的提前量则决定这些 I/O 能否被计算覆盖。

分析 vLLM 接入时，可直接沿这笔读检查三个交接点：**谁生成 `(块号, HBM 槽位)`，谁保证 `s0` 从提交到消费都不会被复用，哪条 CUDA 依赖让 Attention 在整层读取成功后启动。** 独立示例中的 `cudaStreamSynchronize()` 与状态检查展示的是主机消费者；模型执行图需要把同样的就绪条件落实到对应的 Attention 消费层。[示例 Graph 重放](../examples/cuda/common.hpp#L85) · [论文 §7](MFlashKV-MiniMax.pdf#page=19)
