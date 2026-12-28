# UmeFrame on Steam Frame NPU (Hexagon v75 HMX + HVX) 技术报告

> **平台**：Valve Steam Frame（Qualcomm SM8650 / Snapdragon 8 Gen 3 变体，SteamOS `0.5.11`，Kernel `7.2.0`）  
> **硬件目标**：Hexagon v75 CDSP — **979.2 MHz HMX 矩阵引擎（实测 11.73 TFLOPS FP16）+ 128B HVX + 8 MB VTCM**  
> **核心约束**：**零修改 `/opt/steamvr`、零修改内核/DTB、无需重启、与 Valve 眼动追踪（Gazenet）及手柄追踪（K2v3）完全共存**

---

## 1. 项目背景与核心结论

UmeFrame 原版在 Steam Frame 上通过 3 线程 Cortex-A720（`ncnn_int8` + ONNX Runtime head）运行 Meta Quest 手部追踪模型（`det_v81` 检测器 + `fwdpe` 追踪网络）与公开 `umetrack` 模型，持续占用约 **48% 单核大核 CPU**，且 INT8 量化在 `det_v81_backbone` 上存在明显精度退化（`cos_sim = 0.623`, `max_abs = 0.336`）。

Steam Frame 虽内置高通 SM8650 Hexagon v75 CDSP NPU，但未启用高通官方 FastRPC / QNN 闭源栈，而是采用 Valve 自研裸机驱动 `dsp-sm8650` + `@dsp_service`。本项目通过逆向固件并结合开源社区 HMX 指令集规范，构建了完全独立、无闭源依赖的裸机 Hexagon v75 FP16 卷积主干引擎（`cdsp_hmx`），实现以下核心成果：

- **FP16 满精度推理**：3 大主干网络输出与 `ncnn_fp32` 基线的余弦相似度全部达到 **`0.999985 – 1.000000`**（最大绝对误差 `< 0.0008`，显著优于 `ncnn_int8`）。
- **低延迟与显著 CPU 卸载**：
  - 实时 `DET_V81` 全流程手部搜索耗时 **`16.2 – 17.6 ms`**（快于原版 CPU `ncnn_int8` 的 `21.4 – 23.7 ms`）。
  - 实时 `fht-trackerd` CPU 占用降至 **`9 – 14%` 单核**（活跃追踪 `~13–26%`，相比原版 `~48%` 卸载约 **60–78% 大核 CPU**）。
  - 双手 4-crop 追踪主干耗时 **`14.85 – 15.15 ms`**（~66 Hz），单手 2-crop 仅 **`10.85 – 11.17 ms`**（~90 Hz）。
- **完整系统共存与版本安全**：通过 SHA256 校验副本 + systemd drop-in 加载，零改动系统固件；经 VTCM 隔离与 HVX 上下文隔离后，与 Valve 眼动追踪（`eyetracking` / `Gazenet`）及手柄追踪（`K2v3`）长时间并发零冲突。

---

## 2. 总体系统架构

```
┌────────────────────────────────────────────────────────────────────────────┐
│ ARM64 Host (fht-trackerd)                                                  │
│  MetaDetector / UmeTrackBackend                                            │
│   ├─ Image Backbone: CdspHmxBackbone (src/backends/cdsp_hmx_backbone.cpp)  │
│   │   ├─ Parses .ncnn.param/.bin (FP32) -> pre-packs FP16 WH tiles & bias  │
│   │   ├─ Singleton @dsp_service UNIX SCM_RIGHTS client (cached + uncached) │
│   │   └─ Atomic lock sh[2]: 1 -> 4, IPCC doorbell, non-blocking drain      │
│   └─ Lightweight Heads: ONNX Runtime (*_head.onnx, mg_v32.onnx, < 1 ms)    │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ 32 MB Shared DMA-BUF (0x87000000 / 0xf0000000)
                                ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Hexagon v75 CDSP (cdsp_sm8650.mbn patched copy via systemd drop-in)        │
│  4-byte hook @ 0x870005b8 -> _hmx_entry @ 0x87020000 (38 KB in 320 KB gap) │
│   ├─ Magic != "UMEH" -> passthrough to Valve _orig_flops (0x87003850)      │
│   └─ Magic == "UMEH" -> Bare-metal HMX (979.2 MHz) + HVX (128B) FP16 Engine│
│       ├─ Lower 4 MB VTCM (0x31000000..0x31400000) — isolated from Gazenet  │
│       └─ HVX Context XA=0 (idle htid 0) — isolated from Gazenet htid 3 XA=3│
└────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 关键源码模块
| 模块 | 路径 | 职责 |
| :--- | :--- | :--- |
| 共享协议与内存布局 | `src/cdsp/cdsp_hmx_protocol.h` | 定义 32 MB DMA-BUF 分区、描述符 `CdspHmxModelDesc` 与控制块 `CdspHmxCtrl` |
| Hexagon 链接脚本 | `src/cdsp/hmx_kernel.ld` | 将内核链接至 `cdsp_sm8650.mbn` 的 `0x87020000` 全零空洞（320 KB 上限） |
| 裸机 HMX/HVX 引擎 | `src/cdsp/hmx_kernel.c` | 裸机 HMX 上电升频、原生交织 im2col、HMX FP16 矩阵乘、MaxPool、Add+ReLU |
| ARM64 后端实现 | `src/backends/cdsp_hmx_backbone.{h,cpp}` | `@dsp_service` 客户端、权重预打包、Slot 0/1 驻留管理、全黑 crop 缓存与输出解包 |
| 框架接入 | `src/backends/split_net.{h,cpp}`、`meta_det.cpp`、`umetrack_backend.cpp` | 注册 `Precision::CdspHmx` 与配置项 `umetrack_backbone = cdsp_hmx` |
| 安全部署脚本 | `tools/cdsp_hmx_setup.sh` | 原版固件 SHA256 校验、Clang 21 编译打补丁至 `/var/lib/frame-hand-tracking/cdsp_hmx/` 与 drop-in 管理 |
| 精度与延迟基准工具 | `tools/fht_hmx_bench.cpp` | 对比 `cdsp_hmx` vs `ncnn_fp32` 精度与 `ncnn_int8` (3T CPU) 延迟 |

---

## 3. 裸机 SM8650 HMX 点亮与共存工程

### 3.1 裸机 979.2 MHz HMX 上电序列
由于 Valve 固件未使用 HMX，本引擎在首次 `CMD_PING` 时幂等执行 4 步裸机初始化（后续调用仅耗时 `~5–40 µs`）：
1. **RSCC 头开关释放**：将从 `/usr/lib/firmware/qcom/sm8650/cdsp.mbn` 提取的 76 字 `RSC[0]` 微码写入 `0x323c0550`，触发 `start_addr=2` 释放 HMX BHS 与钳位（若检测到 RCG `UPDATE` 卡死则先触发 `start_addr=20` 掉电复位）。
2. **`MXU_PLL` 锁相至 979.2 MHz TURBO**：向 `0x32341000` 配置 `L_VAL=0x44440033`、`USER_CTL=0x00008407`（开启 `MAIN|EVEN|ODD`），锁定后 `MODE=0xe0000005`（Steam Frame `nsp2` 电源域默认即为 TURBO level 256）。
3. **时钟树切换**：使能 `MXU` 分支 CBCR（`0x323481a0/1e0/200/220`），将 `MXU_RCG` 步进切换至 `SRC_SEL=2`（979.2 MHz），实测 HMX 算力从 19.2 MHz 的 0.23 TFLOPS 线性提升 **51.0×** 至 **11.73 TFLOPS FP16**（5.56 ns / 32×32 tile）。
4. **协处理器使能**：置位 `SSR` bit 26（`SSR_XE2`）并在返回前完整恢复 `ssr_save`。

### 3.2 与 Valve 眼动（Gazenet）及手柄（K2v3）的深度隔离
在真机并发验证中，反汇编 `cdsp_sm8650.mbn` 精确定位并解决了 3 类硬件级资源冲突：

| 资源域 | Valve 原生占用 | UmeFrame `cdsp_hmx` 隔离策略 |
| :--- | :--- | :--- |
| **32 MB DMA-BUF** | `+0x0000000..+0x058d946` 代码/K2v3 权重；`+0x0a91000..+0x1700000` `cdspSharedData` / 线程内部区 / `GazenetSharedData` | 权重常驻空闲区 Slot 0（`+0x0600000`, 3.0 MB）与 Slot 1（`+0x1700000`, 8.5 MB）；I/O 区 `+0x0900000`（1.0 MB）；描述符 `+0x1f80000`；控制块 **`+0x1fff000`**（完全避开 `cdspSharedData`） |
| **8 MB 片上 VTCM** | `K2v3` 占用 `0x31000000..0x31492080`（与我们由原子锁 `sh[2]` 互斥）；**`Gazenet` 并发占用 `0x31700000..0x31776600`** | UmeFrame 全部工作区固定在低端 4 MB **`0x31000000..0x31400000`**，距并发眼动区留有 3 MB 物理安全间隔 |
| **HVX 硬件上下文 (`SSR.XA`)** | `htid 0/1/2` 持 `XA=0/1/2`（在 `sh[2]=4` 期间休眠）；**`htid 3`（Gazenet）并发持有 `XA=3`**；`htid 4`（Ops 主线程）启动时 `XE=0` | `_hmx_entry` 在 `htid 4` 上固定借用休眠中 `htid 0` 的 **`XA=0`**，绝不触碰眼动线程的 `XA=3`，返回时恢复 `ssr_save` |
| **IPC Socket 通道** | `dsp_service` 每次完成广播 `"service_notification"` | `call_locked()` 前后执行非阻塞 `recv(..., MSG_DONTWAIT)` 排空缓冲，避免触发 `EAGAIN` 阻塞广播 |

---

## 4. 硬件带宽边界与核内性能优化历程

### 4.1 Steam Frame CDSP 实测带宽屋顶（Roofline）与 AXI 时钟瓶颈突破
通过核内微基准、`syscfg` 解码（`0x0a80a057`）以及结合社区 [hexecutor-frame](https://github.com/Futuremappermydud/hexecutor-frame) 揭示的 SM8650 时钟机制，探明了真实硬件边界：
- **L2 Cache = 0 KB**：Valve 将 1 MB L2 全部映射为 L2 TCM（`L2CFG = 0`）。
- **原版 1.21 GB/s DDR 带宽墙的真实根因**：此前误以为受 `qnm_nsp` 互连投票限制，实测确认原版固件把 Q6 AXI Master 时钟（`0x32008254` `AXIM_CFG = 0x00100000`）留在了 **19.2 MHz XO 晶振**上，其供电 `Core2 PLL`（`0x32002000` `MODE = 0x00000100`）处于关闭状态。
- **750 MHz AXI Master 解锁后**：将 `Core2 PLL` 配至 1500 MHz（`L = 78, alpha = 0x2000`）并将 `AXIM RCG` 切换至 `SRC_SEL=5, SRC_DIV=3`（`/2 = 750 MHz`，`AXIM_CFG = 0x00100503`），DDR 吞吐从 **1.21 GB/s 暴涨至 ~11 GB/s**（`fwdpe` 7.49 MB 权重搬运耗时从 `6.2 ms` 降至 `~1.3 ms`，`det_v81` 320 KB 输出回写从 `271 µs` 降至 `7 µs`）。
- **VTCM → VTCM 带宽**：对齐 HVX 拷贝 **43.69 GB/s**；非对齐 + `vshuff(-2)` **20.16 GB/s**。
- **HMX FP16 峰值算力**：**11.73 TFLOPS**（全网矩阵计算仅耗时 **0.05 – 0.08 ms**）。

### 4.2 优化迭代轨迹（提速 90× – 101×）

| 阶段 | 核心优化 | `det_v81` (2 cams) | `fwdpe` (4 crops) | `umetrack` (4 crops) |
| :--- | :--- | ---: | ---: | ---: |
| **v0 初版正确实现** | 基础 HMX FP16 + 标量 im2col | 308 ms | 413 ms | 413 ms |
| **v1 消除 DDR 栈溢出** | 全 HVX 寄存器化 + 多 crop 批处理 | 27.11 ms | 32.08 ms | 31.88 ms |
| **v2 原生交织 + 动态池 + 直传输出** | 原生 HMX 2-pixel 交织 VTCM（零 `vshuff`/`vdeal`）、3-tap 合并对齐 im2col、896 KB 动态 `WH/AH` 池（保证权重 **1.0×** DDR 读取）、128B HVX 输出直传 + ARM64 解包 | 14.01 ms | 18.86 ms | 18.69 ms |
| **v3 第 0 层 L1D 直读 + 寄存器组装** | `op0` (`C=1`) 直接从 L1D 缓存 DDR 读取并用 `Q6_V_vlalign_VVI` 零栈组装 | 9.26 ms (33.3×) | 15.15 ms (27.3×) | 14.85 ms (27.8×) |
| **v4 单线程算子 + ARM64 宿主优化** | 滑动窗口行段 3×3 im2col、非负 FP16 MaxPool、4× 展开、TLB[9] 2.94 MB 池、ARM64 NEON FP16 转换 + `poll()` IPC、`-fno-unroll-loops`（代码 38 KB → 13.6 KB 驻留 L1I） | 6.40 ms (48.1×) | 11.68 ms (35.4×) | 11.49 ms (35.9×) |
| **v5 3 线程 SMT + 2.66 MB 环形预取** | `resume(6)` 唤醒 `htid 1/2` 与 `htid 4` 3 线程并行 + `htid 2` 持续环形预取（19.2 MHz AXI） | 3.68 ms (83.7×) | 7.89 ms (52.3×) | 7.68 ms (53.8×) |
| **v6 纯单线程 `htid 4` + 750 MHz AXI（当前版）** | **撤回 3 线程 worker 唤醒**（彻底移除 `0xf0b12000/18` 与 `resume(6)` 固件耦合），改用每次推理期间动态升频 **750 MHz AXI Master** + 退出严格恢复原寄存器值 | **3.06 ms** (**100.7×**, 核内 **2.15 ms**) | **4.57 ms** (**90.4×**, 核内 **3.75 ms**) | **4.56 ms** (**90.6×**, 核内 **3.70 ms**) |

*(注：若在 750 MHz AXI 下保留 3 线程 SMT，实测可进一步降至 `det_v81` 1.94 ms / `fwdpe` 2.91 ms / `umetrack` 2.94 ms；但综合兼容性、零固件 worker 槽位依赖、零跨线程竞态与低峰值功耗考量，主线正式版采用纯单线程 `htid 4` 方案，已全面大幅反超 3 核大核 CPU 并轻松满足 30/60/90 Hz 帧预算。)*

---

## 5. CPU vs NPU 全面性能与精度对比

### 5.1 独立主干基准测试（`fht_hmx_bench`，20 轮均值，Steam Frame 真机，v6 纯单线程 + 750 MHz AXI）

| 模型主干 | 输入 → 输出形状 | `cdsp_hmx` (NPU FP16) 精度 vs FP32 | `ncnn_int8` (CPU INT8) 精度 vs FP32 | `cdsp_hmx` 端到端（核内） | 3T A720 `ncnn_int8` 延迟 |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `det_v81_backbone` (2 cams) | `2×128×160 → 2×256×16×20` | **`cos_sim=0.999999`**, `max_abs=0.00051` | `cos_sim=0.622763`, `max_abs=0.33644` | **3.06 ms** (**2.15 ms**, **2.46×**) | 7.54 ms |
| `fwdpe_backbone` (4 views / 双手) | `4×96×96 → 4×60×4×4` | **`cos_sim=1.000000`**, `max_abs=0.00053` | `cos_sim=0.999747`, `max_abs=0.01352` | **4.57 ms** (**3.75 ms**, **1.63×**) | 7.45 ms |
| `umetrack_backbone` (4 views / 双手) | `4×96×96 → 4×72×6×6` | **`cos_sim=1.000000`**, `max_abs=0.00080` | `cos_sim=0.998099`, `max_abs=0.15808` | **4.56 ms** (**3.70 ms**, **1.63×**) | 7.44 ms |

### 5.2 实机 `fht-trackerd` 端到端系统对比（含 SteamVR + 眼追并发）

| 指标 | ARM CPU 基线 (`ncnn_int8`, 3×A720) | Steam Frame NPU (`cdsp_hmx` v6, 1T HMX FP16 + 750 MHz AXI) | 对比结论 |
| :--- | :--- | :--- | :--- |
| **`DET_V81` 全流程手部搜索耗时** | `21.4 – 23.7 ms` | **`9.9 – 10.5 ms`** | **NPU 快 ~2.2×**（且消除 INT8 检测精度损失） |
| **实时追踪帧耗时** | `6.0 – 8.6 ms`（单手） / `~15.3 ms`（双手） | 单手 **`2.4 – 4.7 ms`** / 双手主干 **`4.57 ms`** | 轻松覆盖 30 / 60 / 90 Hz 全部帧预算 |
| **`fht-trackerd` CPU 占用** | **~48–66% 单核 Cortex-A720** | **约 `13–23%` 单核** | **卸载 ~55–75% CPU 算力**，为 VR 应用留出大核余量 |
| **数值精度（vs FP32）** | INT8 量化（`det_v81` `cos_sim=0.623`） | **纯 FP16（全模型 `cos_sim >= 0.999999`）** | 几乎无损，无需针对不同设备重做 INT8 校准 |
| **Valve 眼动追踪（Gazenet）并发** | 正常 | **正常**（`eyetracking` 持续稳定运行，无需 `SIGSTOP`） | 完整原生共存 |

---

## 6. 部署、回退与后续优化方向

### 6.1 启用与回退
```bash
# 1. 编译并启用 SHA256 校验的 CDSP HMX 固件扩展（零修改 /opt/steamvr）
sudo bash tools/cdsp_hmx_setup.sh enable

# 2. 在 ~/.config/frame-hand-tracking/handtracking.conf 中启用：
umetrack_backbone = cdsp_hmx

# 3. 重启手追服务
systemctl --user restart fht-trackerd

# 如需随时回退原版：
sudo bash tools/cdsp_hmx_setup.sh disable
# 并将 handtracking.conf 改回 umetrack_backbone = ncnn_int8
```

### 6.2 演进总结
1. ~~**750 MHz Q6 AXI Master 时钟解锁 + 简化回纯单线程 `htid 4`**~~：**已完成（v6）**！在彻底撤回 3 线程 worker 唤醒依赖后，全模型性能仍全面超越 3 核大核 CPU（`det_v81` 3.06 ms / `fwdpe` 4.57 ms / `umetrack` 4.56 ms），且代码更精简、与 Valve 固件耦合面最小。
2. **未来社区多程序 NPU 共享层**：待 Valve 官方开放 CDSP 接口（如 [ValveSoftware/SteamOS#2890](https://github.com/ValveSoftware/SteamOS/issues/2890)）或社区守护进程（如 `hexecutor-frame`）成熟且实现无痛眼追共存后，可评估对接共享 NPU 调度层。
