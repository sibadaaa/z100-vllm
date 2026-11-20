# 形状适配施工图（2026-11-17）

> **上游**：[`PLAN-20261117-shape-adapt-decode`](PLAN-20261117-shape-adapt-decode.md)。
> 计划回答"为什么这样改、预期多少"，本文回答**改哪一行、按什么顺序、怎么验、怎么退**。
> **依据**：[`READ-CEILING-20261117`](READ-CEILING-20261117.md)（32–64 B/lane、8–16 KiB/CTA 达峰）+
> `runs/diag-tp2-decode-20261117/gemv_tp2_m1248.json`（M=1/2/4/8 实测）+ 同目录 `RESULT.md`。
> **口径**：GB/s = 权重字节 / kernel 时间；生产 k=3 → verify **M=4**，step 58.8 ms、GEMV 39.98 ms。
> **纪律**：默认值逐位不变；每个 WP 独立可回退；微测 → 数值 → 服务三关（[AGENTS §6](../../AGENTS.md)）。

---

## 0. 施工范围与不变量

| 项 | 约定 |
|---|---|
| 动 | decode 的 **W8A16 fp8 GEMV**（`csrc/rocm/fp8_emu_gemm.*`）与 **fp16 lm_head**（`fp16_gemv_stream_m1` / `LogitsProcessor._apply_head`） |
| 不动 | attention、GDN、AR、prefill GEMM、调度器、采样语义、KV 路径 |
| 默认 | 所有新几何在 env/op 开关**默认关闭**时与今天逐位一致（同一 `.so` 内可 A/B） |
| 双源 | `fp8_emu_gemm.hip`（gfx906 生产 relink 编译源）与 `fp8_emu_gemm.cu`（CMake/上游源）**逐个 hunk 同步**；不是自动 hipify |
| 换装 | 新 `.so` 放 `OUT`，用 `vllm/_rocm_C.abi3.so` 符号链接切换；回滚 = 指回 `3ccebe80`（[`DEPLOY` §4](../../DEPLOY.md)） |
| 命名 | 本轮工单号 **S103**；产物 `runs/shape-adapt-20261117/`、`.s103/arms/build_<wp>/` |

**行号说明**：下文行号是 2026-11-17 的 `csrc/rocm/fp8_emu_gemm.hip` 快照，改前先 `grep -n` 定位函数名，不要只认行号。

**生产源差异（S89 G2，已核实）**：现役 `.so`（`3ccebe80`，`.s99/build.sh`）链接的
`fp8_emu.hip.o` 编译自 S89 G2 变体（`.s89/arms/fp8_emu_gemm_ms16.hip`）：`kMsMax=16`、
MS=12/16 臂、`VLLM_DCU_FP8_GEMV_STREAM_NT`、M>8 的 rows=8 几何。树内 `.hip` 是
`kMsMax=8` 的快照，**M≤8 的两条路径逐位一致**（dispatch 的 M≤8 分支与几何选择相同，
已逐行核对），本工单目标工作负载（k=3→M=4、c=2→M=8）不受影响；因此 S103 从树内
`.hip` 构建合法。**限制**：S103 的 `.so` 不带 MS=12/16 臂，M=9..16 会落回 tiled GEMM
而非 S89 G2 的 stream 路径——若将来要在 M>8 场景部署 S103，须先把 S89 G2 差异并入树内
双源并重跑逐位门。

---

## 1. 代码地图（现状）

| 位置 | 作用 | 本次 |
|---|---|---|
| `fp8_emu_gemv_stream_block_kernel`（:682） | M≤8 主力；生产 M=4 trace 实测签名 `..._kernel<2, 4, 1, Half, false, false>` = PF2/MS4/RW1 | **WP-C** 加 `CPL/CHAINS`，PK 已有 |
| `fp8_emu_gemv_stream_m1_kernel`（:982） | M=1、K=8704（`down`）与 `stream_m1` | **WP-B** 加 `CPL` |
| `fp8_emu_gemv_wholea_m1_kernel`（:1405） | M=1 其余 192 个投影（A 整行进 LDS） | **WP-B** 加 `CPL` |
| `fp8_emu_gemv_wholea_l2_m1_kernel`（:1576） | 同上的 A 走 global/L2 变体（`WA_L2=1`） | 仅作 WP-A 对照臂 |
| `fp8_emu_gemv_stream2_block_kernel`（:2042） | A 提出 row 循环的旧尝试（111 GB/s） | 不动，作反例 |
| `fp16_gemv_stream_m1_kernel`（:3901） | fp16 lm_head，M=1，32 B/lane | **WP-D** 扩成 M≤8 |
| `stream_block_select`（:1875） | 几何选择（rows/nt）+ LDS 门 | **WP-B/E** 加 `rows(K)` 与 `cpl` |
| `dispatch_gemv_stream`（:1978） | 按 MS/RW/PK 派发 | **WP-C** 加 `CPL/CHAINS` |
| `dispatch_gemv_wholea_m1`（:1766）/`dispatch_gemv_stream_m1`（:1253） | M=1 派发 | **WP-B** 加 `CPL` |
| `run_block_w8a16`（:3496） | W8A16 入口，算 `s_rows/s_nt/mode` | **不变**（几何全在 select） |
| `fp8_emu_gemm_block_w8a16_smul`（:4592） | gate_up→down 融合入口（`smul=1`） | 随 wholea 一起拿 CPL |
| `fp16_gemv_stream_m1`（:4066） | lm_head op | **WP-D** 新增 `fp16_gemv_stream_mn` |
| `tools/dcu/attn_stage/build.sh` / `.s99/build.sh` | relink 配方（复用 `.s89/arms/fp8_emu.hip.o`） | **WP-A** 新 `.s103/build.sh` 改为重编 fp8_emu |
| `tests/kernels/quantization/test_gfx906_fp8_emu.py` | 数值门 | 每个 WP 追加参数化 |
| `vllm/model_executor/layers/logits_processor.py::_apply_head` | lm_head 唯一出口 | **WP-D** 加 M≤8 fast path |

---

## 2. 施工顺序（一次只上一个，可并行项标 ∥）

| WP | 内容 | 依赖 | 时间 | 出口 |
|---|---|---|---|---|
| **A** | 机制归因（kill-switch） | 无 | 0.5d | 决策树选中一条 |
| **B** | M=1 lane 宽（CPL） | A | 1d | M=1 ≥750 |
| **C** | M≥2（MS=4/8）依赖链 / PK / CPL | A | 2d | M=4 ≥550、M=8 ≥450 |
| **D** ∥ | fp16 lm_head M≤8 | 无 | 1d | ≤2.2 ms |
| **E** | 派发表 + 旋钮固化 | B/C | 0.5d | 默认逐位不变 |
| **F** | 构建/换装/服务验收/k 复扫 | 全部 | 1d | step −≥3%、0 crash |

合计 **~6 人日**；D 与 A–C 无依赖，两人并行时 5.5 天（与 PLAN §12 一致）。

---

## 3. WP-A：机制归因（0.5 天，不改任何默认行为）

### 3.1 三个编译期 kill-switch

在 `fp8_emu_gemm_stream_block_kernel` 的 slice body（:820–:860）里，用宏包住三处；**未定义时零改动**：

```cpp
// A-LDS 读：A1 臂把 A 换成同一 slice 的 W chunk（运行时值，编译器不能折叠掉 dot2），
// 只删掉 ap[0]/ap[1] 两条 LDS 读，保持 dot2 次数与累加器结构不变。
#ifdef VLLM_GEMV_KILL_A
  const uint4 xa = vv, xb = vv;
#else
  const uint4 xa = ap[0];
  const uint4 xb = ap[1];
#endif

// LUT：A2 臂跳过 256 项查表，用原始位模式（保持字节数与 dot2 次数）
#ifdef VLLM_GEMV_KILL_LUT
  p[0] = vv.x; p[1] = vv.y; p[2] = vv.z; p[3] = vv.w;
  p[4] = vv.x; p[5] = vv.y; p[6] = vv.z; p[7] = vv.w;
#else
  fp8x4_to_f16x2x2(sl, vv.x, p[0], p[1]);  /* ... 现有 4 段 ... */
#endif

// MAC：A3 臂把 8 个 dot2 换成 2 次 fp32 加；必须消费 xa/xb，否则编译器会把
// A-LDS 读一起删掉（测量被污染）。W load、A load、scale 都不动。
#ifdef VLLM_GEMV_KILL_MAC
  float loc = __half2float(*reinterpret_cast<const __half*>(&p[0])) +
              __half2float(*reinterpret_cast<const __half*>(&p[4])) +
              __half2float(*reinterpret_cast<const __half*>(&xa.x)) +
              __half2float(*reinterpret_cast<const __half*>(&xb.x));
#else
  float loc = 0.0f;
  loc = dot2(p[0], xa.x, loc);  /* ... 现有 8 行 ... */
#endif
```

A4（rows=1/2）与 A5（CPL=2）**不需要新宏**：A4 由 `VLLM_DCU_FP8_GEMV_STREAM_ROWS=1|2` 选（WP-E 扩白名单），
A5 用 WP-B 的 `CPL=2` 臂。

### 3.2 构建

```bash
cd /home/lyh/z100-vllm
export DTK_ROOT=/mnt/game/host-runtime/dtk2604
source tools/dcu/env.sh

for arm in base kill_a kill_lut kill_mac; do
  case $arm in
    base)     DEF="" ;;
    kill_a)   DEF="-DVLLM_GEMV_KILL_A" ;;
    kill_lut) DEF="-DVLLM_GEMV_KILL_LUT" ;;
    kill_mac) DEF="-DVLLM_GEMV_KILL_MAC" ;;
  esac
  OUT=.s103/arms/build_$arm EXTRA_DEFINES="$DEF" bash .s103/build.sh
done
```

每次 3–8 min（`fp8_emu.hip` 单 TU，模板多）。**四个 `.so` 的符号门必须一致**（§8.1），
只有宏不同。kill-switch 宏**只存在于探针构建**：生产臂不传 `EXTRA_DEFINES`（脚本默认空），
且 `.s103/build.sh` 的 ABI 门不看宏——所以不会把探测路径带进生产。

### 3.3 探针矩阵

```bash
# 3 个 shape × M∈{1,4} × 4 臂；每个 (臂, shape) 一个进程
for arm in base kill_a kill_lut kill_mac; do
  .venv/bin/python tools/dcu/gemv_shape_sweep.py \
    --so .s103/arms/build_$arm/_rocm_C.abi3.so \
    --shapes mlp.gate_up,mlp.down,gdn.out --ms 1,4 \
    --out runs/shape-adapt-20261117/wpA_$arm.json
done
```

### 3.4 判据与决策树

**判据**：与 base 同 shape 的 M=4 时间差 ÷ base 时间 ≥40%（A1/A3）、≥30%（A2）、≥15%（A4/A5）。

| 观察 | 结论 | 去 WP | 形态 |
|---|---|---|---|
| A1 最大 | A-LDS 是主项 | C | A 提到寄存器（`A_SRC=l2` 或按 slice 提到寄存器） |
| A2 最大 | LUT 是主项 | C′ | 先量 `WA_L2`；再评估 int8 dot4（§5.6） |
| A3 最大 | dot2 链/issue | C | `CHAINS=4` + `PK=1`（既有 M3FAST 机制扩到 MS=4/8） |
| A4/A5 最大 | 几何本身 | B | 先落 CPL/rows，C 降级 |
| 都不显著 | 占用/依赖延迟 | C | `CHAINS=4` + CPL=2 组合；**熔断线**见 §9 |

### 3.5 预算复核（决定 550 是否可达）

M=4、12.34 GB/步、dot2 半速（2 clk/wave-inst）、LDS 128 B/clk/CU：

| 项 | M=1 | M=4 | 算式 |
|---|---:|---:|---|
| HBM 地板 | 15.7 ms | 15.7 ms | 12.34 GB ÷ 787 GB/s |
| MAC 指令地板 | 2.0 | 8.0 | M×12.34e9/(2×64) wave-inst × 2 clk ÷ 96e9 |
| A-LDS 地板 | 2.0 | 8.0 | M×24.7 GB ÷ 12.3 TB/s |
| **可重叠地板（max）** | **15.7** | **15.7** | |
| 实测 | 20.3 | **40.0** | 距地板 1.3× / **2.5×** |

**读法**：M=1 只比地板高 4.6 ms（LUT + issue 开销）；M=4 高 24 ms，且 MAC/LDS 地板之和
（16 ms）仍远低于 40 ⇒ **当前差距是依赖链/占用，不是硬件吞吐**。这决定了施工顺序：
先 `CHAINS`/`CPL`（打依赖与在飞字节），后 `PK`（打指令吞吐）；`int8 dot4` 只有在
A2/A3 合计 ≥60% 时才立项。

---

## 4. WP-B：M=1 的 lane 宽（`CPL`，1 天）

> 目标：608 → 750+。原本只影响 k=1/c=2 路线，但它是 `CPL` 机制的试验田，WP-C 直接复用。

### 4.1 模板与索引算术

`CPL` = 每个 lane 拥有的连续 16 B chunk 数。**不改 `kStreamChunk=16`**（它是全家族共享常量）。

| 量 | CPL=1（今天） | CPL=2 | CPL=4 |
|---|---:|---:|---:|
| 每 lane 字节 | 16 B | 32 B | 64 B |
| 每 slice 元素（=64 lanes） | 1024 | 2048 | 4096 |
| `kSliceChunks = 64*CPL` | 64 | 128 | 256 |
| 每 slice 每 lane 的 uint4 W load | 1 | 2 | 4 |
| A 每 (chunk,m) 的 LDS 字节 | 32 B | 32 B | 32 B |

常量改成 `constexpr int kChunks = kStreamSlice * CPL;`，并把 `kSliceDw/kSliceV8/kSliceChunks` 全部由
`kChunks` 推导；`static_assert(kSliceChunks == 64 * CPL)`。

### 4.2 `stream_m1` 骨架（关键 diff）

```cpp
// 参数顺序约定：新参数一律加在**末尾并带默认值**，这样既有显式实例化
// <PF, RW, T> 继续有效、默认路径逐位不变（wholea 同理：<RW, T, CPL = 1>）。
template <int PF, int RW, typename T, int CPL = 1>
__global__ void fp8_emu_gemv_stream_m1_kernel(/* 参数不变 */) {
  constexpr int kChunks   = kStreamSlice * CPL;   // fp8 元素 / slice
  constexpr int kChunks16 = kChunks / kStreamChunk;  // 64*CPL

  __half* sA = reinterpret_cast<__half*>(dyn);            // [kChunks] fp16
  float* sscale = reinterpret_cast<float*>(sA + kChunks); // [nkb]

  // 预取环：每 (rr,q) 一个 uint4
  uint4 pf[PF][RW][CPL];
  for (pre < PF) for (rr < RW) for (q < CPL) {
    const int off = lane * CPL + q;                       // ← 本 lane 的第 q 个 chunk
    const int sp  = k0 + pre * kChunks;
    pf[pre][rr][q] = (row < N && (sp >> 4) + off < (Kend >> 4))
                         ? wv[(((int64_t)row * w_stride) >> 4) + (sp >> 4) + off]
                         : make_uint4(0,0,0,0);
  }

  // slice body
  const int chunks_ = min(kChunks16, (Kend - s0_) >> 4);
  for (rr < RW) for (q < CPL) {
    const uint4 vv = pf[B][rr][q];
    /* refill pf[B][rr][q] from REFILL，guard 同样用 lane*CPL+q */
    const int g = lane * CPL + q;
    if (row < N && g < chunks_) {
      uint32_t p[8];
      fp8x4_to_f16x2x2(sl, vv.x, p[0], p[1]);
      fp8x4_to_f16x2x2(sl, vv.y, p[2], p[3]);
      fp8x4_to_f16x2x2(sl, vv.z, p[4], p[5]);
      fp8x4_to_f16x2x2(sl, vv.w, p[6], p[7]);
      const int kb = ((s0_ >> 4) + g) / cpb;              // cpb % CPL == 0 由派发保证
      const uint4* ap = reinterpret_cast<const uint4*>(sA + g * kStreamChunk);
      const uint4 xa = ap[0], xb = ap[1];
      float loc = 0.0f;
      loc = dot2(p[0], xa.x, loc);  /* ... 8 行不变 ... */
      acc[rr] += loc * sscale[kb];
    }
  }
}
```

要点：
1. **A 的偏移从 `lane*kStreamChunk` 改成 `(lane*CPL+q)*kStreamChunk`**；`sA` 按 `kChunks` 寻址。
2. `kb` 用同一个 `g`；只要 `cpb % CPL == 0`（block_k ∈ {64,128} → cpb ∈ {4,8}），同一 lane 的 CPL 个 chunk 落同一个 kb 窗口，**不需要拆累加器**。
3. `acc[RW]` 不变（每 lane 仍是一个 fp32 链，按 chunk 递增顺序）；与 CPL=1 的差异只是"哪些 chunk 归哪个 lane"，fp32 求和顺序变，数值门见 §4.6。
4. 预取环从 `pf[PF][RW]` 变 `pf[PF][RW][CPL]`：CPL=2/RW=1 时 4 个 uint4 = 16 VGPR，可接受。

### 4.3 `wholea_m1` 骨架

与 4.2 同构，差别只有 A 的来源（整行进 LDS）：

```cpp
const uint4* ap = reinterpret_cast<const uint4*>(
    sA + s0_ + (lane * CPL + q) * kStreamChunk);   // 绝对偏移
```

`launch_gemv_wholea_m1` 的 `smem` 不变（`K*2 + nkb*4`，与 CPL 无关）。
`smul=1` 的 gate_up→down 入口走同一个模板，自动获得 CPL。
**`WA_L2=1` 的变体不接 CPL**（它不读 A 的 LDS，只作 WP-A 对照臂）：两者同时开启时
`CPL` 被忽略，服务配置里不要叠加。

### 4.4 派发规则

```cpp
// 新增：CPL 选择（env 解析一次；op 覆盖见 WP-E）
int gemv_cpl(int K, int cpb) {
  static const int v = [] {
    const char* e = std::getenv("VLLM_DCU_FP8_GEMV_CPL");
    const int x = e ? std::atoi(e) : 1;
    return (x == 2 || x == 4) ? x : 1;
  }();
  if (v == 1) return 1;
  if (cpb % v != 0) return 1;           // 尺度折叠不变式
  if (v == 4 && K < 4096) return 2;     // K=3072 时 4096 元素 slice 装不满
  return v;
}
```

在 `dispatch_gemv_wholea_m1` / `dispatch_gemv_stream_m1` 里按 `gemv_cpl(K, cpb)` 加一层 `if` 分支，
CPL=1 走现有代码路径（模板参数补 1，行为逐位不变）。

M=1 的 `rows` 由 §7.1 的 `rows(K)` 规则给（`SHAPE_CFG=1` 时才生效）：
K=3072→4（12 KiB）、5120→2（10 KiB）、8704→1（8.5 KiB，走 `stream_m1`，`wholea_shape_ok` 本来就拒 K=8704）。

### 4.5 实例化预算

| kernel | 今天 | WP-B 新增 | 合计 |
|---|---:|---:|---:|
| `stream_m1` | PF2×RW4×T3 = 24 | CPL2 仅 RW∈{1,2}：2×2×3 = **12** | 36 |
| `wholea_m1` | RW4×T3 = 12 | CPL2 仅 RW∈{1,2}：2×3 = **6** | 18 |
| `wholea_l2_m1` | RW4×T3 = 12 | 0（只作对照） | 12 |

理由：`rows < 8` 时 `nt = rows*64`，`RW = rows/nwarp = 1`；只有 `STREAM_ROWS ≥ 16` 才出现 RW>1，
那两档保留 CPL=1 即可。T 三种（Half/BFloat16/float）都保留，因为 W8A16 入口支持三种 out_dtype。

### 4.6 边界条件表（每行都要有探针/测试）

| 情形 | 处理 | 验证 |
|---|---|---|
| K 尾（K=8704 的 512） | `chunks_` 截断；部分 lane 的 q 无效，`g < chunks_` 逐 q 判 | `mlp.down` shape 探针 + pytest `k=8704` |
| N 尾（N=5120, rows=2 → 整除；N 非整除） | `row < N`；grid `cdiv(N,rows)` | pytest `n<rows` |
| `w_stride` 非 K | 索引用 `w_stride`，已是现状 | pytest `test_block_accepts_padded_weight_row_stride` |
| `a` 只 4 B 对齐 | `use_stream=false` 回退（现状） | pytest 加 2 B 视图用例 |
| LDS 超门 | `stream_block_select` 返回 0 → tiled GEMM | pytest `m8_large_k_falls_back` |
| `cpb % CPL != 0` | 强制 CPL=1 | 单测 `block_k=32`（cpb=2, CPL=4 → 1） |

### 4.7 WP-B 验收

- 微测：M=1 每个 shape ≥750 GB/s（K=3072 ≥650）；每步合计 ≤16.5 ms（今天 20.3）。
- 数值：pytest `test_block_gemv_decode_m_range` + 新增 `..._cpl` 参数化，`max|Δ|/max|ref| ≤1e-3`（fp16 输出）/`1e-5`（fp32 输出）。
- 服务：k=1 单流 step p50 −≥3%（M=1 路线），accept 不变；不影响 k=3 生产（M≥2 未动）。

---

## 5. WP-C：M≥2 的依赖链 / PK / CPL（2 天，主收益）

### 5.1 只特化生产几何

生产 TP=2 的 verify 有两种几何，都要覆盖：
- **k=3 / c=1 → M=4**：`rows=4, nt=256, RW=1, MS=4`（trace 实测签名 `<2,4,1,Half,false,false>`）；
- **k=4 / c=2 → M=5..8**：`MS=8, RW=1`（`stream_ms_for(M>4)=kMsMax=8`）。

因此**只给 `MS∈{4,8}, RW=1` 增加 `CPL/CHAINS/PK` 实例化**，其余 MS/RW 保持今天（不扩大编译面）。
若只做 MS=4，k=4 的 M=5 悬崖不会消失（那正是 §8.4 复扫要观察的东西），所以 MS=8 必须在第一版里。

### 5.2 `CHAINS=4`：打断 8 深 dot2 链

现有 8 个 dot2 串在同一个 `loc` 上（每个都依赖上一个）。改成 4 条独立链，最后两两相加：

```cpp
float l0 = 0.f, l1 = 0.f, l2 = 0.f, l3 = 0.f;
l0 = dot2(p[0], xa.x, l0);  l0 = dot2(p[4], xb.x, l0);
l1 = dot2(p[1], xa.y, l1);  l1 = dot2(p[5], xb.y, l1);
l2 = dot2(p[2], xa.z, l2);  l2 = dot2(p[6], xb.z, l2);
l3 = dot2(p[3], xa.w, l3);  l3 = dot2(p[7], xb.w, l3);
const float loc = (l0 + l1) + (l2 + l3);
```

4 条链 = 4× 的 VGPR 占用（4 float），但 fetch 的等待可以从 8 深降到 2 深。
`CHAINS` 做成 `int` 模板参数（1 = 今天的写法，逐位一致）。

### 5.3 `PK=1`：`v_pk_fma_f16` 双链（复用 M3FAST 机制）

`<PK, EXACT>` 模板与 `VLLM_DCU_FP8_GEMV_M3FAST` 已存在（:833、:1964）。施工内容：
1. 增加 `MS=4, EXACT=true, PK=true` 实例化；
2. 新 env `VLLM_DCU_FP8_GEMV_PK=1` 让 **M=4** 走它（今天只有 M=3 且 M3FAST=1 才走）；
3. 数值口径沿用 M3FAST 的约定：`max|Δ| ≤ 1e-3` + inf/NaN 扫描，**不要求逐位**（fp16 链舍入）。

### 5.4 `CPL=2`：32 B/lane 同时给 M≥2；模板参数顺序

与 WP-B 同一套索引，作用在 `stream_block` 上：每 lane 每 slice 2 个连续 chunk，
W load 2 条在飞、A 读 2 对。`pf[PF][RW][CPL]`；`chunks_`/`kb` 规则同 §4.2。

```cpp
// 新参数放末尾：既有 <PF, MS, RW, T, PK, EXACT> 与 trace 里的 <2,4,1,Half,false,false> 不变
template <int PF, int MS, int RW, typename T, bool PK = false,
          bool EXACT = false, int CPL = 1, int CH = 1>
__global__ void fp8_emu_gemv_stream_block_kernel(/* 参数不变 */);
```

**实例化预算**（T=Half，仅 `RW=1`）：

| MS | CPL1/CH1/PK0（今天） | 新增组合 | 小计 |
|---:|---:|---:|---:|
| 4 | 1 | CPL2 × CH2 × PK2 − 1 = **7** | 8 |
| 8 | 1 | **7** | 8 |

即 `stream_block` 从 96 个实例（PF2×MS4×RW4×T3）增到 110 个；`dispatch_gemv_stream` 里
`VLLM_FP8_EMU_GEMV_STREAM_RW(MS, PK, EXACT)` 宏要扩成带 `CPL/CH` 的版本，**只在 RW=1 时**
展开新组合，其余走今天的宏。

### 5.5 组合与判据

`MS∈{4,8} × CPL2 × CHAINS2 × PK2` = 16 个组合（其中 2 个是今天的基线），全部由 WP-E 的
`set_gemv_arm` 在**同一进程内**切换，不用重编、不用重启：

```bash
.venv/bin/python tools/dcu/gemv_shape_sweep.py --so .s103/arms/build_shape/_rocm_C.abi3.so \
  --shapes mlp.gate_up,mlp.down,gdn.in_qkvz,fa.qkv,gdn.out,fa.o --ms 4,8 \
  --arms "cpl=1,ch=1,pk=0" "cpl=1,ch=4,pk=0" "cpl=2,ch=4,pk=0" \
         "cpl=1,ch=4,pk=1" "cpl=2,ch=4,pk=1" \
  --out runs/shape-adapt-20261117/wpC.json
```

**go**：M=4 合计 ≥550 GB/s（22.4 ms）；**excellent**：≥650（19.0 ms）。
M=8 的 go 线 ≥450（27.4 ms）——它只决定 **k=4 / c=2 支线**是否还有意义，不达标不算主 WP 失败
（主判定只看 M=4；M=8 只放宽 `MS=8` 的实例化，不动 k=3 生产）。
**stop**：M=4 的所有组合 <480（25.7 ms）→ 触发 §9 熔断，转 §5.6。

### 5.6 可选支线（不进本 WP 的 DOD）

| 支线 | 触发条件 | 预估 | 代价 |
|---|---|---|---|
| `A_SRC=l2`（A 走 global/L2，避开 LDS 4-way 冲突） | A1 是主项 | +5–10% | 已存在（`WA_L2`），扩到 stream_block 约 20 行 |
| `int8 dot4`（`v_dot4_i32_i8`，权重预转 int8） | A2+A3 ≥60% | MAC 4×/instr | 复用 S99 int8 PC 权重；独立立项 |

---

## 6. WP-D：fp16 lm_head M≤8（1 天，可并行）

### 6.1 现状与漏洞

- M=1：`fp16_gemv_stream_m1`（32 B/lane）1.60 ms / 793 GB/s —— 已贴顶。
- M≥2：trace 里同一份 1.27 GB 被读约 3 遍 = **6.0–6.5 ms**：≈1.9 次全量
  `fp16_gemv_stream_m1`（1.60 ms/次）+ 1 次小头（0.08 ms）+ `vllm::rocm_unquantized_gemm`
  （Triton，3.04 ms，grid 1940×128 = M=2 × 124160/128）与一次 0.39 ms 的小 GEMM。
  逐事件：`fp16_gemv_stream_m1` 26 次全量 + 14 次小头 / 14 步；`triton_matmul` 每步 2 次。
- 结论：**没有 M-flat 的 fp16 GEMV**，M≥2 退回通用 GEMM。

### 6.2 新算子

```cpp
// csrc/rocm/ops.h + torch_bindings.cpp
// fp16_gemv_stream_mn(Tensor x[M,K] fp16, Tensor w[N,K] fp16, Tensor? bias) -> [M,N]
template <int PF, int MS, int RW, typename T>
__global__ void fp16_gemv_stream_mn_kernel(
    const uint8_t* a, const uint8_t* w, const T* bias, T* out,
    int M, int N, int K, int64_t w_stride, int rows);

// 每 lane 32 B W（2 个 uint4，沿用 m1 的映射），A 按 slice 放 LDS：
//   sA[MS][kStreamSlice]  fp16  （MS=8, slice=1024 → 16 KiB）
// 每 slice：stage MS*128 个 uint4 → sync → 每 rr,q 取 W → for m: 8 dot2 → acc[m][rr]
// 归约：对每个 (rr,m) 做 64 lane shfl
```

`smem = MS * kStreamSlice * 2 B`（MS=2/4/8 → 4/8/16 KiB）；PF=2、RW=1、T=Half 的实例化。
K%128==0、N≥2048、M≤8、contiguous、fp16 全为入口 `TORCH_CHECK`。

### 6.3 路由（先定位再改）

1. **定位**（0.5 h）：`torch.profiler(record_shapes=True)` 抓一步，确认 3.04 ms 的
   `rocm_unquantized_gemm` 调用者。当前证据指向 MTP 的 `compute_logits` →
   `LogitsProcessor._get_logits` → `_apply_head` → `lm_head.quant_method.apply`。
2. **通用钩子**：在 `vllm/model_executor/layers/logits_processor.py::_apply_head` 里，
   `quant_method.apply` 之前加：

```python
if (
    envs.VLLM_DCU_FP16_GEMV_MN
    and hidden_states.dtype == torch.float16
    and hidden_states.shape[0] <= 8
    and lm_head.weight.dtype == torch.float16
    and lm_head.weight.shape[0] >= 2048
    and lm_head.weight.shape[1] % 128 == 0
    and hasattr(torch.ops._rocm_C, "fp16_gemv_stream_mn")
    and isinstance(
        lm_head.quant_method,
        (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
    )
):
    logits = torch.ops._rocm_C.fp16_gemv_stream_mn(
        hidden_states, lm_head.weight, embedding_bias)
```
   失败/不满足条件回落原路径（一行 `else`）。**不动采样语义**（只替换 projection）。
3. **M=1 也走 mn**（MS=1 实例化）以去掉两条代码路径；M=1 的数值与今天逐位一致
   （同一 dot2 顺序、同一 lane 映射）。
4. `vllm/envs.py` 新增 `VLLM_DCU_FP16_GEMV_MN: bool = False` 与 lambda 解析；
   `serve_deploy.sh` 在 WP-F 验收后置 1。

### 6.4 判据

- 微测：M=4 的 lm_head shape（124160×5120）≤1.9 ms（一次读数）；M=8 ≤2.2 ms。
- 服务：lm_head 段 6.0–6.5 → ≤2.2 ms/步（profiler 口径），step −≥3.5 ms。
- 数值：greedy parity（同 prompt 输出逐 token 对照，允许 fp16 1 ulp 引起的分叉按 S46 协议披露）；
  accept 长度不变（±0.05）。

---

## 7. WP-E：派发表与旋钮（0.5 天）

### 7.1 目标派发表（TP=2 生产分片；TP=4 括号内为分片后值）

| 形状类 | (N,K) TP2 | 每步 | M | 内核 | rows | lane | 备注 |
|---|---|---:|---:|---|---:|---:|---|
| MLP gate_up | 17408×5120 | 64 | 1 | wholea_m1 CPL2/4 | 2 | 32/64 B | |
| | | | 2–4 | stream_block CPL2/CH/PK（MS=4） | 4 | 32 B | 生产 M=4 |
| | | | 5–8 | stream_block CPL2/CH/PK（MS=8） | 4 | 32 B | k=4 / c=2 |
| MLP down | 5120×8704 | 64 | 1 | stream_m1 CPL2/4 | 1 | 32/64 B | |
| | | | 2–4 | stream_block | 2 | 32 B | |
| GDN in_qkvz | 8192×5120 | 48 | 1 | wholea_m1 | 2 | 32 B | |
| FA qkv | 7168×5120 | 16 | 1 | wholea_m1 | 2 | 32 B | |
| GDN out / FA o / mtp.o | 5120×3072 | 65 | 1 | wholea_m1 CPL2 | 4 | 32 B | |
| MTP q/gate_up/down | — | 4 | 1 | 同大类 | — | — | calls=1，不特化 |
| lm_head | 124160×5120 fp16 | 2–3 | ≤8 | fp16_mn | 2 | 64 B | WP-D |

`rows = clamp(16384/K, 1, 8)` 且必须整除 `block_n`（128）；`CPL = 4 if K≥4096 else 2`（cpb 整除门优先）。

> **回 TP=4 的分片**（若 S101 的 TP=2 决策回退）：`gate_up 8704×5120`、`down 2560×8704`、
> `in_qkvz 4096×5120`、`qkv 3584×5120`、`o/out 2560×3072`、`lm_head 62080×5120`。
> 规则不变，但 `N` 减半会让 CTA 数减半（`down` 只有 2560 块），`rows` 需再降一档（K=8704 → 1 不变；
> K=3072 的 `o/out` 从 rows=4 改 2），这条在 WP-E 的扫描里加一列 TP=4 验证。

> `rows=1` 时 `nt=64`（单 warp 组）。若探针显示占用不足（M=1 的 `down` 只有 8.5 KiB/CTA），
> 改 `rows=2, nt=128`（17 KiB/CTA）再测一档——两档都在 §5 的组合扫描里，不另开 WP。

### 7.2 旋钮与 A/B 钩子

| 旋钮 | 值 | 默认 | 作用 |
|---|---|---|---|
| `VLLM_DCU_FP8_GEMV_CPL` | 1/2/4 | 1 | lane 宽 |
| `VLLM_DCU_FP8_GEMV_CHAINS` | 1/4 | 1 | dot2 链数（仅 MS=4,RW=1） |
| `VLLM_DCU_FP8_GEMV_PK` | 0/1 | 0 | M=4 的 fp16 双链 |
| `VLLM_DCU_FP8_GEMV_SHAPE_CFG` | 0/1 | 0 | `rows(K)` 规则 |
| `VLLM_DCU_FP16_GEMV_MN` | 0/1 | 0 | lm_head M≤8 |
| `_rocm_C.set_gemv_arm(rows, nt, cpl, chains, pk)` | — | 不调用 | 进程内 A/B（探针/测试专用）；`-1` = auto |

`set_gemv_arm` 是**唯一**让上述组合在单进程内切换的方式（env 是 static 解析）。实现：

```cpp
struct GemvArm { int rows = -1, nt = -1, cpl = -1, chains = -1, pk = -1; };
GemvArm& gemv_arm() { static GemvArm a; return a; }   // decode 单线程派发，无锁

void set_gemv_arm(int64_t rows, int64_t nt, int64_t cpl, int64_t chains, int64_t pk) {
  TORCH_CHECK(rows <= 0 ||
                  (rows <= 64 && nt >= 64 && nt <= 512 && nt % 64 == 0),
              "set_gemv_arm: rows in 1..64, nt in {64,128,256,512}");
  TORCH_CHECK(cpl <= 1 || cpl == 2 || cpl == 4, "set_gemv_arm: cpl in {1,2,4}");
  TORCH_CHECK(chains <= 1 || chains == 4, "set_gemv_arm: chains in {1,4}");
  TORCH_CHECK(pk == -1 || pk == 0 || pk == 1, "set_gemv_arm: pk in {0,1}");
  gemv_arm() = {int(rows), int(nt), int(cpl), int(chains), int(pk)};
}
```

覆盖优先级：**`set_gemv_arm` > env > auto**。`stream_block_select` 与各 `dispatch_*` 在算完
默认值后叠加覆盖（越界/不整除时忽略覆盖并 warn once）。因此探针可以在一个进程里先 `set_gemv_arm`、
再反复调用同一个 op，不必为每个组合重启。

### 7.3 默认不变证明

`SHAPE_CFG=0`、`CPL=1`、`CHAINS=1`、`PK=0`、`MN=0`、`set_gemv_arm` 未调用时：
- `stream_block_select` 走原分支；
- 模板参数补 1 的新分支等价于原代码（同一表达式）；
- 用 §8.3 的"逐位对照"验证：同一输入下输出 `torch.equal` 为真（fp16 输出）或 `max|Δ|=0`（fp32）。

---

## 8. WP-F：构建、换装、验收（1 天）

### 8.1 新构建脚本 `.s103/build.sh`

`.s99/build.sh` 的副本，只改三处：**重编 `fp8_emu_gemm.hip`**、**透传 `EXTRA_DEFINES`**、
**加 ABI 符号门**。完整脚本：

```bash
#!/usr/bin/env bash
# S103: _rocm_C with the shape-adapted decode GEMV.
# Derived from .s99/build.sh; differences:
#   * fp8_emu_gemm.hip is recompiled from the tree (S99 linked .s89/arms/fp8_emu.hip.o),
#   * EXTRA_DEFINES goes to that TU only (WP-A kill switches),
#   * the symbol gate checks the S103 ABI marker.
#   OUT=.s103/arms/build_shape bash .s103/build.sh
set -euo pipefail
REPO=/home/lyh/z100-vllm
OUT=$(readlink -m "${OUT:-$REPO/.s103/arms/build_shape}")
EXTRA_DEFINES=${EXTRA_DEFINES:-}
S56=$REPO/.s56/rocm_c_rebuild
B=/mnt/game/port/build-sync/temp
DTK=/mnt/game/host-runtime/dtk2604
TORCH=$REPO/.venv/lib/python3.10/site-packages/torch
ATTN_SRC=$REPO/.s97/arms/phsr.hip
mkdir -p "$OUT"

get() { grep -m1 "^  $1 = " "$S56/stmt.txt" | sed "s/^  $1 = //"; }
rebase() {
  printf '%s' "$1" | sed 's/\\//g; s/"//g' \
    | sed "s|/usr/local/lib/python3.10/dist-packages/torch|$TORCH|g" \
    | sed "s|/opt/dtk-26.04-DCC2602-0317|$DTK|g" \
    | sed "s|/opt/dtk/hip/lib/libgalaxyhip.so.5.2.26105.2065-3f2faa34|$DTK/hip/lib/libgalaxyhip.so.5|g" \
    | sed "s|/opt/dtk/|$DTK/|g" \
    | sed "s|/src/csrc/dtk_rocprim_compat.h|$REPO/csrc/dtk_rocprim_compat.h|g"
}
DEFINES=$(get DEFINES | sed 's/GOOGLE_GLOG_DLL_DECL=""/GOOGLE_GLOG_DLL_DECL=/g')
FLAGS=$(rebase "$(get FLAGS)")
INCLUDES=$(rebase "$(get INCLUDES)" | sed "s|-I/mnt/game/port/build-sync/temp/csrc|-I$REPO/csrc -I/mnt/game/port/build-sync/temp/csrc|")
INCLUDES="$INCLUDES -isystem $S56/sysroot/usr/include"
LINK_FLAGS=$(rebase "$(get LINK_FLAGS)")
LINK_LIBRARIES=$(rebase "$(get LINK_LIBRARIES)" \
  | sed 's|/usr/lib/x86_64-linux-gnu/libglog.so.0.4.0||' \
  | sed 's|/usr/lib/x86_64-linux-gnu/libgflags.so.2.2.2||' \
  | sed 's|/usr/lib/x86_64-linux-gnu/libunwind.so$|/usr/lib/x86_64-linux-gnu/libunwind.so.8|' \
  | sed 's|/usr/lib/x86_64-linux-gnu/libunwind.so |/usr/lib/x86_64-linux-gnu/libunwind.so.8 |' \
  | sed 's|/usr/lib/x86_64-linux-gnu/librt.so$|/usr/lib/x86_64-linux-gnu/librt.so.1|' \
  | sed 's|/usr/lib/x86_64-linux-gnu/librt.so |/usr/lib/x86_64-linux-gnu/librt.so.1 |')
LINK_PATH=$(rebase "$(get LINK_PATH)")
cd "$B"
SERVE_ENV=$REPO/runs/prefill-lctx/incident/serve.environ.txt
if [ -f "$SERVE_ENV" ]; then
  for _v in C_INCLUDE_PATH CPLUS_INCLUDE_PATH; do
    _val=$(grep -m1 "^$_v=" "$SERVE_ENV" | cut -d= -f2- || true)
    [ -n "$_val" ] && export "$_v=$_val"
  done
fi

echo "[s103] torch_bindings.cpp"
$DTK/llvm/bin/clang++ $DEFINES $INCLUDES $FLAGS \
  -o "$OUT/torch_bindings.cpp.o" -x c++ -c "$REPO/csrc/rocm/torch_bindings.cpp"
echo "[s103] w8a8_sdot4.hip"
$DTK/llvm/bin/clang++ $DEFINES $INCLUDES $FLAGS \
  -o "$OUT/w8a8_sdot4.hip.o" -x hip -c "$REPO/csrc/rocm/w8a8_sdot4.hip"
echo "[s103] sdot4_pc.hip"
$DTK/llvm/bin/clang++ $DEFINES $INCLUDES $FLAGS \
  -o "$OUT/sdot4_pc.hip.o" -x hip -c "$REPO/csrc/rocm/sdot4_pc.hip"
echo "[s103] fp8_emu_gemm.hip (dequant_hip transform) ${EXTRA_DEFINES}"
# 树的 .hip 是 gfx906 relink 源，但 fp8_dequant.cuh 引 CUDA 头；relink TU
# 换成 hipify 孪生头（同代码、hip include）——S89/S99 生产对象同款转换。
sed 's|#include "rocm/fp8_dequant.cuh"|#include "rocm/fp8_dequant_hip.cuh"|' \
  "$REPO/csrc/rocm/fp8_emu_gemm.hip" > "$OUT/fp8_emu_gemm.relink.hip"
$DTK/llvm/bin/clang++ $DEFINES $INCLUDES $FLAGS $EXTRA_DEFINES \
  -o "$OUT/fp8_emu.hip.o" -x hip -c "$OUT/fp8_emu_gemm.relink.hip"
echo "[s103] attn $ATTN_SRC"
$DTK/llvm/bin/clang++ $DEFINES $INCLUDES $FLAGS \
  -o "$OUT/attn_inner_variant.hip.o" -x hip -c "$ATTN_SRC"

echo "[s103] linking"
$DTK/hip/bin/hipcc_cmake_linker_helper $DTK/llvm/bin \
  $LINK_FLAGS \
  "$OUT/w8a8_sdot4.hip.o" \
  "$OUT/fp8_emu.hip.o" \
  "$B/CMakeFiles/_rocm_C.dir/csrc/rocm/bf16_emu_gemv.hip.o" \
  "$B/CMakeFiles/_rocm_C.dir/csrc/rocm/attention.hip.o" \
  "$OUT/torch_bindings.cpp.o" \
  "$B/CMakeFiles/_rocm_C.dir/csrc/rocm/attnd_inner.hip.o" \
  "$OUT/attn_inner_variant.hip.o" \
  "$OUT/sdot4_pc.hip.o" \
  -o "$OUT/_rocm_C.abi3.so" $LINK_PATH $LINK_LIBRARIES -shared

echo "[s103] verify"
n=$(strings "$OUT/_rocm_C.abi3.so" | grep -c "int8_pc" || true)
m=$(strings "$OUT/_rocm_C.abi3.so" | grep -c "VLLM_GEMV_SHAPE_ABI=3" || true)
echo "[s103] int8_pc=$n  shape_abi=$m"
[ "$n" -ge 1 ] || { echo "[s103] FATAL: int8_pc symbols missing" >&2; exit 1; }
[ "$m" -ge 1 ] || { echo "[s103] FATAL: S103 ABI marker missing" >&2; exit 1; }
md5sum "$OUT/_rocm_C.abi3.so"
```

ABI 标记（放在 `fp8_emu_gemm.*` 的匿名 namespace 外，`used` 防裁剪）：

```cpp
__attribute__((used)) const char kVllmGemvShapeAbi[] = "VLLM_GEMV_SHAPE_ABI=3";
```

**这行是 WP-A 的第 0 步**：先把它加进 `.hip`/`.cu`，否则第一次 `build.sh` 会被符号门拦下
（故意设计——防"忘了重编 fp8_emu 就换装"）。基线臂也要带这行，四个 WP-A 臂的 ABI 串必须一致。

> 若 `fp8_emu.hip.o` 编译超 10 min，先只加 WP-B 的 CPL 实例化，WP-C 实例化另起一臂；
> 单 TU 的模板数受控是硬约束（§4.5/§5 的"只特化生产几何"就是为此）。
>
> `.s*/` 被 `.gitignore` 忽略：本轮已按上文生成可执行的 `.s103/build.sh`（`bash -n` 通过），
> 但它不进 git；脚本的权威文本就是本节，轮次目录被清理时按这里重建。

### 8.2 双源同步检查

```bash
# .cu 是 CMake/上游源，.hip 是 gfx906 relink 源；两者逐 hunk 同步
grep -n "CPL\|CHAINS\|set_gemv_arm" csrc/rocm/fp8_emu_gemm.cu | wc -l
grep -n "CPL\|CHAINS\|set_gemv_arm" csrc/rocm/fp8_emu_gemm.hip | wc -l   # 应相等
```
已知差异（不要"修正"）：include 段、`hipLaunchKernelGGL` vs `<<<>>>`、`hipDeviceProp_t_v2`。

### 8.3 换装与服务验收

```bash
# 1) 导入与符号门
.venv/bin/python -c "import vllm, vllm._C, vllm._rocm_C; print('IMPORT_OK')"
strings .s103/arms/build_shape/_rocm_C.abi3.so \
  | grep -oE '(hipv[0-9]+-)?amdgcn-amd-amdhsa--gfx[0-9a-z]+' | sort -u

# 2) 逐位对照（默认路径必须与生产一致）
#    注意：软链是进程级生效；换链后若生产 unit 意外重启，它会加载新 .so。
#    做法：A/B 窗口内先 `systemctl stop z100-vllm-mtp2`（或接受该风险并同时记 MainPID）。
ln -sfn /home/lyh/z100-vllm/.s103/arms/build_shape/_rocm_C.abi3.so vllm/_rocm_C.abi3.so
.venv/bin/python -m pytest tests/kernels/quantization/test_gfx906_fp8_emu.py -q

# 3) 服务（空闲卡 2/3，独立端口/缓存根）
sudo -n systemd-run --unit=z100-s103 --uid=lyh --gid=lyh \
  -p MemoryMax=18G -p MemorySwapMax=32G -p Nice=5 \
  bash runs/diag-tp2-decode-20261117/launch_tp2_diag.sh
.venv/bin/python runs/diag-tp2-decode-20261117/probe_tp2_decode.py \
  --base http://127.0.0.1:8002 --prompt-tok 512 --gen 128 --reps 3 \
  --out runs/shape-adapt-20261117/bench_c1.json
```

**服务门**（同窗口、同 prompt、N≥2 boot）：

| 指标 | 门 |
|---|---|
| step p50（512 / 32k） | −≥3%（目标 −15% 以上） |
| TPOT p50 / p99 | 不劣化 >2% |
| accept 长度 | ±0.05 |
| 200 步 | 0 crash、0 IMA、`/health` 200 |
| greedy parity | 无乱码/重复；分叉按 S46 协议披露 |
| c=2 | 聚合 tok/s 不回退 |

### 8.4 k 复扫（WP-F 最后一步，可能改 `SPEC_SET`）

```bash
for k in 3 4 5; do
  sudo -n systemd-run --unit=z100-k$k --uid=lyh --gid=lyh -p MemoryMax=18G \
    -p MemorySwapMax=32G -p Nice=5 -E K=$k bash runs/k-sweep-20261117/launch_k.sh
  until [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8002/health)" = 200 ]; do sleep 5; done
  .venv/bin/python runs/k-sweep-20261117/bench_k.py --k $k \
    --short-file runs/k-sweep-20261117/prompt_short.txt \
    --long-file /mnt/game/tp2test/prompt_8k.txt \
    --out runs/shape-adapt-20261117/bench-k$k.json
  sudo -n systemctl stop z100-k$k
done
```

判据：M=5/6 的 step 不再出现 +49% 悬崖（现在的悬崖是"M≥5 掉出快路"），
若 k=4 的 `tok/step` 提升 ≥0.4 且 step 增幅 <15%，才动 `SPEC_SET` 与 capture sizes。

### 8.5 回滚

```bash
ln -sfn /home/lyh/z100-vllm/.s99/arms/build_pc/_rocm_C.abi3.so vllm/_rocm_C.abi3.so
bash start.sh restart
```

`DEPLOY` §4 回滚表追加一行（S103 / md5）；`.s103/arms/build_<wp>/` 保留到下一轮清理。

---

## 9. 风险与熔断

| 风险 | 触发 | 处置 |
|---|---|---|
| 模板爆炸 | `fp8_emu.hip` 编译 >10 min 或 `.so` >250 MB | 砍非生产 MS/RW 的 CPL 实例；只保 `MS=4,RW=1` |
| CHAINS 反降 | 4 链比 1 链慢 | 保持 CHAINS=1，转 PK 臂 |
| PK 数值超门 | `max\|Δ\| >1e-3` 或 NaN | 弃 PK，保留 CHAINS/CPL |
| 服务端被框架开销吃掉 | 微测 +20% 但 step −<1% | 按 AGENTS §6 记"被框架抵消"，不采纳 |
| 长上下文摊薄 | 128k 增益 <短档 60% | 分档报数，不宣称全局 |
| **熔断** | WP-A 全臂 <15% 且 WP-C 最好 <480 | 停 C，转 D + `int8 dot4` 立项；B 仍可上 |

---

## 10. 测试清单（每个 WP 必须齐）

| 测试 | 文件 | 断言 |
|---|---|---|
| CPL 数值（M=1，K=3072/5120/8704，N 尾） | `test_gfx906_fp8_emu.py` 新 `..._cpl_m1` | fp16 1e-3 / fp32 1e-5 |
| CPL 数值（M=4，生产 6 shape） | 新 `..._cpl_m4` | 同上 |
| CHAINS/PK 数值（M=4） | 新 `..._chains_pk` | 1e-3 + inf/NaN 扫描 |
| `set_gemv_arm` 覆盖生效/越界拒绝 | 新 `test_set_gemv_arm_*` | 抛错/回 auto |
| 默认逐位不变 | 新 `test_default_arm_bitwise_vs_baseline` | `torch.equal`（fp16）/ `max\|Δ\|=0`（fp32） |
| fp16 M≤8 | 新 `test_fp16_gemv_mn_matches_mm` | 1e-3（fp16） |
| 回退路径 | 现有 `m8_large_k_falls_back` | 保持绿 |
| 探针 | `tools/dcu/gemv_shape_sweep.py` | 每 shape rel_err <1e-3 |

---

## 11. 一页命令速查

```bash
cd /home/lyh/z100-vllm && export DTK_ROOT=/mnt/game/host-runtime/dtk2604 && source tools/dcu/env.sh
export HIP_VISIBLE_DEVICES=2 HSA_FORCE_FINE_GRAIN_PCIE=1

# 建一臂
OUT=.s103/arms/build_shape bash .s103/build.sh

# 形状扫描（单进程切 arm）
.venv/bin/python tools/dcu/gemv_shape_sweep.py --so .s103/arms/build_shape/_rocm_C.abi3.so \
  --shapes all --ms 1,2,4,8 --arms "cpl=2,ch=4,pk=0" --out runs/shape-adapt-20261117/sweep.json

# 数值
.venv/bin/python -m pytest tests/kernels/quantization/test_gfx906_fp8_emu.py -q

# 服务
bash runs/diag-tp2-decode-20261117/launch_tp2_diag.sh   # 或 systemd-run 包一层
```

---

## 12. 与计划和天花板的关系（防走偏）

- **不追 905**：905 是 64 B/lane 纯读；本文的 M=4 目标 550–650（22.4–19.0 ms）来自 §3.5 的
  分项地板，其中 550 只需"消掉 2.5× 的依赖/占用差"，650 需要 PK 或更好的在飞负载。
- **不复活 variant 2**：整块 A 进 LDS + K-outer 换序在 K=8704 超门且实测 111 GB/s；本文的
  `CPL/CHAINS` 都在现有 slice 结构内，`stream_block_select` 的 LDS 门保持为最后防线。
- **不推翻 S91**：S91 证伪的是 attention 的"算完等取数"；本文打的是 GEMV 的指令依赖与
  访问粒度，两者不冲突。
- **收益必须落到服务级**：任何一 WP 若微测过门但 step 无变化，按 AGENTS §6 记为"被框架抵消"，
  不进生产。
