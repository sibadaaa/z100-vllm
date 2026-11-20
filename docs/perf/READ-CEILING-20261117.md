# 读带宽 905 GB/s 路径复测（2026-11-17）

## 问题

“每 lane 4 条独立 load + 窗口计时、避免 launch gap”能否复现 905 GB/s？
原 `.s38/bw_ceiling.py` 的 `read4x` 默认配置今天只有 823，需要判断是路径本身
不成立，还是配置没调对。

## 设置

- GPU3 空闲（在役服务在 0/1，TP=2），Z100L，60 CU，8 MiB L2。
- runtime `/mnt/game/host-runtime/dtk2604`，torch 2.11.0，triton 3.8.0。
- 1 GiB fp16 工作集；30 rep 放在一对 event 之间（窗口计时），8 rep warmup。
- 脚本：`tools/dcu/read_ceiling_sweep.py`。
- 正确性：每个配置的 per-block sum 汇总与 `x.sum(fp32)` 对拍，相对误差 ~1e-7。

## 结果（GB/s，窗口计时）

| kernel | BLOCK | warps | grid | GB/s | ms |
|---|---:|---:|---:|---:|---:|
| read1 | 4096 | 4 | 131072 | 904.7 | 1.187 |
| read1 | 2048 | 4 | 262144 | 905.0 | 1.186 |
| read1 | 8192 | 8 | 65536 | 907.9 | 1.183 |
| read4 | 512 | 4 | 262144 | 909.2 | 1.181 |
| read4 | 1024 | 4 | 131072 | 908.9 | 1.181 |
| **read4** | **1024** | **8** | **131072** | **909.6** | **1.180** |
| read4 | 2048 | 8 | 65536 | 909.2 | 1.181 |
| read4 | 4096 | 4 | 32768 | 821.0 | 1.308 |
| read4 | 4096 | 8 | 32768 | 888.8 | 1.208 |

## 观察

1. **905 可复现，墙在 905–910**。最好 909.6 GB/s = 1024 的 88.8%，与
   S38 的 904.7/888.6 同量级。
2. **4 条独立 load 本身不是问题，配置才是**。原脚本 `read4 BLOCK=4096`
   用默认 4 warps：每 CTA 32 KiB、只有 32768 CTA，掉到 821。改成
   `BLOCK=1024, warps=8`（8 KiB/CTA、131072 CTA）回到 909.6。每 CTA
   8–16 KiB、≥65536 CTA 是达峰区间；32 KiB/CTA 损失 2–10%。
3. **S38 的 888.6 对应今天的 `read4 4096/8`（888.8）**，不是 4096/4。
   历史数字与今天不矛盾，是默认 warps/codegen 差异。
4. **口径限制**：这是 64 B/lane 连续读（read1）或 4 条独立流（read4）的
   纯读上限。GEMV 的 16 B/lane 形状仍是 ~700–783（S39 mode 6 = 782.7），
   不能把 909 直接套到 GEMV。要抬 GEMV，得改访问粒度/布局，而不是只加
   load 条数。

## 产物

- `tools/dcu/read_ceiling_sweep.py`：可复现的 sweep。
- 本文件：结果与口径。
- 历史对照：`.s39/ceiling-probe.md`、`docs/perf/data/archive/s38-bw-ceiling.txt`。
