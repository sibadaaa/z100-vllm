# runs/s119-m0 — S119 产物与复现入口

设计/施工：[`docs/design/z100/s119-m0-calibration/`](../../docs/design/z100/s119-m0-calibration/)
（DESIGN.md v2 + BUILD-PLAN.md v2）。结果：
[`docs/result/z100-s119-result.md`](../../docs/result/z100-s119-result.md)。
本目录是 1CAT M0 的原始证据：**所有数字都由这里的脚本产生，报告只做引用**。

本目录被 `.gitignore` 的 `runs/` 覆盖，S119 相关文件用 `git add -f` 入库
（先例：S34/S38 产物、`runs/conc-tp4-20261122/probe_conc.py`）。三份大日志
（`wp2_prof_arm.log` / `wp2_trace_eager.log` / `wp2_trace.log`）只入库
`logs/*.excerpt.log` 的决策相关行——正文是重复的 triton/inductor 警告。

## 交付表（先看这两个）

| 文件 | 内容 |
|---|---|
| `CALIBRATION.md` | **T1/T2/T3/T4 四张交付表** + 执行偏差 + 验收 |
| `t1_table.py` / `.txt` | 腿/rest/step（三种腿口径）、C=8 trace 分解、M=32 call 表证据 |
| `t2_accept.py` / `.txt` | (k=3, prompt 类, M 面) 接受长度矩阵 |
| `t3_root.py` / `.txt` | 缓存根预注册判据 + g2/fresh/g2 三轮 + 同根对照 |
| `leg_callmodel.py` / `.txt` | M=32 的 call 表 vs trace 调用数分析 |
| `wp6_accept.py` / `.txt` | WP6 验收（导入三个已交付模型，不重写） |

## 探针与原始数据

| 文件 | WP | 内容 |
|---|---|---|
| `prompts_text.txt` | WP0 | 8 条中英混合文本 prompt（1608–1842 token，sha256 `63d52ac6…`） |
| `wp1_micro.sh` | WP1 | 微测包装器：一个生产 env 快照（STREAM_ROWS=4 / ROWS_HI=1 / MAX_M=16 / CPB_SHIFT=1 / SPLIT=1 / SPLIT_MAX_M=16）下跑 2 reps |
| `wp1_env.txt` | WP1 | 该窗口的 `.so` 路径/md5 与全部 `VLLM_DCU_*` |
| `bw_tiled_prod_rep{1,2}.json/.log` | WP1 | M=1..40 逐 shape tiled 腿（7 shape × 8 M） |
| `split_m16_prod_rep{1,2}.json/.log` | WP1 | SPLIT=1 路由的 M=16 腿（含 G1 逐位门） |
| `rows{4,8}_m1_8_prod_rep{1,2}.json/.log` | WP1 | M≤8 快路两种 rows 几何 |
| `step_prod.json` | WP2 | 生产态 C=1/2/4/8 服务 step（2 reps） |
| `amatrix_text_split.json` | WP3 | 文本 prompt 面（SPLIT=1） |
| `m16_tiled_{ids,text}.json` | WP3 | M=16 tiled 面（SPLIT=0 往返），S121 前置数 |
| `root_{g2a,fresh,g2b}.json` | WP4 | 缓存根三轮交替（各 3 reps） |
| `wp3wp4.sh`、`wp4_roots.sh`、`wp*.log` | WP3/WP4 | 冷启窗口脚本与日志（`tp4-prod.conf.orig` 是开工前的 drop-in 备份） |
| `wp2_*.sh`、`wp2_bareprof.py`、`logs/` | WP2 | 服务 profiler 的三次失败尝试（不要重复） |

## 复现

```bash
python3 runs/s119-m0/t1_table.py    # -> t1_table.txt
python3 runs/s119-m0/t2_accept.py   # -> t2_accept.txt
python3 runs/s119-m0/t3_root.py     # -> t3_root.txt
python3 runs/s119-m0/wp6_accept.py  # -> wp6_accept.txt
```

`t2_accept.py` / `t3_root.py` 直接读上面的 JSON；`t1_table.py` 另外读
`runs/conc-tp4-20261122/trace_c8_rank0.json` 与
`/mnt/game/s30c-prof/conc8ms32_rank0.*.pt.trace.json.gz`（S117 同形状生产 trace）。
