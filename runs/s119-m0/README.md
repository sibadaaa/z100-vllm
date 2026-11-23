# runs/s119-m0 — S119 产物与复现入口

设计/施工：[`docs/design/z100/s119-m0-calibration/`](../../docs/design/z100/s119-m0-calibration/)
（DESIGN.md v2 + BUILD-PLAN.md v2）。本目录是 1CAT M0 的原始证据：
**所有数字都由这里的脚本产生，报告只做引用**。

本目录被 `.gitignore` 的 `runs/` 覆盖，S119 相关文件用 `git add -f` 入库
（先例：S34/S38 产物、`runs/conc-tp4-20261122/probe_conc.py`）。

| 文件 | WP | 内容 |
|---|---|---|
| `prompts_text.txt` | WP0 | 8 条中英混合文本 prompt（1608–1842 token，sha256 `63d52ac6…`），WP3 文本面的输入 |
| `wp1_micro.sh` | WP1 | 微测包装器：一个生产 env 快照（STREAM_ROWS=4 / ROWS_HI=1 / MAX_M=16 / CPB_SHIFT=1 / SPLIT=1 / SPLIT_MAX_M=16）下跑 2 reps |
| `wp1_env.txt` | WP1 | 该窗口的 `.so` 路径/md5 与全部 `VLLM_DCU_*`，微测口径的可审计快照 |
| `bw_tiled_prod_rep{1,2}.json/.log` | WP1 | M=1..40 逐 shape tiled 腿（7 shape × 8 M） |
| `split_m16_prod_rep{1,2}.json/.log` | WP1 | SPLIT=1 路由的 M=16 腿（含 G1 逐位门） |
| `rows{4,8}_m1_8_prod_rep{1,2}.json/.log` | WP1 | M≤8 快路两种 rows 几何 |
