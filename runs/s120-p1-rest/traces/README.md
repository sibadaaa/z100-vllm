# S120 profiler traces

四个 rank 的 torch-profiler trace（gzip JSON）是二进制证据。**入库 rank0 一份**
（`attribute_rest.py` 的输入，本目录下那份），其余三个 rank 留
`/mnt/game/s120-prof/` 不入库——与本仓库 `*.gz` 不跟踪的惯例一致，也避免
一次 commit 塞 1.6 MB 二进制。路径与校验：

```
/mnt/game/s120-prof/s120p1_rank0.1795430794340018106.pt.trace.json.gz   546430 B
/mnt/game/s120-prof/s120p1_rank1.1795430794307666487.pt.trace.json.gz   544963 B
/mnt/game/s120-prof/s120p1_rank2.1795430794313195371.pt.trace.json.gz   545884 B
/mnt/game/s120-prof/s120p1_rank3.1795430794307663337.pt.trace.json.gz   547540 B
```

rank0 的 md5 **`ef39a38322e5899422737bd94e34157d`**（入库的那份，546430 B）；
rank1–3 的 md5 分别是 `f6b42f76…` / `fa64d575…` / `c66de6de…`（不入库）。

## 重新生成

配方见 [`profiler_recipe.md`](../profiler_recipe.md)；一键脚本
[`wp_p_prof.sh`](../wp_p_prof.sh)（`bash wp_p_prof.sh 1`）。要点：

1. 硬停生产单元 + 所有 `VLLM::Worker` + 核验 8003 端口空（缺一不可）；
2. `DTK_ROOT=/mnt/game/host-runtime/dtk2604; . tools/dcu/env.sh`（否则
   `import torch` 死于 `libgalaxyhip.so.5`）；
3. 全新缓存根冷启（实测 346 s），生产图配置不动；
4. 渲染后生产 argv 追加
   `--profiler-config='{"profiler":"torch","torch_profiler_dir":"/mnt/game/s120-prof","torch_profiler_with_stack":false}'`；
5. C=8 波次内 `POST /start_profile {"profile_prefix":"s120p1","max_iterations":8}`
   （**禁** `POST /stop_profile`，DEPLOY §五 ban）。

## 用它做什么 / 不做什么

| 用途 | 可用 |
|---|---|
| kernel 级分解（`attribute_rest.py` 的输入口径） | ✅ 8 个 annotated step 完整 |
| 服务级 step / agg / 接受长度 | ❌ autostop 收尾后该臂开始吐非法 token id（`invalid token id: 4294967296`），probe 挂死 |
| 数值门（greedy md5） | ❌ 同上 |

副作用发生在 trace 落盘**之后**，不影响分解；但下一轮若需要 kernel trace，
仍必须换一条新的瞬态臂，不能"同一臂先测 step 再打 trace"。
