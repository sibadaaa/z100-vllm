---
name: dcu-xprof
description: Profile Hygon DCU (gfx906 / Z100) with the DAS performance tools installed in /opt/dtk — xprof/xprof-dev for per-kernel PMC counters, derived metrics (GPUBusy, MemUnitBusy, FetchSize, WriteSize, L2CacheHit, LDSBankConflict), sections and .perf capture; xsys for HIP/HSA/kernel-dispatch/RoCTX/pytorch timeline traces, GPU metric sampling, and .xsys.gz archives for the off-host analyzer. All outputs go to /home/lyh/pref. Use when doing kernel-level or timeline performance analysis on DCU (有效带宽/瓶颈定位/耗时归因), investigating slow kernels in vLLM on DCU, or whenever the user asks for 性能分析 / profiling with xprof or xsys on this machine.
---

# DCU 性能分析 (DAS xprofiler + xsys)

Tools (both from the Hygon 光合社区 DAS resources, installed into `/opt/dtk` →
`/opt/dtk-26.10`), validated end-to-end on this machine (4x Z100L, gfx906) on
2026-11-23:

| tool | DAS 资源 | 用途 | 输出 |
|---|---|---|---|
| `xprof` / `xprof-dev` (xprofiler 3.17.0) | `das/detail?id=93200e50-63d5-11f1-b1e7-0242ac120005` | kernel 级 PMC 计数器 / sections / SQTT | `.perf`（HYGPERF 二进制）+ `results.txt`（`--metrics` 模式） |
| `xsys` (xsys-dtk 7.3.0) | `das/detail?id=a1cfa0a1-8b27-11f1-b1e7-0242ac120005` | HIP/HSA API、kernel dispatch/栈、RoCTX、pytorch/python trace + GPU 指标采样 | `.xsys.gz` 时间线包 + `kernel_trace_stats.csv` + trace 目录（CSV + monitor txt） |

**输出约定：三个工具的输出一律写到 `/home/lyh/pref`**（`xprof --output-dir /home/lyh/pref`、
`xprof-dev --output-dir /home/lyh/pref`、`xsys -d /home/lyh/pref`），供其他机器上的
分析软件消费。脚本默认已指向该目录。

栈配对（全部实测验证）：`.venv`（torch 2.11, dtk2604）与 `.venv-dtk2610`
（torch 2.13, /opt/dtk）。`libxprofiler` 依赖经 ldconfig 解析自 `/opt/dtk/lib`，
两个栈都能注入；**xsys 只在 dtk2610 栈验证通过**（见 Mode D 的坑）。

## Non-negotiables — each one caused a real failure here

1. **Run as root.** `libxprofiler` opens `/dev/mem` (PCI BAR access) for counter
   programming; as a normal user the process dies with a **silent SIGABRT** at HSA
   init (no message, no output file, no python traceback).
2. **No `--` separator.** `xprof [options] <app command>` — the wrapper executes
   everything after the options via bash `$*`. Multi-line `python -c "..."` gets
   mangled to `import\n...` SyntaxError; **write the workload to a `.py` file**.
3. `--output-dir` is auto-created by the `xprof` wrapper, but NOT by raw
   `HSA_TOOLS_LIB` injection — a missing dir aborts at HSA init even as root.
4. Keep the app's own stack env. Pairings validated here:
   - `.venv-dtk2610/bin/python` → `/opt/dtk` env (see capture script).
   - `.venv/bin/python` → `.bench/run_env.sh` (dtk2604) env.
   `libxprofiler`'s deps (`libhsa-aqlprofile.so.3`) resolve via the ldconfig cache
   from `/opt/dtk/lib`, so no extra path is needed for the profiler itself.
5. **PMC mode replays kernels** (4 passes by default with sections; per-metric
   passes with `--metrics`), and the replay inflates every reported time:
   `execution(...)` / `begin_ns..end_ns` measured +10% on a 6.4 ms GEMV and
   +170% on a 0.5 ms GEMM vs a bare steady-state run. Never report
   profiler-attached wall-time as kernel time — get wall time from a bare
   sustained run and service numbers from `vllm bench serve`; use the profiler
   for counters and traffic attribution.

## Mode A — per-kernel counters, readable output (workhorse)

```bash
/home/lyh/z100-vllm/.agents/skills/dcu-xprof/scripts/capture.sh \
  <python-interpreter> <workload.py> \
  --metrics-mode pmc \
  --metrics GPUBusy,MemUnitBusy,MemUnitStalled,FetchSize,WriteSize,L2CacheHit,VALUBusy,LDSBankConflict \
  --kernels <kernel-name-substring> --dispatches 10:40
```

Output lands in `/home/lyh/pref/results.txt` (`-o DIR` to override). One
`dispatch[N], ...` header line per profiled launch followed by `  METRIC (value)`
lines.

- `--kernels` filters by **kernel-name substring** (case-sensitive; e.g.
  `elementwise`, `gemm`, a Triton kernel's name).
- `--dispatches` selects by **global dispatch number** over the whole process,
  counting launches that `--kernels` excluded too (`3:9` half-open, `3:` from 3 on).
- Always bound long workloads with `--kernels` and/or `--dispatches`; every
  selected kernel is replayed once per metric group.
- **Collection can stop silently mid-process** (observed after 25-28 profiled
  dispatches: no error, later launches simply never appear in results.txt or
  stdout). Keep each capture to ≤20 profiled dispatches and split large sweeps
  into multiple runs.
- **Adjacent-dispatch counter bleed**: a few records may carry gross outliers
  (e.g. FetchSize 1510 MB vs 754 MB for identical launches). Aggregate with
  medians, never means.
- **`execution(...)` on stdout is NOT kernel time in `--metrics` mode** — it
  includes replay overhead (measured +10% on a 6.4 ms GEMV, +170% on a 0.5 ms
  GEMM). Get wall time from a bare steady-state run; use xprof for counters.

## Mode B — sections (speed-of-light etc.), binary output

```bash
sudo -E env LD_LIBRARY_PATH=... PATH=... HOME=/root /opt/dtk/bin/xprof \
  --sections speed_of_light,memory_workload,occupancy --devices 0 \
  --output-dir /home/lyh/pref <python> <workload.py>
```

Sections: `speed_of_light memory_workload occupancy memory_chart
instruction_statistics compute_workload scheduler_statistics wave_state
cache_counter util umc_statistics utcl2_statistics`.

Output: binary `<pid>_<app>.perf` (HYGPERF container: zlib-compressed ELF code
objects + counter tables). Human-readable reports need the analyzer shipped on the
same DAS page (login required) — keep the `.perf` file for it. The stdout timeline
(`== dispatch kernel [N]: begin(..ns), end(..ns), execution(..ns) ==`) is still
readable and gives per-kernel first-pass timings without any parser.

## Mode C — sampling a running service (xprof-dev)

For a vLLM process already serving traffic (cannot inject into a running process):

```bash
# device-wide accumulation between start and stop, ASCII result
sudo -E env LD_LIBRARY_PATH=... PATH=... HOME=/root /opt/dtk/bin/xprof-dev start \
  --metrics-mode pmc --metrics TCC_EA_RDREQ_32B_sum,TCC_EA_WRREQ_64B_sum,SQ_WAVES \
  --output-dir /home/lyh/pref --devices 0
# ... run a fixed, bounded workload against the service ...
sudo -E env LD_LIBRARY_PATH=... PATH=... HOME=/root /opt/dtk/bin/xprof-dev stop
# → /home/lyh/pref/pmc_result_dev_0.pmc  ("METRIC: value" per line, accumulated)
```

Counters accumulate device-wide for the whole window, so divide by the window's
kernel time (from Mode A/B or torch profiler) rather than wall time. `--metrics-mode
spm` produced no output file on this machine — use `pmc`.

**xprof-dev metric whitelist (silent failure otherwise, verified 2026-11-23):**
only a narrow raw set works: `GRBM_GUI_ACTIVE, SQ_WAVES, TCC_HIT_sum,
TCC_EA_WRREQ_64B, TCC_EA_RDREQ_32B`. Anything else — including
`TCC_EA_RDREQ(_sum)`, `FetchSize`, `WriteSize` and derived metrics — makes the
daemon run but write **no files at stop, with no error**. DRAM read bytes must
come from Mode A captures instead.

## Mode D — xsys: timeline/API trace + GPU metrics (`.xsys.gz` for the remote GUI)

xsys instruments a launch with `libxsys64.so` (+ `libxsys_tool.so`, appended to
`HSA_TOOLS_LIB`) and runs controller/nodemanager daemons — the remote analysis
software on the other machine connects to the controller (grpc, `xsys server
--host IP` on slave nodes, `xsys client` to attach), while file-mode writes
everything under `-d`:

```bash
/home/lyh/z100-vllm/.agents/skills/dcu-xprof/scripts/capture_xsys.sh \
  .venv-dtk2610/bin/python <workload.py> \
  --kernel-trace --gpu-metrics --stats
```

Options: `--hip-trace --hsa-trace --kernel-trace --kernel-stack --roctx-trace
--pytorch-function --python-trace --torch-autograd --codec-trace [1|2]` for
traces; `-m/--gpu-metrics [LEVEL0-6]`, `--metrics <list>` (vram_bandwidth,
vram_write_bandwidth, vram_cachehit, cu_wave_occupancy, l1_bandwidth, mmop,
cu_issue, hslink_bandwidth, pcie_bandwidth, tensor_active, vector_alu_active,
power, gc_clock_frequency, temperature, cus_active), `-i/--devices`,
`-sr/--sample-rate CYCLE` for GPU metrics; `--stats` for per-kernel CSV;
`-tp DELAY:ACTIVE:RESET` (ms) to window the trace; `-o NAME` to name the output.

Output (in `/home/lyh/pref`): `<name>_<user>_<rand>.xsys.gz` (the timeline
archive the remote GUI opens), `kernel_trace_stats.csv`
(Name,Calls,TotalDurationNs,AverageNs,Percentage), `trace_<user>_<rand>/`
with `hcc_ops_trace_<pid>.csv`
(StartNs,EndNs,Operation,KernelName,CopySize,...), `target_info.csv`,
`xsys_host_info`, and `xsys_monitor_dev_<n>.txt` (per-metric sample rows:
MonitorTimeNs, BoardPower, SocClockFreq, ...).

xsys gotchas (each verified here):
- **dtk2604 stack breaks the app**: xsys injects the 26.10 comgr into the
  2604 process → `libamd_comgr.so: undefined symbol: gcvmClearOptions,
  version GCVM` → RuntimeError: No CUDA GPUs are available. Use the dtk2610
  stack (`.venv-dtk2610`) for xsys captures — `capture_xsys.sh` warns/allows.
- Run as root (daemons write `/var/run/xsys` + `/var/log/xsys`; GPU metrics
  need `/dev/mem`, same as libxprofiler).
- The daemons stop automatically when the app exits (wrapper trap cleanup).
- xsys output is `.xsys.gz`/CSV, **not** `.perf` — `.perf` comes from
  xprof/xprof-dev only; both live in `/home/lyh/pref`.

## Metric catalog (grep the XMLs for the full list)

- Derived (`/opt/dtk/lib/xprofiler/metrics.xml`, 49): `GPUBusy, VALUBusy, SALUBusy,
  MemUnitBusy, MemUnitStalled, WriteUnitStalled, ALUStalledByLDS, LDSBankConflict,
  FetchSize, WriteSize, MemWrites32B, L2CacheHit, Wavefronts, VALUInsts, SALUInsts,
  VFetchInsts, VWriteInsts, FlatVMemInsts, LDSInsts, FlatLDSInsts, GDSInsts,
  VALUUtilization, FetchSize/WriteSize variants, TCC_HIT_sum, TCC_MISS_sum,
  TCC_EA_RDREQ_32B_sum, TCC_EA_WRREQ_64B_sum, TCC_WRREQ_STALL_max, TA_BUSY_avr/max/min,
  TCP_TA_DATA_STALL_CYCLES_max` — derived ones end in nothing, raw ones may carry
  `_sum`/`_max`/`_avr` suffixes (reduction across instances).
- Raw gfx906 (`/opt/dtk/lib/xprofiler/gfx_metrics.xml`, 33): `GRBM_COUNT,
  GRBM_GUI_ACTIVE, SQ_WAVES, SQ_INSTS_VALU/VMEM_RD/VMEM_WR/SALU/SMEM/FLAT/LDS/GDS,
  SQ_THREAD_CYCLES_VALU, SQ_LDS_BANK_CONFLICT, TA_TA_BUSY, TCC_HIT, TCC_MISS,
  TCC_EA_RDREQ[32B], TCC_EA_WRREQ[64B], TCC_EA*_STALL, TCP_TCP_TA_DATA_STALL_CYCLES`.
- `--metrics SQ:29` (block:event-id) works in accumulate (pmc) mode only.

## Parsing results.txt

Use the parser (all arithmetic in Python — no mental math, per AGENTS.md):

```bash
.venv/bin/python .agents/skills/dcu-xprof/scripts/parse_results.py <dir>/results.txt
.venv/bin/python .agents/skills/dcu-xprof/scripts/parse_results.py <dir>/results.txt --csv out.csv --group-by kernel
```

It reports per dispatch: duration (`end_ns - begin_ns`), waves, grid/workgroup,
VGPR/SGPR/LDS/scratch, `FetchSize+WriteSize` bytes and effective bandwidth
(GB/s = bytes / ns), plus every requested metric. Units: `FetchSize`/`WriteSize`
are **KB** on this machine (verified: a 4 MiB fp32 tensor read reported
FetchSize 4111 KB, WriteSize 4096 KB) — re-verify against a tensor of known
size before trusting them; the parser prints its unit assumption.

## Interpretation (maps to the AGENTS.md DCU diagnostic flow)

1. Duration + `FetchSize`/`WriteSize` → effective bandwidth; compare against
   measured device ceiling (probe with `hy-smi`, rocminfo, or a
   `kernel-microbenchmark` sweep — never from spec tables).
2. `MemUnitBusy` high + bandwidth near ceiling → memory-bound: stop tuning
   compute; look for redundant intermediate tensor traffic or missing shape
   specialization instead.
3. `MemUnitStalled`/`ALUStalledByLDS`/`LDSBankConflict` high, bandwidth low →
   LDS/access-pattern problem before touching tiling.
4. `GRBM_GUI_ACTIVE` vs `GPUBusy` gap, wave counts from `SQ_WAVES`/grid dims,
   VGPR/LDS from the dispatch header → occupancy / wave-quantization limits.
5. Every optimization goes through the AGENTS.md gate: real-shape micro-test →
   numeric comparison → service smoke → same-methodology end-to-end bench.
   Profiler numbers support hypotheses; the service-level gate decides.
