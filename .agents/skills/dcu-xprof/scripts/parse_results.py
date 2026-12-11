#!/usr/bin/env python3
"""Parse xprof `--metrics` results.txt into a per-kernel table.

All arithmetic lives here (AGENTS.md forbids mental math in reports).

results.txt format (validated on xprofiler 3.17.0 / Z100L):
    dispatch[2], gpu-id(0), queue-id(1), queue-index(3), pid(123), grd(262144, 1, 1),
    wgr(256, 1, 1), lds(0), scr(0), vgpr(8), sgpr(16), fbar(...), obj(...),
    kernel-name(<C++ signature>), start_ts(...), end_ts(...), begin_ns(...), end_ns(...)
      METRIC (value)

Units (verified 2026-11-23 on Z100L with a 1024x1024 fp32 tensor = 4 MiB):
    FetchSize / WriteSize are KB (4111 / 4096 reported for 4 MiB).
    Durations are ns (begin_ns/end_ns); GB/s = bytes / ns.
Re-verify units against a tensor of known size before trusting them; this
script prints its assumption on every run.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass, field

DISPATCH_RE = re.compile(
    r"^dispatch\[(?P<id>\d+)\], gpu-id\((?P<gpu>\d+)\), queue-id\((?P<queue>\d+)\), "
    r"queue-index\((?P<qidx>\d+)\), pid\((?P<pid>\d+)\), "
    r"grd\((?P<grd>[^)]*)\), wgr\((?P<wgr>[^)]*)\), "
    r"lds\((?P<lds>\d+)\), scr\((?P<scr>\d+)\), "
    r"vgpr\((?P<vgpr>\d+)\), sgpr\((?P<sgpr>\d+)\), fbar\((?P<fbar>\d+)\), "
    r"obj\((?P<obj>[^)]*)\), kernel-name\((?P<rest>.*)$"
)
TIMING_RE = re.compile(
    r", start_ts\((?P<start_ts>\d+)\), end_ts\((?P<end_ts>\d+)\), "
    r"begin_ns\((?P<begin_ns>\d+)\), end_ns\((?P<end_ns>\d+)\)\s*$"
)
METRIC_RE = re.compile(r"^\s{2}(?P<name>\S+) \((?P<value>-?[\d.eE+]+)\)\s*$")
FETCH_SIZE_BYTES = 1024  # FetchSize/WriteSize unit: KB (see module docstring)


@dataclass
class Dispatch:
    id: int
    gpu: int
    pid: int
    grid: str
    workgroup: str
    lds: int
    scratch: int
    vgpr: int
    sgpr: int
    kernel_name: str
    begin_ns: int | None
    end_ns: int | None
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def duration_ns(self) -> float | None:
        if self.begin_ns is None or self.end_ns is None:
            return None
        return float(self.end_ns - self.begin_ns)

    @property
    def short_name(self) -> str:
        # "void at::native::vectorized_elementwise_kernel<4, ...>" -> last ::
        # component before any template/paren.
        name = re.sub(r"^(?:class|struct|void)\s+", "", self.kernel_name.split("<")[0])
        name = name.split("(")[0]
        return name.split("::")[-1].strip() or self.kernel_name[:40]


def short_kernel_from_rest(rest: str) -> tuple[str, int | None, int | None]:
    """Split 'kernel-name(' payload into (name, begin_ns, end_ns)."""
    m = TIMING_RE.search(rest)
    begin_ns = end_ns = None
    if m:
        begin_ns, end_ns = int(m.group("begin_ns")), int(m.group("end_ns"))
        rest = rest[: m.start()]
    if rest.endswith(")"):
        rest = rest[:-1]
    return rest, begin_ns, end_ns


def parse(path: str) -> list[Dispatch]:
    out: list[Dispatch] = []
    cur: Dispatch | None = None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            dm = DISPATCH_RE.match(line)
            if dm:
                name, begin_ns, end_ns = short_kernel_from_rest(dm.group("rest"))
                cur = Dispatch(
                    id=int(dm.group("id")),
                    gpu=int(dm.group("gpu")),
                    pid=int(dm.group("pid")),
                    grid=dm.group("grd"),
                    workgroup=dm.group("wgr"),
                    lds=int(dm.group("lds")),
                    scratch=int(dm.group("scr")),
                    vgpr=int(dm.group("vgpr")),
                    sgpr=int(dm.group("sgpr")),
                    kernel_name=name,
                    begin_ns=begin_ns,
                    end_ns=end_ns,
                )
                out.append(cur)
                continue
            mm = METRIC_RE.match(line)
            if mm and cur is not None:
                cur.metrics[mm.group("name")] = float(mm.group("value"))
    return out


def bytes_moved(d: Dispatch) -> float | None:
    """Total bytes from FetchSize+WriteSize (KB each). None if unavailable."""
    fetch = d.metrics.get("FetchSize")
    write = d.metrics.get("WriteSize")
    if fetch is None and write is None:
        return None
    total_kb = sum(v for v in (fetch, write) if v is not None)
    return total_kb * FETCH_SIZE_BYTES


def derived(d: Dispatch) -> dict[str, float]:
    row: dict[str, float] = {}
    dur = d.duration_ns
    if dur:
        row["duration_us"] = dur / 1e3
    nbytes = bytes_moved(d)
    if nbytes is not None and dur:
        row["bytes_MB"] = nbytes / 1e6
        row["bw_GBps"] = nbytes / dur  # B/ns == GB/s
    return row


def fmt(v: float | None) -> str:
    if v is None:
        return "-"
    if v >= 1e6:
        return f"{v:.3e}"
    return f"{v:.4g}"


def report(disp: list[Dispatch], metric_order: list[str]) -> str:
    cols = ["disp", "kernel", "grid", "wg", "vgpr", "sgpr", "lds",
            "duration_us", "bytes_MB", "bw_GBps"]
    cols += metric_order
    lines = ["\t".join(cols)]
    for d in disp:
        dv = derived(d)
        rows = [
            str(d.id),
            d.short_name[:44],
            d.grid,
            d.workgroup,
            str(d.vgpr),
            str(d.sgpr),
            str(d.lds),
            fmt(dv.get("duration_us")),
            fmt(dv.get("bytes_MB")),
            fmt(dv.get("bw_GBps")),
        ]
        rows += [fmt(d.metrics.get(m)) for m in metric_order]
        lines.append("\t".join(rows))
    return "\n".join(lines)


def grouped(disp: list[Dispatch], metric_order: list[str]) -> str:
    """Aggregate by short kernel name: total bytes / total duration."""
    agg: dict[str, list[Dispatch]] = {}
    for d in disp:
        agg.setdefault(d.short_name, []).append(d)
    cols = ["kernel", "count", "total_ms", "avg_us", "bytes_MB", "bw_GBps"]
    cols += [f"{m}@avg" for m in metric_order]
    lines = ["\t".join(cols)]
    for name, group in sorted(agg.items(), key=lambda kv: -len(kv[1])):
        durs = [d.duration_ns for d in group if d.duration_ns is not None]
        bts = [bytes_moved(d) for d in group if bytes_moved(d) is not None]
        total_ns = sum(durs) if durs else None
        total_b = sum(bts) if bts else None
        row = [
            name[:44],
            str(len(group)),
            fmt(total_ns / 1e6) if total_ns else "-",
            fmt(total_ns / len(durs) / 1e3) if durs else "-",
            fmt(total_b / 1e6) if total_b else "-",
            fmt(total_b / total_ns) if total_b and total_ns else "-",
        ]
        for m in metric_order:
            vals = [d.metrics[m] for d in group if m in d.metrics]
            row.append(fmt(sum(vals) / len(vals)) if vals else "-")
        lines.append("\t".join(row))
    return "\n".join(lines)


def main() -> int:
    global FETCH_SIZE_BYTES
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_txt")
    ap.add_argument("--csv", help="write the flat per-dispatch table as CSV")
    ap.add_argument("--group-by", choices=["kernel"], help="add an aggregate table")
    ap.add_argument(
        "--fetch-size-unit",
        type=int,
        default=FETCH_SIZE_BYTES,
        help="bytes per FetchSize/WriteSize unit (default 1024 = KB, verified on Z100L)",
    )
    args = ap.parse_args()
    FETCH_SIZE_BYTES = args.fetch_size_unit

    disp = parse(args.results_txt)
    if not disp:
        print("no dispatch records found in", args.results_txt, file=sys.stderr)
        return 1
    print(f"# parsed {len(disp)} dispatches from {args.results_txt}")
    print(f"# unit assumption: FetchSize/WriteSize unit = {FETCH_SIZE_BYTES} bytes "
          f"(re-verify against a tensor of known size)")
    metric_order: list[str] = []
    for d in disp:
        for m in d.metrics:
            if m not in metric_order:
                metric_order.append(m)
    print(report(disp, metric_order))
    if args.group_by == "kernel":
        print()
        print(grouped(disp, metric_order))
    if args.csv:
        cols = ["id", "gpu", "pid", "kernel", "grid", "workgroup", "lds",
                "scratch", "vgpr", "sgpr", "begin_ns", "end_ns",
                "duration_ns", "bytes_moved"]
        cols += metric_order
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for d in disp:
                dv = derived(d)
                w.writerow([
                    d.id, d.gpu, d.pid, d.kernel_name, d.grid, d.workgroup,
                    d.lds, d.scratch, d.vgpr, d.sgpr,
                    d.begin_ns, d.end_ns,
                    d.duration_ns, bytes_moved(d),
                ] + [d.metrics.get(m) for m in metric_order])
        print("\n# csv written:", args.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
