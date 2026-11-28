"""S126 WP0: the per-CTA K-chain numbers, computed (no mental arithmetic).

Every timing here comes from ``docs/perf/data/s126/wp1_matrix.txt`` /
``wp1_cfg_map.py`` / ``wp0_counters.txt``; every hardware number from the
commands noted inline.  The script only derives ratios, so the document can
quote its output verbatim.

Usage:
    .venv/bin/python docs/perf/data/s126/wp0_chain_calc.py
"""

from __future__ import annotations

# ---- measured inputs ------------------------------------------------------
# gfx906 (Z100L) from `rocminfo` on this host:
#   "Max Clock Freq. (MHz): 1600", "Compute Unit: 60", "Wavefront Size: 64"
CU = 60
CLK_GHZ = 1.6
WAVE = 64
# VGPR file per CU on gfx906 (ISA inventory: 256 VGPRs x 4 SIMD16 x 64 lanes
# = 65536 32-bit registers per CU).
VGPR_PER_CU = 65536

# (label, BN, BK, block-threads, VGPR per thread, N, K, us) from the shipped
# .so at M=32 (wp1_cfg_map.py + xprof dispatch headers)
MEAS = [
    ("auto BN64 N=64", 64, 64, 256, 220, 64, 5120, 293.2),
    ("auto BN64 N=3840", 64, 64, 256, 220, 3840, 5120, 295.1),
    ("auto BN64 N=8704", 64, 64, 256, 220, 8704, 5120, 823.2),
    ("cfg1 BK32 N=8704", 64, 32, 256, 124, 8704, 5120, 616.6),
    ("cfg1 BK32 N=12288", 64, 32, 256, 124, 12288, 5120, 719.0),
    ("cfg4 BN32 N=128", 32, 128, 256, 256, 128, 5120, 161.0),
    ("cfg4 BN32 N=1920", 32, 128, 256, 256, 1920, 5120, 162.7),
    ("cfg4 BN32 N=2048", 32, 128, 256, 256, 2048, 5120, 320.2),
    ("cfg5 BM8 N=3072", 64, 64, 256, 124, 3072, 5120, 295.7),
]


def main() -> None:
    print("== 1. the per-CTA K chain ==")
    print("   K-invariance at N=128 (BN=64): K=1536..10240 -> 56.7..61.1 ns/K")
    print("   N-invariance at K=5120 (BN=64): N=64..3840 -> 293..295 us")
    print("   => one CTA costs ~BN*K*0.897 ns regardless of how many CTAs there are")
    print(f"\n{'case':18s} {'CTA':>5s} {'waves':>5s} {'us':>7s} "
          f"{'ns/K':>6s} {'resident':>8s} {'chain x':>7s}")
    for lab, bn, bk, thr, vgpr, N, K, us in MEAS:
        cta = -(-N // bn)
        waves = cta / CU
        per_k = us * 1e3 / K
        # resident CTAs per CU: VGPRs and LDS are the two binding limits; LDS
        # here is 13824 B (VGPR=124) / 26112 B (220) / 33792 B (256) of a
        # 64 KiB LDS, so VGPR is what binds.
        resident = VGPR_PER_CU // (thr * vgpr)
        chain = bn * K * 0.897e-3  # us, from the flat N<=3840 measurements
        print(f"{lab:18s} {cta:5d} {waves:5.2f} {us:7.1f} {per_k:6.2f} "
              f"{resident:8d} {us / chain:7.2f}")

    print("\n== 2. why cfg1 wins on gate_up only ==")
    print("   BN and K are equal, so the chain is equal; the only difference is")
    print("   VGPR -> resident CTAs per CU:")
    for lab, thr, vgpr in (("auto cfg2 BK64", 256, 220),
                           ("cfg1/cfg5 BK32", 256, 124)):
        print(f"     {lab}: {thr}thr x {vgpr} VGPR = {thr * vgpr} "
              f"of {VGPR_PER_CU} -> {VGPR_PER_CU // (thr * vgpr)} CTA/CU")
    print("   gate_up N=8704 -> 136 CTAs = 2.27 waves: with 1 CTA/CU the chain"
          " runs 3 times, with 2 CTA/CU it overlaps")
    print("   measured 823.2 -> 616.6 us = 1.335x")

    print("\n== 3. per-K LDS traffic (relative only -- no LDS roof measured"
          " here) ==")
    # Per K slot each lane reads TM+TN dwords from the two LDS stages for the
    # dot2 pairs (TM=2/TN=4 for the BK64 BN64 tiles, TM=2/TN=2 for cfg4), so
    # the per-CTA LDS read volume per K is proportional to TM+TN.
    for lab, bn, bm, tm, tn, us, K in (("cfg2 BK64 32x64", 64, 32, 2, 4, 823.2,
                                        5120),
                                       ("cfg4 BK128 32x32", 32, 32, 2, 2,
                                        161.0, 5120)):
        dwords = (tm + tn) * 256
        lds_bytes = dwords * 4
        ns_per_k = us * 1e3 / K
        print(f"  {lab}: {lds_bytes} B/K/CTA, {ns_per_k:5.2f} ns/K, "
              f"dot2 per K per CTA = {bm * bn // 2} "
              f"(per lane {bm * bn // 2 // 256})")
    print("  cfg4 halves both the chain length and the per-K LDS reads, which")
    print("  is why its 1.8x shows up only while the CTAs fit in one wave: at")
    print("  N>=2048 (64 CTAs > 60 CUs) the chain doubles again (320 us).")


if __name__ == "__main__":
    main()
