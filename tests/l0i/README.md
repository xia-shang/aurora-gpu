# Shared L0 instruction-cache testbench (G6.6q.4a)

`tests/l0i/run.sh` elaborates `SharedL0InstructionCache` with `aurora.L0IGen`
and builds/runs `l0i_tb.cpp` with Verilator.  The bench drives four tagged
requester ports against a tagged downstream L1I-style line-lookup model
(default geometry: 2 KiB, 2-way, 16 sets of 64-byte instruction lines, 2
MSHRs, exact LRU).

Directed phases cover cold miss + cross-port hit, cross-port same-line MSHR
merges, hit-under-miss, MSHR-full stalls, response-FIFO/outstanding
backpressure, downstream request backpressure, exact 2-way LRU eviction,
high-address/tag distinctness, host and device-write line invalidation,
in-flight fill poisoning, global/global-in-flight and L0-only local invalidate
that drain/discard an in-flight downstream lookup without leak/install,
deterministic round-robin fairness/tag echo across four ports, and
`perfClear`.  A seeded 6,000-round randomized multi-port phase verifies echoed
tags/src, raw line data, exact delivery without drops,
`reqs = hits + misses + merges`, per-port counter sums and bounded downstream
reads.

```sh
tests/l0i/run.sh
SKIP_RTL=1 tests/l0i/run.sh
```

The full-RTL differential is `tests/run_l0i_sim.py`: default `--mode opt` runs
against the opt-in `AURORA_SHARED_L0I=1 scripts/build_sim.sh` flat simulator,
`--mode hier` runs against `AURORA_SHARED_L0I_HIER=1 scripts/build_sim.sh`
(two-level private-L1I plus shared-L0I hierarchy: exact vecadd/saxpy/patched
outputs, L1I/L0I coherence/invalidation, snoop and fault cases), and
`--mode window` checks the default build's `L0I_SHARED_*` window reads zero
and ignores writes.
