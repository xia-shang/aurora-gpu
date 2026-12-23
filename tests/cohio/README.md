# Bounded coherent I/O coordinator benches

`run_coh_io.py` elaborates `aurora.CohIoCoordinatorGen` and builds
`tb_coh_io.cpp` with Verilator. The directed bench covers:

- capability/reset defaults and disabled-doorbell rejection;
- explicit coherence-domain command/epoch descriptors and unsupported
  command/master/domain rejection;
- fixed-order CP -> CU -> MCU -> DMA invalidation broadcasts with
  programmable per-master acknowledgement delays and exact ack counters;
- L2 writeback flush ordering for FLUSH/FENCE (L2 request/ack before the
  participant invalidations) and L2-bypass behavior;
- per-domain stale-epoch suppression with zero traffic;
- four-entry queue full/FIFO order, timeout/retry recovery, retry-exhausted
  terminal faults and precise fault fields (including L2 flush timeout);
- completion/fence sequence, active-master status and IRQ mask/W1C.

Run from the repository root:

```sh
python3 tests/cohio/run_coh_io.py
python3 tests/cohio/run_coh_io.py --skip-build
```

The independent Python model is `tests/test_coh_io_model.py`; the full-RTL
opt-in simulator companion is `tests/run_coh_io_sim.py` (built with
`AURORA_COH_IO=1 JOBS=2 scripts/build_sim.sh`). The contract and register
window are in `docs/mmu-integration.md` §11 and `docs/03-memory-model.md`
§3.5.

## S5.2 fabric-snoop extension

The same bench drives the opt-in `cohFabric` inputs (`fabricMode`,
`snoopAddr`, `snoopReq`/`snoopAck`) when built from the updated coordinator:
cmd 3 in fabric mode is a line SNOOP whose L2 clean request precedes the
per-device participant shootdown (mask CP+MCU checked with no full L2 flush
and no invalidate/flush/fence counter change), a misaligned line address
rejects loudly code 9 without queue movement, and cmd 3 returns to the loud
unsupported-command fault code 4 when fabric mode is clear. Existing default
coordinator checks remain unchanged.
