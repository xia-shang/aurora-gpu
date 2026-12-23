# CompressedBacking unit bench (G4.2g.2)

Standalone Verilator bench for the opt-in bounded compressed backing sidecar
(`CompressedBacking.scala`, 8-entry fully-associative table of all-zero and
all-same-word 64 B lines). Run with:

```sh
tests/l2comp/run.sh
```

The bench covers full-line zero/constant write absorption with no backing
write, metadata-only compressed reads with no backing read, partial-write
merge/compression retention and full merged-line expansion, raw write/read
forwarding with sideband/id preservation, atomic expansion before the RMW,
LRU eviction and refill, explicit drain, disable-triggered drain then
transparent bypass, host-coherence gating (`l2CohDone` -> expand -> `cohDone`),
no-match coherence completion, and counter-clear evidence. Default builds do not
instantiate the sidecar; unsupported combinations with slices/pipeline/
banked/QoS/sector-fill/memCtl fail elaboration loudly in `AuroraConfig`.

## S5.5 general compressed backing extension

The same bench also covers the opt-in general format and interaction matrix:
class-2 alternating word-pair compression (enabled when `generalEnable` is
set), exact reconstruction without backing read, disabled/raw fallback,
no-allocate policy fallback, evict-first age selection, metadata parity
injection (direct and next-store), loud sticky metadata fault with drop and
backing forwarding, and general drain/flush expansion. The unchanged
zero/constant checks remain at the front of the bench.
