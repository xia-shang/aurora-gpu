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
