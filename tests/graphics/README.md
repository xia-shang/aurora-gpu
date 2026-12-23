# Raw graphics RTL tests

These scripts drive the Verilator simulator's raw graphics host window
(`L`/`A`/`R`/`O`) and compare the resulting memory images, fragment records
and ROP attachments against independent Python models under `tests/`:

| Script | CTest row | Coverage |
|---|---|---|
| `run_triangle.py` | `graphics_pipeline` / legacy demos | VS→primitive assembly→rasterizer→FS→ROP triangle and depth/blend pipelines |
| `run_cube.py` | `cube` demo | depth-tested cube pixel checks |
| `run_assembler.py` | `assembler_rtl` | G6.1/G6.2 primitive assembly, clipping/culling, top-left/scissor, indexed/restart/adjacency, wide lines, and 1/2-block Q8.24 interpolation |
| `run_msaa.py` | `msaa_rtl`, `earlyz_msaa_rtl`, fractionals | fixed-pattern 4×/8× MSAA coverage, per-sample depth/resolve, fractional shading, early-Z/Hi-Z |
| `run_msaa_centroid_deriv.py` | `msaa_centroid_deriv_raw_rtl` | G6.5i averaged centroid and bounded 4×/8× MSAA derivative lines for the two-block layout |
| `run_vary4.py` | `vary4_raw_rtl` | G6.2e 3/4 non-flat varying locations: 256-byte triangle records, block2/3 extension line, centroid on all four blocks, derivative-line offset preservation, and missing-block fault matrix |
| `run_rop_v2.py` | `rop_v2_rtl` | G6.4/G6.8 ROP formats, blend, stencil and fast clear |
| `run_rop_wide.py` | `rop_wide_raw_rtl` | G6.5j/6.5j.3/6.5j.4a/6.5j.4c opt-in wide ROP profile host windows (`ROP_WIDE_*`, `ROP_WIDE2_*`, `ROP_WIDE3_*`, `ROP_WIDE4_*` 4× MSAA early-Z/Hi-Z + 8× MSAA normal single-target grouping) plus the batch-13 `ROP_FULL_*` (`0x2a00..0x2a3c`) window: 8× MSAA MRT 2/4-lane grouping, oct-lane 1× normal/early-Z/Hi-Z, extended blend/logic matrix, stencil-shadow early-Z/Hi-Z, row-band partial clear/resolve, sample-mask resolve, alias rejection, reserved control fault matrix and default window-zero/inert checks (requires `AURORA_ROP_WIDE=1 scripts/build_sim.sh`) |
| `run_rop_atom.py` | `rop_atom_raw_rtl` | G6.5j.4b/batch-13 opt-in bounded per-fragment atomic colour RMW host window (`ROP_ATOM_*` `0x2540..0x258c`), RGBA8_UINT/R32_UINT/R16_UINT/R16_SINT/R32_SINT and bounded RGBA16F EXCH/CAS ops, group line buffering/hazards, tails/OOR/depth-stencil strict serial path, loud fault-3 rejection for unsupported format/MSAA/clear/resolve/MRT/alpha and reserved encodings, and default window-zero/inert serial checks (requires `AURORA_ROP_ATOM=1 scripts/build_sim.sh`) |

Run one directly with `PYTHONPATH=sw:tests python3 tests/graphics/<script> --sim build/obj_dir/aurora_sim`
(exit 77 when the simulator is absent). The Vulkan/ICD host and RefBackend-vs-RTL
differentials live in `sw/vulkan/tests/run_*_rtl.py`; the G6.2e row is
`vary4_host`/`vary4_rtl`/`vary4_raw_rtl`.
