#!/usr/bin/env python3
"""Emit the C header and RTL images for the timing-calibration firmware.

The kernels are the RTL bring-up/differential programs whose measured
kernel-active (``sm__cycles_active``) and host-visible (``cycles=``) numbers
are recorded in ``timing_baseline.json``.  The header only carries code, the
0x1000..0x1500 input window, the launch geometry and the RTL reference
numbers; correctness is still the arch gate's job.

With ``--baseline`` the reference numbers embedded in the header come from
that JSON (the v2 workflow passes ``timing_baseline_v2.json``).  The optional
``--images``/``--gold``/``--json`` outputs mirror ``gen_holdout_vectors.py``
so ``run_gem5_timing.sh --model v2 --sim ...`` can measure the fit kernels on
the current RTL build and compare the dumped result window with the emulator.

Usage::

    PYTHONPATH=sw python3 thirdparty/aurora-gem5/tests/gen_timing_vectors.py \
        --out build/gem5/timing/timing_vectors.h \
        --baseline thirdparty/aurora-gem5/tests/timing_baseline_v2.json \
        --images build/gem5/timing/images --gold build/gem5/timing/gold
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "sw"))

from aurora_asm import assembler, emu  # noqa: E402

MEMORY_BYTES = 0x80000
DATA_BASE = 0x1000
DATA_BYTES = 0x500
#: Result window checked by the RTL measurement (covers 0x1000..0x2500, i.e.
#: input, saxpy's updated Y and every kernel's output window).
GOLD_BASE = 0x1000
GOLD_BYTES = 0x1500

#: ``(name, source, grid, block, rtl_active_cycles, rtl_total_cycles)``.
#: ``rtl_active_cycles`` is the RTL ``sm__cycles_active`` counter (kernel
#: execution); ``rtl_total_cycles`` is the host-visible ``cycles=`` line, which
#: additionally contains the launch/host overhead and any L2 flush.
KERNELS = [
    ("vecadd", "tests/programs/vecadd.s", 1, 32, 221, 1016),
    ("saxpy", "tests/programs/saxpy.s", 1, 1, 5712, 10232),
    ("shared_reduce", "tests/programs/shared_reduce.s", 1, 32, 3017, 3064),
    ("atomic_sum", "tests/programs/atomic_sum.s", 1, 32, 2416, 3064),
    ("gemm_mma_f16",
     "thirdparty/aurora-gem5/tests/programs/gemm_mma_f16.s", 1, 32,
     4151, 5112),
    ("gemm_mma", "tests/programs/gemm_mma.s", 1, 32, 2280, 3064),
    ("coopmat_gemm_f16", "tests/programs/coopmat_gemm_f16.s", 1, 32,
     6875, 7160),
    ("coopmat_gemm_int8", "tests/programs/coopmat_gemm_int8.s", 1, 32,
     6799, 7160),
]


def words32(data: bytes) -> list[int]:
    if len(data) % 4:
        raise ValueError(f"data length {len(data)} is not a multiple of 4")
    return [int.from_bytes(data[i:i + 4], "little")
            for i in range(0, len(data), 4)]


def c_array_u64(values: list[int]) -> str:
    lines = []
    for i in range(0, len(values), 4):
        chunk = ", ".join(f"0x{v:016x}ull" for v in values[i:i + 4])
        lines.append(f"    {chunk},\n")
    return "".join(lines)


def c_array_u32(values: list[int]) -> str:
    lines = []
    for i in range(0, len(values), 8):
        chunk = ", ".join(f"0x{v:08x}u" for v in values[i:i + 8])
        lines.append(f"    {chunk},\n")
    return "".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output C header")
    parser.add_argument("--dump", default="",
                        help="directory for raw .code/.data debug files")
    parser.add_argument("--baseline", default="",
                        help="timing_baseline*.json with the RTL reference "
                             "cycles to embed in the header")
    parser.add_argument("--images", default="",
                        help="directory for flat RTL .img files")
    parser.add_argument("--gold", default="",
                        help="directory for emulator result windows")
    parser.add_argument("--json", dest="json_path", default="",
                        help="per-kernel metadata (grid/block/gold window)")
    args = parser.parse_args(argv)

    reference = {}
    if args.baseline:
        data = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        reference = data.get("kernels", data)

    results = []
    for name, source, grid, block, rtl_active, rtl_total in KERNELS:
        path = ROOT / source
        if not path.exists():
            print(f"error: missing kernel source {source}", file=sys.stderr)
            return 2
        program = assembler.assemble_file(path)
        memory = bytearray(MEMORY_BYTES)
        program.write_image(memory)
        initial = bytes(memory)
        result = emu.run(
            program,
            grid=(grid, 1, 1),
            block=(block, 1, 1),
            memory=memory,
            max_steps=4_000_000,
            load_image=False,
        )
        if not result.ok:
            print(f"error: {name}: reference emulator fault: {result.fault}",
                  file=sys.stderr)
            return 2
        data = initial[DATA_BASE:DATA_BASE + DATA_BYTES]
        image = program.image()
        if args.images:
            image_dir = Path(args.images)
            image_dir.mkdir(parents=True, exist_ok=True)
            (image_dir / f"{name}.img").write_bytes(image)
        if args.gold:
            gold_dir = Path(args.gold)
            gold_dir.mkdir(parents=True, exist_ok=True)
            (gold_dir / f"{name}.gold").write_bytes(
                bytes(memory[GOLD_BASE:GOLD_BASE + GOLD_BYTES]))
        if name in reference:
            rtl_active = reference[name].get("rtl_active_cycles", rtl_active)
            rtl_total = reference[name].get("rtl_total_cycles", rtl_total)
        results.append({
            "name": name,
            "code": list(program.text_words),
            "data": words32(data),
            "grid": grid,
            "block": block,
            "rtl_active": rtl_active,
            "rtl_total": rtl_total,
            "emu_cycles": result.cycles,
            "gold_base": GOLD_BASE,
            "gold_bytes": GOLD_BYTES,
        })
        if args.dump:
            dump = Path(args.dump)
            dump.mkdir(parents=True, exist_ok=True)
            (dump / f"{name}.code").write_bytes(
                b"".join(w.to_bytes(8, "little") for w in program.text_words))
            (dump / f"{name}.data").write_bytes(data)

    out = []
    out.append("/* Generated by gen_timing_vectors.py. Do not edit. */\n")
    out.append("#ifndef AURORA_TIMING_VECTORS_H\n")
    out.append("#define AURORA_TIMING_VECTORS_H\n\n")
    out.append(
        "typedef struct {\n"
        "    const char *name;\n"
        "    const unsigned long long *code;\n"
        "    unsigned code_words;\n"
        "    const unsigned int *data;\n"
        "    unsigned data_words;\n"
        "    unsigned grid;\n"
        "    unsigned block;\n"
        "    unsigned rtl_active_cycles;\n"
        "    unsigned rtl_total_cycles;\n"
        "} aurora_timing_vector_t;\n\n"
    )
    for idx, res in enumerate(results):
        out.append(f"static const unsigned long long T{idx}_code[] = {{\n")
        out.append(c_array_u64(res["code"]))
        out.append("};\n")
        out.append(f"static const unsigned int T{idx}_data[] = {{\n")
        out.append(c_array_u32(res["data"]))
        out.append("};\n\n")

    out.append("static const aurora_timing_vector_t AURORA_TIMING_VECTORS[] = {\n")
    for idx, res in enumerate(results):
        out.append(
            '    {"%s", T%d_code, %d, T%d_data, %d, %d, %d, %d, %d},\n'
            % (res["name"], idx, len(res["code"]), idx, len(res["data"]),
               res["grid"], res["block"], res["rtl_active"],
               res["rtl_total"]))
    out.append("};\n")
    out.append("#define AURORA_TIMING_VECTOR_COUNT %d\n" % len(results))
    out.append("\n#endif\n")

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(out), encoding="utf-8")
    print(f"wrote {path} ({len(results)} kernels)")
    for res in results:
        print(f"  {res['name']:20s} code={len(res['code']):3d} "
              f"data={len(res['data']):4d}B grid={res['grid']} "
              f"block={res['block']:3d} rtl_active={res['rtl_active']:5d} "
              f"rtl_total={res['rtl_total']:5d} emu_cycles={res['emu_cycles']}")

    if args.json_path:
        json_path = Path(args.json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps({
            "set": "timing-fit",
            "model_version": "g8timing-v2",
            "note": "Fit kernels; goldens come from sw/aurora_asm/emu.py.",
            "kernels": [
                {
                    "name": res["name"],
                    "source": src,
                    "grid": res["grid"],
                    "block": res["block"],
                    "code_words": len(res["code"]),
                    "gold_base": res["gold_base"],
                    "gold_bytes": res["gold_bytes"],
                    "emu_cycles": res["emu_cycles"],
                }
                for res, (_, src, _, _, _, _) in zip(results, KERNELS)
            ],
        }, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
