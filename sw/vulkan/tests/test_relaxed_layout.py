#!/usr/bin/env python3
"""Python compiler test for VK_KHR_relaxed_block_layout gating and rules.

Runs the spirv2aisa CLI on the shader suite's relaxed-layout and
scalar-layout SPIR-V modules, checks the default loud rejection, the
--relaxed-block-layout acceptance, the improper-straddle rejection after
patching a vector offset, and scalarBlockLayout precedence.

Usage: test_relaxed_layout.py <spirv2aisa> <spv_dir> <out_dir> [spirv-as]
Exit: 0 pass, 1 failure.
"""
from __future__ import annotations

import os
import struct
import subprocess
import sys


def run(tool: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([tool] + args, capture_output=True, text=True,
                          timeout=120)


def block_spvasm(storage: str, decorators: str, type_lines: str,
                 members: str) -> str:
    """Build a minimal compute SPIR-V module with one block variable."""
    return f"""\
               OpCapability Shader
               OpCapability Matrix
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
{decorators}
       %void = OpTypeVoid
     %fnvoid = OpTypeFunction %void
      %float = OpTypeFloat 32
       %uint = OpTypeInt 32 0
{type_lines}
      %Block = OpTypeStruct {members}
       %ptrs = OpTypePointer {storage} %Block
        %var = OpVariable %ptrs {storage}
       %main = OpFunction %void None %fnvoid
      %entry = OpLabel
               OpReturn
               OpFunctionEnd
"""


def patch_member_offset(blob: bytes, old: int, new: int) -> bytes:
    words = list(struct.unpack("<%dI" % (len(blob) // 4), blob))
    i = 5
    while i < len(words):
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        if wc == 0:
            raise ValueError("malformed SPIR-V word count")
        if op == 72 and wc >= 5 and words[i + 3] == 35 and words[i + 4] == old:
            words[i + 4] = new
            return struct.pack("<%dI" % len(words), *words)
        i += wc
    raise ValueError("no matching OpMemberDecorate Offset found")


def main() -> int:
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    tool, spv_dir, out_dir = sys.argv[1:4]
    spirv_as = sys.argv[4] if len(sys.argv) == 5 else ""
    os.makedirs(out_dir, exist_ok=True)
    relaxed = os.path.join(spv_dir, "relaxed_layout.spv")
    scalar = os.path.join(spv_dir, "scalar_layout.spv")
    for p in (relaxed, scalar):
        if not os.path.exists(p):
            print(f"FAIL: missing shader {p}", file=sys.stderr)
            return 1

    failures: list[str] = []

    def expect(name: str, proc: subprocess.CompletedProcess[str],
               want_rc: int, needles: tuple[str, ...] = ()) -> None:
        text = proc.stdout + proc.stderr
        if proc.returncode != want_rc:
            failures.append(f"{name}: rc {proc.returncode}, want {want_rc}: "
                            f"{text.strip()}")
            return
        for needle in needles:
            if needle not in text:
                failures.append(f"{name}: missing diagnostic/needle "
                                f"{needle!r}: {text.strip()}")
        print(f"info: {name}: rc={proc.returncode}")

    common = ["--quiet", "-o", os.path.join(out_dir, "out.aisa")]
    proc = run(tool, [relaxed] + common)
    expect("relaxed default rejection", proc, 2,
           ("Offset 4", "relaxedBlockLayout"))
    proc = run(tool, [relaxed] + common + ["--relaxed-block-layout"])
    expect("relaxed accepted with extension", proc, 0)
    if proc.returncode == 0:
        size = os.path.getsize(os.path.join(out_dir, "out.aisa"))
        if size == 0 or size % 8 != 0:
            failures.append(f"relaxed output size invalid: {size}")
        else:
            print(f"info: relaxed AISA words: {size // 8}")
    proc = run(tool, [relaxed] + common +
               ["--uniform-buffer-standard-layout"])
    expect("relaxed rejected with only UBSL", proc, 2,
           ("relaxedBlockLayout",))
    proc = run(tool, [relaxed] + common +
               ["--relaxed-block-layout", "--scalar-block-layout"])
    expect("relaxed accepted with scalar precedence", proc, 0)
    proc = run(tool, [scalar] + common + ["--relaxed-block-layout"])
    expect("scalar layout rejected by relaxed-only rules", proc, 2,
           ("improperly straddle", "relaxed layout rules"))
    proc = run(tool, [scalar] + common +
               ["--relaxed-block-layout", "--scalar-block-layout"])
    expect("scalar layout accepted with scalar feature", proc, 0)

    with open(relaxed, "rb") as f:
        blob = f.read()
    patched = os.path.join(out_dir, "relaxed_bad_offset.spv")
    try:
        bad = patch_member_offset(blob, 4, 8)
    except ValueError as exc:
        failures.append(f"SPIR-V patch failed: {exc}")
    else:
        with open(patched, "wb") as f:
            f.write(bad)
        proc = run(tool, [patched] + common + ["--relaxed-block-layout"])
        expect("improperly straddling vector rejected", proc, 2,
               ("improperly straddle",))

    # ---- generated block-layout matrix (nested, arrays, matrices, tails) ----
    if spirv_as and os.access(spirv_as, os.X_OK):
        asm_dir = os.path.join(out_dir, "layout_spvasm")
        os.makedirs(asm_dir, exist_ok=True)

        def layout_case(name: str, storage: str, decorators: str,
                        type_lines: str, members: str,
                        runs: list[tuple[str, list[str], int,
                                         tuple[str, ...]]]) -> None:
            tag = name.replace(" ", "_").replace("/", "_")
            asm_path = os.path.join(asm_dir, tag + ".spvasm")
            spv_path = os.path.join(asm_dir, tag + ".spv")
            with open(asm_path, "w") as f:
                f.write(block_spvasm(storage, decorators, type_lines,
                                     members))
            ap = run(spirv_as, ["--target-env", "spv1.5", asm_path,
                                "-o", spv_path])
            if ap.returncode != 0:
                failures.append(f"{name}: spirv-as failed: "
                                f"{(ap.stdout + ap.stderr).strip()}")
                return
            for idx, (label, flags, want_rc, needles) in enumerate(runs):
                out_aisa = os.path.join(asm_dir,
                                        f"{tag}_{idx}.aisa")
                proc = run(tool, [spv_path, "--quiet", "-o", out_aisa] +
                           flags)
                expect(f"{name}: {label}", proc, want_rc, needles)

        nested_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Inner 0 Offset 4
               OpMemberDecorate %Inner 1 Offset 16
               OpMemberDecorate %Block 0 Offset 0
               OpMemberDecorate %Block 1 Offset 32
"""
        nested_types = """\
         %v3f = OpTypeVector %float 3
       %Inner = OpTypeStruct %v3f %float
"""
        layout_case(
            "nested struct relaxed vector", "StorageBuffer", nested_deco,
            nested_types, "%Inner %v3f",
            [("relaxed", ["--relaxed-block-layout"], 0, ()),
             ("default std430 rejects", [], 2,
              ("Offset 4", "std430")),
             ("scalar precedence", ["--relaxed-block-layout",
                                    "--scalar-block-layout"], 0, ())])

        straddle_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Inner 0 Offset 12
               OpMemberDecorate %Inner 1 Offset 28
               OpMemberDecorate %Block 0 Offset 0
"""
        layout_case(
            "nested improperly straddling vector", "StorageBuffer",
            straddle_deco, nested_types, "%Inner",
            [("relaxed rejects straddle",
              ["--relaxed-block-layout"], 2, ("improperly straddle",)),
             ("scalar accepts straddle",
              ["--relaxed-block-layout", "--scalar-block-layout"], 0, ())])

        tail_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Inner 0 Offset 4
               OpMemberDecorate %Inner 1 Offset 16
               OpMemberDecorate %Block 0 Offset 0
               OpMemberDecorate %Block 1 Offset 20
"""
        layout_case(
            "structure tail padding", "StorageBuffer", tail_deco,
            nested_types, "%Inner %float",
            [("relaxed rejects tail padding",
              ["--relaxed-block-layout"], 2, ("tail padding",)),
             ("default rejects tail padding", [], 2,
              ("violates the enabled std430",)),
             ("scalar allows packed tail",
              ["--relaxed-block-layout", "--scalar-block-layout"], 0, ())])

        array_deco = """\
               OpDecorate %Block Block
               OpDecorate %ArrE ArrayStride 16
               OpMemberDecorate %E 0 Offset 4
               OpMemberDecorate %Block 0 Offset 0
"""
        array_types = """\
         %v3f = OpTypeVector %float 3
           %E = OpTypeStruct %v3f
        %uint_2 = OpConstant %uint 2
        %ArrE = OpTypeArray %E %uint_2
"""
        layout_case(
            "array of relaxed-vector structs", "StorageBuffer", array_deco,
            array_types, "%ArrE",
            [("relaxed accepts", ["--relaxed-block-layout"], 0, ()),
             ("default rejects nested vector", [], 2,
              ("Offset 4", "std430"))])

        array_bad_deco = """\
               OpDecorate %Block Block
               OpDecorate %ArrE ArrayStride 8
               OpMemberDecorate %E 0 Offset 4
               OpMemberDecorate %Block 0 Offset 0
"""
        layout_case(
            "array stride alignment", "StorageBuffer", array_bad_deco,
            array_types, "%ArrE",
            [("relaxed rejects ArrayStride",
              ["--relaxed-block-layout"], 2,
              ("ArrayStride 8", "not aligned to 16"))])

        array_short_deco = """\
               OpDecorate %Block Block
               OpDecorate %ArrE ArrayStride 16
               OpMemberDecorate %E 0 Offset 4
               OpMemberDecorate %E 1 Offset 16
               OpMemberDecorate %Block 0 Offset 0
"""
        array_short_types = """\
         %v3f = OpTypeVector %float 3
           %E = OpTypeStruct %v3f %float
        %uint_2 = OpConstant %uint 2
        %ArrE = OpTypeArray %E %uint_2
"""
        layout_case(
            "array stride smaller than element", "StorageBuffer",
            array_short_deco, array_short_types, "%ArrE",
            [("relaxed rejects short ArrayStride",
              ["--relaxed-block-layout"], 2,
              ("ArrayStride 16", "smaller than element size 20"))])

        array_missing_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %E 0 Offset 4
               OpMemberDecorate %Block 0 Offset 0
"""
        layout_case(
            "missing ArrayStride", "StorageBuffer", array_missing_deco,
            array_types, "%ArrE",
            [("rejected", ["--relaxed-block-layout"], 2,
              ("missing an ArrayStride decoration",))])

        matrix_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Block 0 Offset 16
               OpMemberDecorate %Block 0 ColMajor
               OpMemberDecorate %Block 0 MatrixStride 16
               OpMemberDecorate %Block 1 Offset 64
"""
        matrix_types = """\
         %v3f = OpTypeVector %float 3
         %mat = OpTypeMatrix %v3f 3
"""
        layout_case(
            "matrix layout valid", "StorageBuffer", matrix_deco,
            matrix_types, "%mat %float",
            [("relaxed accepts", ["--relaxed-block-layout"], 0, ()),
             ("default accepts", [], 0, ())])

        matrix_wide_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Block 0 Offset 16
               OpMemberDecorate %Block 0 ColMajor
               OpMemberDecorate %Block 0 MatrixStride 32
               OpMemberDecorate %Block 1 Offset 112
"""
        layout_case(
            "matrix wide stride end", "StorageBuffer",
            matrix_wide_deco, matrix_types, "%mat %float",
            [("relaxed allows member after matrix end",
              ["--relaxed-block-layout"], 0, ())])
        matrix_wide_bad_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Block 0 Offset 16
               OpMemberDecorate %Block 0 ColMajor
               OpMemberDecorate %Block 0 MatrixStride 32
               OpMemberDecorate %Block 1 Offset 108
"""
        layout_case(
            "matrix wide stride overlap", "StorageBuffer",
            matrix_wide_bad_deco, matrix_types, "%mat %float",
            [("relaxed rejects member inside matrix stride extent",
              ["--relaxed-block-layout"], 2, ("overlaps",))])

        matrix_row_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Block 0 Offset 16
               OpMemberDecorate %Block 0 RowMajor
               OpMemberDecorate %Block 0 MatrixStride 16
               OpMemberDecorate %Block 1 Offset 64
"""
        layout_case(
            "row-major matrix tail padding", "StorageBuffer",
            matrix_row_deco, matrix_types, "%mat %float",
            [("relaxed allows member after row-major tail",
              ["--relaxed-block-layout"], 0, ())])
        matrix_row_bad_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Block 0 Offset 16
               OpMemberDecorate %Block 0 RowMajor
               OpMemberDecorate %Block 0 MatrixStride 16
               OpMemberDecorate %Block 1 Offset 60
"""
        layout_case(
            "row-major matrix tail padding reject", "StorageBuffer",
            matrix_row_bad_deco, matrix_types, "%mat %float",
            [("relaxed rejects member in row-major tail padding",
              ["--relaxed-block-layout"], 2, ("tail padding",))])

        matrix_bad_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Block 0 Offset 16
               OpMemberDecorate %Block 0 ColMajor
               OpMemberDecorate %Block 0 MatrixStride 12
"""
        layout_case(
            "matrix stride alignment", "StorageBuffer", matrix_bad_deco,
            matrix_types, "%mat",
            [("rejected", ["--relaxed-block-layout"], 2,
              ("MatrixStride 12",))])

        matrix_missing_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Block 0 Offset 16
               OpMemberDecorate %Block 0 ColMajor
"""
        layout_case(
            "missing MatrixStride", "StorageBuffer", matrix_missing_deco,
            matrix_types, "%mat",
            [("rejected", ["--relaxed-block-layout"], 2,
              ("no MatrixStride decoration",))])

        overlap_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Block 0 Offset 0
               OpMemberDecorate %Block 1 Offset 8
"""
        vec_types = """\
         %v3f = OpTypeVector %float 3
"""
        layout_case(
            "overlapping members", "StorageBuffer", overlap_deco,
            vec_types, "%v3f %float",
            [("rejected", ["--relaxed-block-layout"], 2,
              ("overlaps",))])

        missing_offset_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Block 0 Offset 0
"""
        layout_case(
            "missing member Offset", "StorageBuffer", missing_offset_deco,
            "", "%float %float",
            [("rejected", ["--relaxed-block-layout"], 2,
              ("missing an Offset decoration",))])

        runtime_last_deco = """\
               OpDecorate %Block Block
               OpDecorate %ArrF ArrayStride 4
               OpMemberDecorate %Block 0 Offset 0
"""
        runtime_last_types = "        %ArrF = OpTypeRuntimeArray %float\n"
        layout_case(
            "runtime array last member", "StorageBuffer", runtime_last_deco,
            runtime_last_types, "%ArrF",
            [("relaxed accepts", ["--relaxed-block-layout"], 0, ()),
             ("default accepts", [], 0, ())])

        runtime_bad_deco = """\
               OpDecorate %Block Block
               OpDecorate %ArrF ArrayStride 4
               OpMemberDecorate %Block 0 Offset 0
               OpMemberDecorate %Block 1 Offset 16
"""
        layout_case(
            "runtime array not last", "StorageBuffer", runtime_bad_deco,
            runtime_last_types, "%ArrF %float",
            [("rejected", ["--relaxed-block-layout"], 2,
              ("not the last",))])

        push_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Block 0 Offset 4
"""
        layout_case(
            "push constant relaxed vector", "PushConstant", push_deco,
            vec_types, "%v3f",
            [("relaxed accepts", ["--relaxed-block-layout"], 0, ()),
             ("default rejects", [], 2, ("std430",))])

        vec4_straddle_deco = """\
               OpDecorate %Block Block
               OpMemberDecorate %Block 0 Offset 4
"""
        layout_case(
            "vector improper straddle", "StorageBuffer",
            vec4_straddle_deco, "        %v4f = OpTypeVector %float 4\n",
            "%v4f",
            [("relaxed rejects", ["--relaxed-block-layout"], 2,
              ("improperly straddle",)),
             ("scalar accepts",
              ["--relaxed-block-layout", "--scalar-block-layout"], 0, ())])
    elif spirv_as:
        print(f"info: generated block-layout matrix skipped: spirv-as "
              f"not executable at {spirv_as!r}", file=sys.stderr)

    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    print("test_relaxed_layout: PASS")
    return 0

if __name__ == "__main__":
    sys.exit(main())
