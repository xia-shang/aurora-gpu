#!/usr/bin/env bash
# Elaborate the Chisel design and build the Verilator simulator.
#
# Default flow (block-level elaboration, docs/20-block-elaboration.md):
#   1. scripts/build_blocks.sh generates
#      hw/build/rtl-blocks/{L2,GpuMcu,CP,ROP,CU}.sv (only the stale blocks are
#      regenerated);
#   2. aurora.Generator emits hw/build/rtl/AuroraTop.sv with blackbox
#      references to `L2`/`GpuMcu`/`CP`/`ROP`/`CU`;
#   3. scripts/check_block_abi.py checks the port ABI (AURORA_ABI_CHECK=0 skips);
#   4. Verilator compiles the top, the five block files and picorv32.
#
# AURORA_MONOLITHIC=1 restores the pre-pilot flow (all blocks elaborated inside
# `AuroraTop`; one SV file), for A/B testing or as a fallback.
#
# AURORA_WIDE_SIM=1 builds the A3 wide shader-cluster model (2 CUs in one
# cluster x 4 wave32 streams, 4 LSU slots) into its own directories:
# build/rtl-wide, build/rtl-blocks-wide and build/obj_dir_wide/aurora_sim.
# The default fast build stays 1 CU x 2 warps in build/rtl, build/rtl-blocks
# and build/obj_dir/aurora_sim.
# AURORA_SHARED_L1T=1 builds the opt-in G6.6q shared read-only L1T texture
# cache into build/rtl-shared-l1t, build/rtl-blocks-shared-l1t and
# build/obj_dir_shared_l1t/aurora_sim (combine with AURORA_WIDE_SIM=1 for the
# 2-CU wide shared profile in *-wide/*_wide directories; default unchanged).
# AURORA_SHARED_L0T=1 builds the opt-in G6.6q.3 shared read-only L0 texture
# line cache in front of the shared L1T service (implies AURORA_SHARED_L1T=1)
# into build/rtl-shared-l1t-l0t[-tmuN] / build/obj_dir_shared_l1t_l0t[_tmuN]
# directories (combine with AURORA_TMU_SLICES=2|4 or AURORA_WIDE_SIM=1;
# default unchanged).
# AURORA_SHARED_L0I=1 builds the opt-in G6.6q.4a shared read-only L0
# instruction-line cache on the CU instruction-fetch path into
# build/rtl-shared-l0i, build/rtl-blocks-shared-l0i and
# build/obj_dir_shared_l0i/aurora_sim (separate opt-in profile; default
# unchanged).
# AURORA_SHARED_L0I_HIER=1 builds the opt-in G6.6q.4c coherent private-CU-L1I
# plus shared-L0I hierarchy (implies AURORA_SHARED_L0I=1) into
# build/rtl-shared-l0i-hier, build/rtl-blocks-shared-l0i-hier and
# build/obj_dir_shared_l0i_hier/aurora_sim (separate opt-in profile; default
# and flat shared-L0I profiles unchanged).
# AURORA_TEX_MMU=1 builds the opt-in G6.6q.4b MMU-translated texture-address
# profile into build/rtl-texmmu, build/rtl-blocks-texmmu and
# build/obj_dir_texmmu/aurora_sim (combine with AURORA_SHARED_MMU=1 for
# *-texmmu-shared directories; default unchanged).
# AURORA_TMU_SLICES=2|4 (or AURORA_TMU4=1) builds the opt-in G6.6s bounded
# multi-slice texture requester profile into build/rtl-tmu<S>,
# build/rtl-blocks-tmu<S> and build/obj_dir_tmu<S>/aurora_sim (combine with
# AURORA_SHARED_L1T=1 for the shared-cache variant in *-shared-l1t-tmu<S>
# directories; default unchanged).
# AURORA_L1_LINE=128 builds the opt-in G4.2g.4 bounded 128 B L1D line mode
# (two ordered 64 B beats / four 32 B sectors over the unchanged 512-bit
# L1/L2 ABI) into build/rtl-l1line128[-sf][-l2line128][-l2comp][-l2sb],
# matching rtl-blocks-* and obj_dir_* directories (default 64 unchanged).
# AURORA_ROP_WIDE=1 builds the opt-in G6.5j wide ROP profile into
# build/rtl-rop-wide, build/rtl-blocks-rop-wide and
# build/obj_dir_rop_wide/aurora_sim (default unchanged).
# AURORA_ROP_ATOM=1 builds the opt-in G6.5j.4b bounded per-fragment atomic
# colour RMW slice into build/rtl-rop-atom, build/rtl-blocks-rop-atom and
# build/obj_dir_rop_atom/aurora_sim (separate profile; default unchanged).
# AURORA_TLB_INV=1 builds the opt-in G4.4 continuation bounded
# remote/device-TLB invalidation protocol into build/rtl-tlb-inv,
# build/rtl-blocks-tlb-inv and build/obj_dir_tlb_inv/aurora_sim (default
# unchanged; DTLB_CTL still resets clear).
# AURORA_ATS_PRI=1 builds the opt-in G4.4.4c bounded ATS/PRI page-request and
# invalidation service into build/rtl-atspr, build/rtl-blocks-atspr and
# build/obj_dir_atspr/aurora_sim (separate profile; implies the shared MMU and
# device-TLB invalidation hierarchy it coordinates with; default unchanged and
# ATSPRI_CTL resets clear).
# AURORA_VAIOMMU=1 builds the opt-in G4.4.4d 48-bit/four-level Vaiommu,
# hardware A/D, nested two-stage, scanout and extended ATS/PRI transport
# profile into build/rtl-vaiommu, build/rtl-blocks-vaiommu and
# build/obj_dir_vaiommu/aurora_sim (separate profile; implies sharedMMU,
# tlbInvalidation and atsPri; default unchanged and VAIOMMU/ATSPRI reset off).
# AURORA_COH_IO=1 builds the opt-in G4.4.4a bounded cross-engine coherent I/O
# invalidation and fence broadcast coordinator into build/rtl-cohio,
# build/rtl-blocks-cohio and build/obj_dir_cohio/aurora_sim (default
# unchanged; COH_IO_CTL still resets clear).
# AURORA_WEAK_MEM=1 builds the opt-in G5.xd bounded scoped-memory ordering
# slice (class-7 scoped LDG/STG/ATOM/RED/ATOMS, per-warp store buffer,
# CTA-vs-GPU ordering points) into build/rtl-weakmem,
# build/rtl-blocks-weakmem and build/obj_dir_weakmem/aurora_sim (separate
# profile; default unchanged and still faults class-7 scoped memory).
# AURORA_MCU_SHARED_MMU=1 builds the opt-in G4.4.4b MCU aperture/device-IOMMU
# shared-MMU unification profile (implies the shared GPU MMU/TLB hierarchy) into
# build/rtl-mcuio, build/rtl-blocks-mcuio and build/obj_dir_mcuio/aurora_sim
# (default unchanged; IOMMU_CTL bit0/bit1 still reset clear).
# AURORA_SCALAR_EXPORT=1 builds the A3.2 opt-in scalar/uniform datapath and
# bounded scalar export bus into build/rtl-scalar, build/rtl-blocks-scalar and
# build/obj_dir_scalar/aurora_sim_scalar (default unchanged; separate profile,
# rejected with other opt-in profiles).
# AURORA_RF_GPRS=64|128 and AURORA_RF_WAVE64=1 build the A3.4b/A3.4c opt-in
# bounded 64/128-GPR/lane physical RF and wave64 execution profile (requires
# a banked RF, e.g. AURORA_RF_BANKS=2 AURORA_OP_COLLECTOR_ENTRIES=2; separate
# rtl/obj/block directories, optional combination with AURORA_SCHEDULERS).
# AURORA_SCHED_SIMD=1 (with AURORA_SCHEDULERS=2|4 and AURORA_WARPS a multiple
# of the scheduler count, >= one resident warp per slice) builds the A3.4c
# physical multi-scheduler SIMD wrapper (one SIMTCore slice per scheduler,
# interleaved warp ownership, shared-port routers, cross-slice barriers/abort)
# and AURORA_UNIFORM_SCHED=1 with AURORA_UNIFORM_REGS=64|128
# builds the dedicated scalar/uniform scheduler and 64/128-entry uniform file;
# both use separate scale-out rtl/obj/block directories and may combine with
# the banked RF/collector/wave64 profile. Unsupported combinations (gprs not
# 32/64/128, wave64 without gprs=64/128, a 64/128-GPR/wave64 build without
# banked RF, invalid uniform-register counts, or scale-out profiles combined
# with unrelated opt-in profiles) reject loudly.
# AURORA_SCHEDULERS=2|4 builds the A3.4a opt-in bounded multi-scheduler warp
# shell (with AURORA_WARPS >= schedulers and divisible by it; default 2) into
# build/rtl-sched<S>, build/rtl-blocks-sched<S> and
# build/obj_dir_sched<S>/aurora_sim_sched<S>. The profile may be combined with
# the G3.2/G3.1b banked RF / operand collector (AURORA_RF_BANKS /
# AURORA_OP_COLLECTOR_ENTRIES) using a distinct *-rf<B>e<E> directory suffix;
# it is rejected with other opt-in profiles. Default schedulers=1 keeps the
# legacy single scheduler and every checked-in cycle contract unchanged.
#
#   scripts/build_sim.sh                    # incremental block flow
#   SKIP_RTL=1 scripts/build_sim.sh         # reuse existing SV
#   AURORA_MONOLITHIC=1 scripts/build_sim.sh
#   AURORA_WIDE_SIM=1 scripts/build_sim.sh  # wide shader-cluster model
#   BLOCK_JOBS=5 scripts/build_sim.sh       # stale blocks in parallel JVMs
#   scripts/build_sim.sh --parallel 5       # same thing
#
# BLOCK_JOBS=N (or --parallel N) runs up to N *stale* blocks in separate JVMs
# after one sbt classpath export; see docs/20 §4.4. The one-stale-block path
# stays the pre-existing single sbt run (nothing to parallelise). The switch
# changes neither the generated RTL nor the default object directory.
set -euo pipefail

# Guard the host against a runaway firtool: a global OOM at >29 GB froze the
# machine during the 64-bit/I-fetch experiment. One heavy build at a time.
# The A3.4b 64-lane wave64 profile emits one very large register-file
# writeback NBA function; its GCC address-space high-water mark exceeds 28 GB
# even though RSS is ~12.5 GB. Give that profile a larger default virtual cap
# (still bounded) while keeping the 28 GB default for all other profiles.
if [[ -z "${AURORA_VMEM_KB:-}" && ( "${AURORA_RF_WAVE64:-0}" == 1 || "${AURORA_RF_WAVE64:-0}" == true || "${AURORA_RF_WAVE64:-0}" == TRUE ) ]]; then
  ulimit -v 60000000 2>/dev/null || true
else
  ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
}

# ---- options ---------------------------------------------------------------
# BLOCK_JOBS: 0/unset = sequential single-JVM elaboration (default); N >= 1 =
# up to N parallel block JVMs; `auto` = one JVM per stale block.
BLOCK_JOBS="${BLOCK_JOBS:-0}"
PARALLEL=0
BLOCK_JOB_LIMIT=0
case "$BLOCK_JOBS" in
  0) ;;
  auto|AUTO) PARALLEL=1 ;;
  *[!0-9]*|'') echo "build_sim.sh: BLOCK_JOBS must be 0, N or auto" >&2; exit 2 ;;
  *) PARALLEL=1; BLOCK_JOB_LIMIT="$BLOCK_JOBS" ;;
esac

while (( $# )); do
  case "$1" in
    --parallel)
      PARALLEL=1
      if [[ "${2:-}" =~ ^[0-9]+$ ]]; then
        BLOCK_JOB_LIMIT="$2"; shift
      fi ;;
    --parallel=*)
      PARALLEL=1; BLOCK_JOB_LIMIT="${1#*=}"
      [[ "$BLOCK_JOB_LIMIT" =~ ^[0-9]+$ ]] || {
        echo "build_sim.sh: --parallel wants a number" >&2; exit 2; } ;;
    -h|--help) usage; exit 0 ;;
    *) echo "build_sim.sh: unknown argument '$1' (see --help)" >&2; exit 2 ;;
  esac
  shift
done
# Default system model: 1 CU x 2 warps, MMA-free. `AURORA_MMA_SIM=1` selects
# the opt-in MMA-enabled model (1 CU x 2 warps; the G3 scheduler needs >= 2).
# The MMA datapath
# expands the flattened C++ a lot, so the opt-in path defaults to one compile
# job, a much smaller Verilator output split and -O0. `AURORA_WIDE_SIM=1`
# selects the A3 wide shader-cluster model (2 CUs x 4 warps in one cluster,
# SimConfig) with separate RTL/block/object directories. Keep the default
# build byte-for-byte what every other test expects (build/obj_dir/aurora_sim).
WIDE_SIM=0
SHARED_MMU=0
SHARED_L1T=0
SHARED_L0T=0
SHARED_L0I=0
SHARED_L0I_HIER=0
TEX_MMU=0
ROP_WIDE=0
ROP_ATOM=0
TLB_INV=0
ATS_PRI=0
COH_IO=0
WEAK_MEM=0
MCU_SHARED_MMU=0
case "${AURORA_COH_IO:-0}" in
  1|true|TRUE|yes|YES) COH_IO=1; export AURORA_COH_IO=1 ;;
  *) COH_IO=0 ;;
esac
MEMFABRIC=0
case "${AURORA_MEMFABRIC:-0}" in
  1|true|TRUE|yes|YES) MEMFABRIC=1; export AURORA_MEMFABRIC=1 ;;
  *) MEMFABRIC=0 ;;
esac
case "${AURORA_WEAK_MEM:-0}" in
  1|true|TRUE|yes|YES) WEAK_MEM=1; export AURORA_WEAK_MEM=1 ;;
  *) WEAK_MEM=0 ;;
esac
case "${AURORA_ROP_WIDE:-0}" in
  1|true|TRUE|yes|YES) ROP_WIDE=1; export AURORA_ROP_WIDE=1 ;;
  *) ROP_WIDE=0 ;;
esac
case "${AURORA_ROP_ATOM:-0}" in
  1|true|TRUE|yes|YES) ROP_ATOM=1; export AURORA_ROP_ATOM=1 ;;
  *) ROP_ATOM=0 ;;
esac
case "${AURORA_TLB_INV:-0}" in
  1|true|TRUE|yes|YES) TLB_INV=1; export AURORA_TLB_INV=1 ;;
  *) TLB_INV=0 ;;
esac
case "${AURORA_ATS_PRI:-0}" in
  1|true|TRUE|yes|YES) ATS_PRI=1; export AURORA_ATS_PRI=1 ;;
  *) ATS_PRI=0 ;;
esac
VAI_MMU=0
case "${AURORA_VAIOMMU:-0}" in
  1|true|TRUE|yes|YES) VAI_MMU=1; export AURORA_VAIOMMU=1 ;;
  *) VAI_MMU=0 ;;
esac
# A3.2 opt-in scalar/uniform datapath and scalar export bus profile. It is a
# separate opt-in build (own rtl/blocks/obj directories) so the default build
# and every checked-in cycle contract are untouched.
SCALAR_EXPORT=0
case "${AURORA_SCALAR_EXPORT:-0}" in
  1|true|TRUE|yes|YES) SCALAR_EXPORT=1; export AURORA_SCALAR_EXPORT=1 ;;
  *) SCALAR_EXPORT=0 ;;
esac
# A3.4a opt-in bounded multi-scheduler warp shell profile. 1 is the legacy
# single scheduler; 2 or 4 partition the resident warps across scheduler
# contexts (separate rtl/blocks/obj directories, optionally combined with the
# banked RF/operand-collector profile). Unsupported values reject loudly.
SCHEDULERS="${AURORA_SCHEDULERS:-1}"
case "$SCHEDULERS" in
  1|2|4) ;;
  *) echo "build_sim.sh: AURORA_SCHEDULERS must be 1, 2 or 4" >&2; exit 2 ;;
esac
SCHED_PROFILE=0
if [[ "$SCHEDULERS" != "1" ]]; then SCHED_PROFILE=1; fi
export AURORA_SCHEDULERS="$SCHEDULERS"
if [[ "$SCHED_PROFILE" == 1 ]]; then
  SCHED_WARPS="${AURORA_WARPS:-2}"
  case "$SCHED_WARPS" in
    ''|*[!0-9]*)
      echo "build_sim.sh: AURORA_WARPS must be a power-of-two integer with AURORA_SCHEDULERS=$SCHEDULERS" >&2
      exit 2 ;;
  esac
  if (( SCHED_WARPS < SCHEDULERS || SCHED_WARPS % SCHEDULERS != 0 )); then
    echo "build_sim.sh: AURORA_SCHEDULERS=$SCHEDULERS requires AURORA_WARPS >= $SCHEDULERS and divisible by $SCHEDULERS (got $SCHED_WARPS)" >&2
    exit 2
  fi
fi
case "${AURORA_SHARED_MMU:-0}" in
  1|true|TRUE|yes|YES) SHARED_MMU=1; export AURORA_SHARED_MMU=1 ;;
  *) SHARED_MMU=0 ;;
esac
case "${AURORA_MCU_SHARED_MMU:-0}" in
  1|true|TRUE|yes|YES) MCU_SHARED_MMU=1; export AURORA_MCU_SHARED_MMU=1 ;;
  *) MCU_SHARED_MMU=0 ;;
esac
case "${AURORA_SHARED_L1T:-0}" in
  1|true|TRUE|yes|YES) SHARED_L1T=1; export AURORA_SHARED_L1T=1 ;;
  *) SHARED_L1T=0 ;;
esac
case "${AURORA_SHARED_L0T:-0}" in
  1|true|TRUE|yes|YES)
    SHARED_L0T=1; export AURORA_SHARED_L0T=1
    # L0T is always layered over the shared L1T service.
    SHARED_L1T=1; export AURORA_SHARED_L1T=1 ;;
  *) SHARED_L0T=0 ;;
esac
# G6.9g/rptmux combined shared L0/L1T + L0I hierarchy profile.
SHARED_HIER=0
case "${AURORA_SHARED_HIER:-0}" in
  1|true|TRUE|yes|YES)
    SHARED_HIER=1
    SHARED_L1T=1; SHARED_L0T=1; SHARED_L0I=1
    export AURORA_SHARED_HIER=1 AURORA_SHARED_L1T=1 AURORA_SHARED_L0T=1 AURORA_SHARED_L0I=1 ;;
  *) SHARED_HIER=0 ;;
esac
# G6.9g/rptmux physical 4-TMU/SM sampler replication profile.
PHYS_TMU="${AURORA_PHYS_TMU:-1}"
case "$PHYS_TMU" in
  1|4) export AURORA_PHYS_TMU="$PHYS_TMU" ;;
  *) echo "build_sim.sh: AURORA_PHYS_TMU must be 1 or 4" >&2; exit 2 ;;
esac
if [[ "$PHYS_TMU" == 4 ]]; then
  if [[ -n "${AURORA_TMU_SLICES:-}" && "${AURORA_TMU_SLICES}" != "4" ]]; then
    echo "build_sim.sh: AURORA_PHYS_TMU=4 requires AURORA_TMU_SLICES=4" >&2
    exit 2
  fi
  export AURORA_TMU_SLICES=4
fi
case "${AURORA_SHARED_L0I:-0}" in
  1|true|TRUE|yes|YES)
    SHARED_L0I=1; export AURORA_SHARED_L0I=1 ;;
  *) SHARED_L0I=0 ;;
esac
case "${AURORA_SHARED_L0I_HIER:-0}" in
  1|true|TRUE|yes|YES)
    SHARED_L0I_HIER=1; export AURORA_SHARED_L0I_HIER=1
    # The hierarchy profile implies the shared L0I service.
    SHARED_L0I=1; export AURORA_SHARED_L0I=1 ;;
  0|false|FALSE|no|NO|'')
    SHARED_L0I_HIER=0 ;;
  *)
    echo "build_sim.sh: AURORA_SHARED_L0I_HIER must be 0 or 1 (got '${AURORA_SHARED_L0I_HIER}')" >&2
    exit 2 ;;
esac
case "${AURORA_TEX_MMU:-0}" in
  1|true|TRUE|yes|YES) TEX_MMU=1; export AURORA_TEX_MMU=1 ;;
  *) TEX_MMU=0 ;;
esac
case "${AURORA_WIDE_SIM:-0}" in
  1|true|TRUE|yes|YES) WIDE_SIM=1; export AURORA_WIDE_SIM=1 ;;
  *) WIDE_SIM=0 ;;
esac
case "${AURORA_MMA_SIM:-0}" in
  1|true|TRUE|yes|YES) MMA_SIM=1 ;;
  *) MMA_SIM=0 ;;
esac
# G6.6s opt-in bounded multi-slice texture requester contexts
# (`AURORA_TMU_SLICES=2|4`, `AURORA_TMU4=1` alias for 4). Default 1 keeps the
# checked-in one-TMU-per-CU profile, RTL and object directories unchanged.
TMU4=0
case "${AURORA_TMU4:-0}" in
  1|true|TRUE|yes|YES) TMU4=1 ;;
  *) TMU4=0 ;;
esac
if [[ -n "${AURORA_TMU_SLICES:-}" ]]; then
  TMU_SLICES="${AURORA_TMU_SLICES}"
elif [[ "$TMU4" == 1 ]]; then
  TMU_SLICES=4
else
  TMU_SLICES=1
fi
case "$TMU_SLICES" in
  1|2|4) ;;
  *) echo "build_sim.sh: AURORA_TMU_SLICES must be 1, 2 or 4" >&2; exit 2 ;;
esac
if [[ "$TMU4" == 1 && "$TMU_SLICES" != "4" ]]; then
  echo "build_sim.sh: AURORA_TMU4=1 is the four-slice alias; unset AURORA_TMU_SLICES or set it to 4" >&2
  exit 2
fi
TMU_PROFILE=0
if [[ "$TMU_SLICES" != "1" ]]; then TMU_PROFILE=1; fi
export AURORA_TMU_SLICES="$TMU_SLICES"
if [[ "$TMU4" == 1 ]]; then export AURORA_TMU4=1; else unset AURORA_TMU4 || true; fi
# G3.2/G3.1b opt-in banked RF / operand collector profile
# (AURORA_RF_BANKS=2|4|8 and/or AURORA_OP_COLLECTOR_ENTRIES=1|2|4). It builds
# into its own rtl/blocks/obj directories so the default 1-bank/0-entry model
# and every checked-in cycle contract are untouched.
RF_BANKS="${AURORA_RF_BANKS:-1}"
RF_ENTRIES="${AURORA_OP_COLLECTOR_ENTRIES:-0}"
case "$RF_BANKS" in
  1|2|4|8) ;;
  *) echo "build_sim.sh: AURORA_RF_BANKS must be 1, 2, 4 or 8" >&2; exit 2 ;;
esac
case "$RF_ENTRIES" in
  0|1|2|4) ;;
  *) echo "build_sim.sh: AURORA_OP_COLLECTOR_ENTRIES must be 0, 1, 2 or 4" >&2; exit 2 ;;
esac
RF_WAVE64=0
case "${AURORA_RF_WAVE64:-0}" in
  1|true|TRUE|yes|YES) RF_WAVE64=1 ;;
  0|false|FALSE|no|NO|"") RF_WAVE64=0 ;;
  *) echo "build_sim.sh: AURORA_RF_WAVE64 must be 0/1" >&2; exit 2 ;;
esac
RF_GPRS="${AURORA_RF_GPRS:-}"
if [[ -z "$RF_GPRS" ]]; then
  if [[ "$RF_WAVE64" == 1 ]]; then RF_GPRS=64; else RF_GPRS=32; fi
fi
case "$RF_GPRS" in
  32|64|128) ;;
  *) echo "build_sim.sh: AURORA_RF_GPRS must be 32, 64 or 128" >&2; exit 2 ;;
esac
if [[ "$RF_WAVE64" == 1 && "$RF_GPRS" != "64" && "$RF_GPRS" != "128" ]]; then
  echo "build_sim.sh: AURORA_RF_WAVE64=1 requires AURORA_RF_GPRS=64 or 128" >&2
  exit 2
fi
if [[ "$RF_GPRS" != "32" && "$RF_BANKS" == "1" ]]; then
  echo "build_sim.sh: AURORA_RF_GPRS=$RF_GPRS requires banked RF (AURORA_RF_BANKS=2|4|8)" >&2
  exit 2
fi
if [[ "$RF_WAVE64" == "1" || "$RF_GPRS" == "64" || "$RF_GPRS" == "128" ]]; then
  case "${AURORA_USE_MMU:-0}" in
    1|true|TRUE|yes|YES)
      echo "build_sim.sh: 64/128-GPR/wave64 RF profile does not support AURORA_USE_MMU=1 (classic MMU fetch path)" >&2
      exit 2 ;;
  esac
fi
RF_WAVE=0
if [[ "$RF_GPRS" != "32" || "$RF_WAVE64" == 1 ]]; then RF_WAVE=1; fi
export AURORA_RF_GPRS="$RF_GPRS"
export AURORA_RF_BANKS="$RF_BANKS"
export AURORA_OP_COLLECTOR_ENTRIES="$RF_ENTRIES"
if [[ "$RF_WAVE64" == 1 ]]; then export AURORA_RF_WAVE64=1; else export AURORA_RF_WAVE64=0; fi
RF_PROFILE=0
if [[ "$RF_BANKS" != "1" || "$RF_ENTRIES" != "0" || "$RF_WAVE" == 1 ]]; then RF_PROFILE=1; fi
# G4.2g.2 opt-in L2 extension profile (128 B lines, compressed backing and/or
# per-request cache-policy sideband). Separate rtl/blocks/obj directories keep
# the default 64 B model and every checked-in cycle contract untouched.
MEMFABRIC_ORIG_L2_LINE="${AURORA_L2_LINE:-}"
L2_LINE="${AURORA_L2_LINE:-64}"
case "$L2_LINE" in
  64|128) ;;
  *) echo "build_sim.sh: AURORA_L2_LINE must be 64 or 128 (got '$L2_LINE')" >&2; exit 2 ;;
esac
export AURORA_L2_LINE="$L2_LINE"
L2_COMP=0
L2_SIDE=0
case "${AURORA_L2_COMP_BACKING:-0}" in
  1|true|TRUE|yes|YES) L2_COMP=1 ;;
  *) L2_COMP=0 ;;
esac
case "${AURORA_L2_SIDEBAND:-0}" in
  1|true|TRUE|yes|YES) L2_SIDE=1 ;;
  *) L2_SIDE=0 ;;
esac
L2X_PROFILE=0
if [[ "$L2_LINE" != "64" || "$L2_COMP" == 1 || "$L2_SIDE" == 1 ]]; then
  L2X_PROFILE=1
fi
# G4.2g.4 opt-in 128 B L1D line profile. Separate rtl/blocks/obj directories
# keep the default 64 B model and every checked-in cycle/ABI contract intact;
# it may combine with the opt-in L2X profile and sectorFill where the config
# permits them coherently.
MEMFABRIC_ORIG_L1_LINE="${AURORA_L1_LINE:-}"
L1_LINE="${AURORA_L1_LINE:-64}"
L1_X_PROFILE=0
case "$L1_LINE" in
  64) ;;
  128) L1_X_PROFILE=1 ;;
  *) echo "build_sim.sh: AURORA_L1_LINE must be 64 or 128 (got '$L1_LINE')" >&2; exit 2 ;;
esac
export AURORA_L1_LINE="$L1_LINE"
# A3.4c opt-in dedicated scalar/uniform scheduler + 64+ uniform file and
# physical multi-scheduler SIMD issue profiles. Separate opt-in build
# directories preserve the default profile; they may combine with the banked
# RF/operand-collector/64-GPR/wave64 profile and with each other, and reject
# unrelated opt-in profiles loudly.
UNIFORM_SCHED=0
case "${AURORA_UNIFORM_SCHED:-0}" in
  1|true|TRUE|yes|YES) UNIFORM_SCHED=1; export AURORA_UNIFORM_SCHED=1 ;;
  0|false|FALSE|no|NO|"") UNIFORM_SCHED=0; export AURORA_UNIFORM_SCHED=0 ;;
  *) echo "build_sim.sh: AURORA_UNIFORM_SCHED must be 0 or 1" >&2; exit 2 ;;
esac
UNIFORM_REGS="${AURORA_UNIFORM_REGS:-}"
if [[ -z "$UNIFORM_REGS" ]]; then
  if [[ "$UNIFORM_SCHED" == 1 ]]; then UNIFORM_REGS=64; else UNIFORM_REGS=16; fi
fi
case "$UNIFORM_REGS" in
  16|64|128) ;;
  *) echo "build_sim.sh: AURORA_UNIFORM_REGS must be 16, 64 or 128" >&2; exit 2 ;;
esac
if [[ "$UNIFORM_SCHED" == 0 && "$UNIFORM_REGS" != "16" ]]; then
  echo "build_sim.sh: AURORA_UNIFORM_REGS=$UNIFORM_REGS requires AURORA_UNIFORM_SCHED=1" >&2
  exit 2
fi
if [[ "$UNIFORM_SCHED" == 1 && "$UNIFORM_REGS" == "16" ]]; then
  echo "build_sim.sh: AURORA_UNIFORM_SCHED=1 requires AURORA_UNIFORM_REGS=64 or 128" >&2
  exit 2
fi
export AURORA_UNIFORM_REGS="$UNIFORM_REGS"
SCHED_SIMD=0
case "${AURORA_SCHED_SIMD:-0}" in
  1|true|TRUE|yes|YES) SCHED_SIMD=1; export AURORA_SCHED_SIMD=1 ;;
  0|false|FALSE|no|NO|"") SCHED_SIMD=0; export AURORA_SCHED_SIMD=0 ;;
  *) echo "build_sim.sh: AURORA_SCHED_SIMD must be 0 or 1" >&2; exit 2 ;;
esac
SCALE_OUT=0
if [[ "$UNIFORM_SCHED" == 1 || "$SCHED_SIMD" == 1 ]]; then SCALE_OUT=1; fi
if [[ "$SCHED_SIMD" == 1 ]]; then
  if [[ "$SCHEDULERS" != "2" && "$SCHEDULERS" != "4" ]]; then
    echo "build_sim.sh: AURORA_SCHED_SIMD=1 requires AURORA_SCHEDULERS=2 or 4" >&2
    exit 2
  fi
  if [[ -n "${AURORA_WARPS:-}" ]]; then
    if (( SCHED_WARPS < SCHEDULERS || SCHED_WARPS % SCHEDULERS != 0 )); then
      echo "build_sim.sh: AURORA_SCHED_SIMD=1 requires AURORA_WARPS >= AURORA_SCHEDULERS and divisible by it (got $SCHED_WARPS vs $SCHEDULERS)" >&2
      exit 2
    fi
  fi
  if [[ -z "${AURORA_WARPS:-}" ]]; then
    echo "build_sim.sh: AURORA_SCHED_SIMD=1 requires explicit AURORA_WARPS (multiple of $SCHEDULERS)" >&2
    exit 2
  fi
fi
if [[ "$UNIFORM_SCHED" == 1 && "$SCHED_PROFILE" == 1 && "$SCHED_SIMD" != 1 ]]; then
  echo "build_sim.sh: AURORA_UNIFORM_SCHED with AURORA_SCHEDULERS>1 requires AURORA_SCHED_SIMD=1 (physical slices)" >&2
  exit 2
fi
case "${AURORA_USE_MMU:-0}" in
  1|true|TRUE|yes|YES)
    if [[ "$SCALE_OUT" == 1 ]]; then
      echo "build_sim.sh: scale-out profiles do not support AURORA_USE_MMU=1" >&2
      exit 2
    fi ;;
esac
SF_ACTIVE=0
case "${AURORA_SECTOR_FILL:-0}" in
  1|true|TRUE|yes|YES) SF_ACTIVE=1 ;;
  *) SF_ACTIVE=0 ;;
esac
if [[ "$MEMFABRIC" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$SHARED_L0T" == 1 || "$SHARED_L0I" == 1 || "$ROP_WIDE" == 1 || "$ROP_ATOM" == 1 || "$TLB_INV" == 1 || "$ATS_PRI" == 1 || "$VAI_MMU" == 1 || "$PHYS_TMU" == 4 || "$UNIFORM_SCHED" == 1 || "$SCHED_SIMD" == 1 || "$COH_IO" == 1 || "$SCALAR_EXPORT" == 1 || "$L2X_PROFILE" == 1 || "$L1_X_PROFILE" == 1 || "$SCHED_PROFILE" == 1 || "$MCU_SHARED_MMU" == 1 || "$TEX_MMU" == 1 || "$RF_PROFILE" == 1 || "$TMU_PROFILE" == 1 || "$WEAK_MEM" == 1 || "${AURORA_SECTOR_FILL:-0}" == 1 || "${AURORA_SECTOR_FILL:-0}" == true || "${AURORA_MEMCTL:-0}" == 1 || "${AURORA_MEMCTL:-0}" == true || "${AURORA_L2_PIPE:-0}" == 1 || "${AURORA_L2_BANKED:-0}" == 1 || "${AURORA_L2_QOS:-0}" == 1 || -n "${MEMFABRIC_ORIG_L1_LINE:-}" || -n "${MEMFABRIC_ORIG_L2_LINE:-}" || -n "${AURORA_L2_COMP_BACKING:-}" || -n "${AURORA_L2_SIDEBAND:-}" || "${AURORA_USE_MMU:-0}" == 1 || "${AURORA_USE_MMU:-0}" == true || -n "${AURORA_WARPS:-}" || -n "${AURORA_NUM_CU:-}" || -n "${AURORA_CLUSTER_CUS:-}" ) ]]; then
  echo "build_sim.sh: AURORA_MEMFABRIC=1 is a separate combined coarse profile; do not combine it with other opt-in profile switches/geometry overrides" >&2
  exit 2
fi
if [[ "$MEMFABRIC" != 1 ]]; then
if [[ "$L1_X_PROFILE" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$SHARED_L0T" == 1 || "$SHARED_L0I" == 1 || "$ROP_WIDE" == 1 || "$ROP_ATOM" == 1 || "$TLB_INV" == 1 || "$ATS_PRI" == 1 || "$VAI_MMU" == 1 || "$PHYS_TMU" == 4 || "$COH_IO" == 1 || "$RF_PROFILE" == 1 || "$TMU_PROFILE" == 1 || "$SCALAR_EXPORT" == 1 || "$SCHED_PROFILE" == 1 || "$MCU_SHARED_MMU" == 1 || "$TEX_MMU" == 1 || "${AURORA_MEMCTL:-0}" == 1 || "${AURORA_MEMCTL:-0}" == true || "${AURORA_L2_PIPE:-0}" == 1 || "${AURORA_L2_BANKED:-0}" == 1 || "${AURORA_L2_QOS:-0}" == 1 ) ]]; then
  echo "build_sim.sh: AURORA_L1_LINE=128 is a separate opt-in L1D profile; do not combine it with WIDE/MMA/SHARED_*/ROP/TLB_INV/COH_IO/RF/TMU/SCALAR/SCHED/MCUIO/TEXMMU/MEMCTL/L2 pipe/banked/QoS profiles" >&2
  exit 2
fi
if [[ "$L1_X_PROFILE" == 1 && "$L2_LINE" == "128" && "$SF_ACTIVE" == 1 ]]; then
  echo "build_sim.sh: AURORA_L1_LINE=128 with AURORA_L2_LINE=128 is unsupported with AURORA_SECTOR_FILL=1" >&2
  exit 2
fi
if [[ "$SF_ACTIVE" == 1 && ( "$L2_LINE" == "128" || "$L2_COMP" == 1 ) ]]; then
  echo "build_sim.sh: AURORA_SECTOR_FILL=1 is unsupported with AURORA_L2_LINE=128 or AURORA_L2_COMP_BACKING=1 (requires 64 B uncompressed L2 path)" >&2
  exit 2
fi
if [[ "$SHARED_L0I" == 1 && "$SHARED_HIER" != 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$SHARED_L0T" == 1 || "$ROP_WIDE" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$SCALAR_EXPORT" == 1 || "$RF_PROFILE" == 1 || "$TMU_PROFILE" == 1 || "$L2X_PROFILE" == 1 || "$SCHED_PROFILE" == 1 || "${AURORA_MEMCTL:-0}" == 1 || "${AURORA_MEMCTL:-0}" == true || "${AURORA_SECTOR_FILL:-0}" == 1 || "${AURORA_L2_PIPE:-0}" == 1 || "${AURORA_L2_BANKED:-0}" == 1 || "${AURORA_L2_QOS:-0}" == 1  || "$MCU_SHARED_MMU" == 1 || "$TEX_MMU" == 1) ]]; then
  echo "build_sim.sh: AURORA_SHARED_L0I is a separate opt-in build profile; do not combine it with WIDE/MMA/SHARED_*/ROP_WIDE/TLB_INV/COH_IO/SCALAR/RF/TMU/L2X/MEMCTL/sectorFill/L2 pipe profiles (or use AURORA_SHARED_HIER=1)" >&2
  exit 2
fi
if [[ "$L2X_PROFILE" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$SHARED_L0T" == 1 || "$SHARED_L0I" == 1 || "$ROP_WIDE" == 1 || "$ROP_ATOM" == 1 || "$TLB_INV" == 1 || "$ATS_PRI" == 1 || "$VAI_MMU" == 1 || "$PHYS_TMU" == 4 || "$COH_IO" == 1 || "$RF_PROFILE" == 1 || "$TMU_PROFILE" == 1 || "$SCALAR_EXPORT" == 1 || "$SCHED_PROFILE" == 1 || "$MCU_SHARED_MMU" == 1 || "$TEX_MMU" == 1 || "$WEAK_MEM" == 1 || "$MEMFABRIC" == 1 || "$SCALE_OUT" == 1 ) ]]; then
  echo "build_sim.sh: the L2 extension profile is a separate opt-in build; do not combine AURORA_L2_LINE/AURORA_L2_COMP_BACKING/AURORA_L2_SIDEBAND with WIDE/MMA/SHARED_*/ROP_WIDE/TLB_INV/COH_IO/RF profiles" >&2
  exit 2
fi
if [[ "$RF_PROFILE" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$MCU_SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$SHARED_L0T" == 1 || "$SHARED_L0I" == 1 || "$ROP_WIDE" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$TMU_PROFILE" == 1 || "$SCALAR_EXPORT" == 1 || "$L2X_PROFILE" == 1  || "$TEX_MMU" == 1) ]]; then
  echo "build_sim.sh: the RF bank/collector/64-GPR/wave64 profile is a separate opt-in build; do not combine AURORA_RF_BANKS/AURORA_OP_COLLECTOR_ENTRIES/AURORA_RF_GPRS/AURORA_RF_WAVE64 with WIDE/MMA/SHARED_*/MCU_SHARED_MMU/ROP_WIDE/TLB_INV/COH_IO/TMU_SLICES" >&2
  exit 2
fi
if [[ "$SCALE_OUT" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$MCU_SHARED_MMU" == 1 || "$VAI_MMU" == 1 || "$PHYS_TMU" == 4 || "$MEMFABRIC" == 1 || "$SHARED_L1T" == 1 || "$SHARED_L0T" == 1 || "$SHARED_L0I" == 1 || "$SHARED_L0I_HIER" == 1 || "$ROP_WIDE" == 1 || "$ROP_ATOM" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$ATS_PRI" == 1 || "$SCALAR_EXPORT" == 1 || "$TMU_PROFILE" == 1 || "$L2X_PROFILE" == 1 || "$L1_X_PROFILE" == 1 || "$TEX_MMU" == 1 || "${AURORA_MEMCTL:-0}" == 1 || "${AURORA_MEMCTL:-0}" == true || "${AURORA_SECTOR_FILL:-0}" == 1 || "${AURORA_SECTOR_FILL:-0}" == true || "${AURORA_L2_PIPE:-0}" == 1 || "${AURORA_L2_BANKED:-0}" == 1 || "${AURORA_L2_QOS:-0}" == 1 || "$WEAK_MEM" == 1 ) ]]; then
  echo "build_sim.sh: A3.4c scale-out profiles (AURORA_SCHED_SIMD/AURORA_UNIFORM_SCHED) are separate opt-in builds; combine them only with the banked RF/operand-collector/64-GPR/wave64 and scheduler profile" >&2
  exit 2
fi
if [[ "$SCALE_OUT" == 1 && "$SCHED_PROFILE" == 1 && "$SCHED_SIMD" == 0 ]]; then
  echo "build_sim.sh: AURORA_SCHEDULERS>1 with A3.4c profiles requires AURORA_SCHED_SIMD=1" >&2
  exit 2
fi
if [[ "$WIDE_SIM" == 1 && "$MMA_SIM" == 1 ]]; then
  echo "build_sim.sh: AURORA_WIDE_SIM and AURORA_MMA_SIM are separate opt-in builds; set only one" >&2
  exit 2
fi

if [[ "$MCU_SHARED_MMU" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$SHARED_L0T" == 1 || "$SHARED_L0I" == 1 || "$ROP_WIDE" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$SCALAR_EXPORT" == 1 || "$RF_PROFILE" == 1 || "$TMU_PROFILE" == 1 || "$L2X_PROFILE" == 1 || "${AURORA_MEMCTL:-0}" == 1 || "${AURORA_MEMCTL:-0}" == true || "${AURORA_SECTOR_FILL:-0}" == 1 || "${AURORA_L2_PIPE:-0}" == 1 || "${AURORA_L2_BANKED:-0}" == 1 || "${AURORA_L2_QOS:-0}" == 1  || "$ROP_ATOM" == 1 || "$SCHED_PROFILE" == 1 || "$TEX_MMU" == 1) ]]; then
  echo "build_sim.sh: AURORA_MCU_SHARED_MMU is a separate opt-in build profile; do not combine it with WIDE/MMA/SHARED_*/ROP_WIDE/TLB_INV/COH_IO/SCALAR/RF/TMU/L2X/MEMCTL/sectorFill/L2 pipe profiles" >&2
  exit 2
fi
if [[ "$SHARED_MMU" == 1 && "$WIDE_SIM" == 1 ]]; then
  echo "build_sim.sh: AURORA_SHARED_MMU and AURORA_WIDE_SIM are separate opt-in builds; set only one" >&2
  exit 2
fi
if [[ "$SHARED_L1T" == 1 && "$SHARED_MMU" == 1 ]]; then
  echo "build_sim.sh: AURORA_SHARED_L1T and AURORA_SHARED_MMU are separate opt-in builds; set only one" >&2
  exit 2
fi
if [[ "$ROP_WIDE" == 1 && ( "$SHARED_L1T" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L0T" == 1 || "$SHARED_L0I" == 1 ) ]]; then
  echo "build_sim.sh: AURORA_ROP_WIDE and the shared L1T/MMU/L0 profiles are separate opt-in builds; set only one" >&2
  exit 2
fi
if [[ "$ROP_ATOM" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$SHARED_L0I" == 1 || "$ROP_WIDE" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$RF_PROFILE" == 1 || "$TMU_PROFILE" == 1 || "$SCALAR_EXPORT" == 1 || "$L2X_PROFILE" == 1 || "$SCHED_PROFILE" == 1 || "$MCU_SHARED_MMU" == 1  || "$TEX_MMU" == 1) ]]; then
  echo "build_sim.sh: AURORA_ROP_ATOM is a separate opt-in build profile; do not combine it with WIDE/MMA/SHARED_*/ROP_WIDE/TLB_INV/COH_IO/RF/TMU/SCALAR/L2X profiles" >&2
  exit 2
fi
if [[ ( "$ROP_WIDE" == 1 || "$ROP_ATOM" == 1 ) && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$RF_PROFILE" == 1 || "$TMU_PROFILE" == 1 || "$SCALAR_EXPORT" == 1 || "$L2X_PROFILE" == 1 || "$SCHED_PROFILE" == 1 || "$MCU_SHARED_MMU" == 1  || "$TEX_MMU" == 1) ]]; then
  echo "build_sim.sh: opt-in ROP profiles are separate builds; do not combine with other opt-in profiles" >&2
  exit 2
fi
if [[ "$TMU_PROFILE" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$ROP_WIDE" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$RF_PROFILE" == 1 || "$SCALAR_EXPORT" == 1 || "$L2X_PROFILE" == 1 || "$SCHED_PROFILE" == 1 || "$MCU_SHARED_MMU" == 1  || "$TEX_MMU" == 1) ]]; then
  echo "build_sim.sh: AURORA_TMU_SLICES/AURORA_TMU4 is a separate opt-in build; combine it only with AURORA_SHARED_L1T" >&2
  exit 2
fi
if [[ "$TLB_INV" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$ROP_WIDE" == 1 || "$COH_IO" == 1 || "$SHARED_L0I" == 1 || "$RF_PROFILE" == 1 || "$TMU_PROFILE" == 1 || "$SCALAR_EXPORT" == 1 || "$L2X_PROFILE" == 1 || "$SCHED_PROFILE" == 1 || "$MCU_SHARED_MMU" == 1  || "$TEX_MMU" == 1) ]]; then
  echo "build_sim.sh: AURORA_TLB_INV is a separate opt-in build profile; do not combine it with WIDE/MMA/SHARED_*/ROP_WIDE/COH_IO/RF/TMU/SCALAR profiles" >&2
  exit 2
fi
if [[ "$ATS_PRI" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$SHARED_L0T" == 1 || "$SHARED_L0I" == 1 || "$ROP_WIDE" == 1 || "$ROP_ATOM" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$RF_PROFILE" == 1 || "$TMU_PROFILE" == 1 || "$PHYS_TMU" == 4 || "$L1_X_PROFILE" == 1 || "$VAI_MMU" == 1 || "$SCALAR_EXPORT" == 1 || "$L2X_PROFILE" == 1 || "$SCHED_PROFILE" == 1 || "$MCU_SHARED_MMU" == 1 || "$TEX_MMU" == 1 || "${AURORA_MEMCTL:-0}" == 1 || "${AURORA_MEMCTL:-0}" == true || "${AURORA_SECTOR_FILL:-0}" == 1 || "${AURORA_SECTOR_FILL:-0}" == true || "${AURORA_L2_PIPE:-0}" == 1 || "${AURORA_L2_PIPE:-0}" == true || "${AURORA_L2_BANKED:-0}" == 1 || "${AURORA_L2_BANKED:-0}" == true || "${AURORA_L2_QOS:-0}" == 1 || "${AURORA_L2_QOS:-0}" == true) ]]; then
  echo "build_sim.sh: AURORA_ATS_PRI is a separate opt-in build profile (it implies the shared MMU and TLB invalidation hierarchy); do not combine it with other opt-in profiles" >&2
  exit 2
fi
if [[ "$VAI_MMU" == 1 && ( "$ATS_PRI" == 1 || "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$SHARED_L0T" == 1 || "$SHARED_L0I" == 1 || "$ROP_WIDE" == 1 || "$ROP_ATOM" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$RF_PROFILE" == 1 || "$TMU_PROFILE" == 1 || "$PHYS_TMU" == 4 || "$SCALAR_EXPORT" == 1 || "$L2X_PROFILE" == 1 || "$SCHED_PROFILE" == 1 || "$MCU_SHARED_MMU" == 1 || "$TEX_MMU" == 1 || "$L1_X_PROFILE" == 1 || "$WEAK_MEM" == 1 || "$MEMFABRIC" == 1 || "$SCALE_OUT" == 1 || "${AURORA_MEMCTL:-0}" == 1 || "${AURORA_MEMCTL:-0}" == true || "${AURORA_SECTOR_FILL:-0}" == 1 || "${AURORA_SECTOR_FILL:-0}" == true || "${AURORA_L2_PIPE:-0}" == 1 || "${AURORA_L2_PIPE:-0}" == true || "${AURORA_L2_BANKED:-0}" == 1 || "${AURORA_L2_BANKED:-0}" == true || "${AURORA_L2_QOS:-0}" == 1 || "${AURORA_L2_QOS:-0}" == true) ]]; then
  echo "build_sim.sh: AURORA_VAIOMMU is a separate opt-in build profile (it implies shared MMU, TLB invalidation and ATS/PRI page-request/transport); do not combine it with other opt-in profiles" >&2
  exit 2
fi
if [[ "$SCALAR_EXPORT" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$ROP_WIDE" == 1 || "$RF_PROFILE" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$TMU_PROFILE" == 1 || "$L2X_PROFILE" == 1 || "$SHARED_L0I" == 1 || "$SCHED_PROFILE" == 1 || "$MCU_SHARED_MMU" == 1  || "$TEX_MMU" == 1) ]]; then
  echo "build_sim.sh: AURORA_SCALAR_EXPORT is a separate opt-in build profile; do not combine it with WIDE/MMA/SHARED_*/ROP_WIDE/RF/TLB_INV/COH_IO/TMU profiles" >&2
  exit 2
fi
if [[ "$SHARED_L0I_HIER" == 1 && "$SHARED_HIER" == 1 ]]; then
  echo "build_sim.sh: AURORA_SHARED_L0I_HIER=1 (private-L1I + shared-L0I) and AURORA_SHARED_HIER=1 (combined shared texture/instruction hierarchy) are separate opt-in profiles; set only one" >&2
  exit 2
fi
if [[ "$PHYS_TMU" == 4 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$ROP_WIDE" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$ATS_PRI" == 1 || "$VAI_MMU" == 1 || "$L1_X_PROFILE" == 1 || "$WEAK_MEM" == 1 || "$MEMFABRIC" == 1 || "$SCALE_OUT" == 1 || "$SCALAR_EXPORT" == 1 || "$RF_PROFILE" == 1 || "$SCHED_PROFILE" == 1 || "$L2X_PROFILE" == 1 || "$MCU_SHARED_MMU" == 1 || "$TEX_MMU" == 1 || "$ROP_ATOM" == 1 || "$SHARED_L0I_HIER" == 1 ) ]]; then
  echo "build_sim.sh: AURORA_PHYS_TMU=4 is a separate opt-in profile; do not combine it with WIDE/MMA/SHARED_MMU/L0I_HIER/ROP_*/TLB_INV/COH_IO/ATS/VAI/L1X/WEAK/MEMFABRIC/SCALE_OUT/SCALAR/RF/SCHED/L2X/MEMCTL/TEX_MMU profiles (sharedL1t/sharedL0t/sharedHier are supported)" >&2
  exit 2
fi
if [[ "$PHYS_TMU" == 4 && "$SHARED_L0I" == 1 && "$SHARED_HIER" != 1 ]]; then
  echo "build_sim.sh: AURORA_PHYS_TMU=4 supports sharedL0i only as part of AURORA_SHARED_HIER=1 (standalone sharedL0i is a separate opt-in profile)" >&2
  exit 2
fi
if [[ "$COH_IO" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$ROP_WIDE" == 1 || "$TLB_INV" == 1 || "$SHARED_L0I" == 1 || "$RF_PROFILE" == 1 || "$TMU_PROFILE" == 1 || "$SCALAR_EXPORT" == 1 || "$L2X_PROFILE" == 1 || "$SCHED_PROFILE" == 1 || "$MCU_SHARED_MMU" == 1  || "$TEX_MMU" == 1) ]]; then
  echo "build_sim.sh: AURORA_COH_IO is a separate opt-in build profile; do not combine it with WIDE/MMA/SHARED_*/ROP_WIDE/TLB_INV/SHARED_L0I/RF/TMU/SCALAR profiles" >&2
  exit 2
fi
if [[ "$SCHED_PROFILE" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$ROP_WIDE" == 1 || "$ROP_ATOM" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$SHARED_L0I" == 1 || "$TMU_PROFILE" == 1 || "$SCALAR_EXPORT" == 1 || "$L2X_PROFILE" == 1 || "${AURORA_MEMCTL:-0}" == 1 || "${AURORA_MEMCTL:-0}" == true || "${AURORA_SECTOR_FILL:-0}" == 1 || "${AURORA_SECTOR_FILL:-0}" == true || "${AURORA_L2_PIPE:-0}" == 1 || "${AURORA_L2_PIPE:-0}" == true || "${AURORA_L2_BANKED:-0}" == 1 || "${AURORA_L2_BANKED:-0}" == true || "${AURORA_L2_QOS:-0}" == 1 || "${AURORA_L2_QOS:-0}" == true  || "$MCU_SHARED_MMU" == 1 || "$TEX_MMU" == 1) ]]; then
  echo "build_sim.sh: AURORA_SCHEDULERS>1 is a separate opt-in build profile; combine it only with the banked RF/operand-collector (including A3.4b 64-GPR/wave64) profile" >&2
  exit 2
fi
if [[ "$TEX_MMU" == 1 && ( "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_L1T" == 1 || "$SHARED_L0I" == 1 || "$ROP_WIDE" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$SCALAR_EXPORT" == 1 || "$RF_PROFILE" == 1 || "$TMU_PROFILE" == 1 || "$L2X_PROFILE" == 1 || "$SCHED_PROFILE" == 1 || "$MCU_SHARED_MMU" == 1 || "$ROP_ATOM" == 1 ) ]]; then
  echo "build_sim.sh: AURORA_TEX_MMU is a separate opt-in build profile; combine it only with AURORA_SHARED_MMU" >&2
  exit 2
fi
if [[ "$WEAK_MEM" == 1 && ( "$ATS_PRI" == 1 || "$L1_X_PROFILE" == 1 || "$PHYS_TMU" == 4 || "$SHARED_HIER" == 1 || "$WIDE_SIM" == 1 || "$MMA_SIM" == 1 || "$SHARED_MMU" == 1 || "$SHARED_L1T" == 1 || "$SHARED_L0T" == 1 || "$SHARED_L0I" == 1 || "$TEX_MMU" == 1 || "$ROP_WIDE" == 1 || "$ROP_ATOM" == 1 || "$TLB_INV" == 1 || "$COH_IO" == 1 || "$MCU_SHARED_MMU" == 1 || "$SCALAR_EXPORT" == 1 || "$RF_PROFILE" == 1 || "$TMU_PROFILE" == 1 || "$L2X_PROFILE" == 1 || "$SCHED_PROFILE" == 1 || "${AURORA_MEMCTL:-0}" == 1 || "${AURORA_MEMCTL:-0}" == true || "${AURORA_SECTOR_FILL:-0}" == 1 || "${AURORA_SECTOR_FILL:-0}" == true || "${AURORA_L2_PIPE:-0}" == 1 || "${AURORA_L2_PIPE:-0}" == true || "${AURORA_L2_BANKED:-0}" == 1 || "${AURORA_L2_BANKED:-0}" == true || "${AURORA_L2_QOS:-0}" == 1 || "${AURORA_L2_QOS:-0}" == true || "${AURORA_L2_COMP_BACKING:-0}" == 1 || "${AURORA_L2_SIDEBAND:-0}" == 1 || "${AURORA_USE_MMU:-0}" == 1 || "${AURORA_USE_MMU:-0}" == true ) ]]; then
  echo "build_sim.sh: AURORA_WEAK_MEM is a separate opt-in build profile; do not combine it with WIDE/MMA/SHARED_*/TEX/ROP/TLB/COH/SCHED/MEMCTL/sectorFill/L2 pipe/L2X/MMU profiles" >&2
  exit 2
fi
if [[ "$WEAK_MEM" == 1 ]]; then
  if [[ -n "${AURORA_WARPS:-}" && "${AURORA_WARPS}" != "4" ]]; then
    echo "build_sim.sh: AURORA_WEAK_MEM requires AURORA_WARPS=4 (four resident role warps)" >&2
    exit 2
  fi
  if [[ -n "${AURORA_NUM_CU:-}" && "${AURORA_NUM_CU}" != "1" ]]; then
    echo "build_sim.sh: AURORA_WEAK_MEM requires AURORA_NUM_CU=1 (bounded single-CU slice)" >&2
    exit 2
  fi
  # G5.xd opt-in bounded scoped-memory ordering/visibility profile in its own
  # RTL/block/object directories so the default build and every checked-in
  # cycle/ABI contract are untouched.
fi

fi
if [[ "$MEMFABRIC" == 1 ]]; then
  MEMFABRIC=1
  L1_LINE=128; L1_X_PROFILE=1; export AURORA_L1_LINE=128
  L2_LINE=64; L2_COMP=1; L2_SIDE=1; L2X_PROFILE=1; SF_ACTIVE=0
  export AURORA_L2_LINE=64 AURORA_L2_COMP_BACKING=1 AURORA_L2_SIDEBAND=1
  COH_IO=1; export AURORA_COH_IO=1
  export AURORA_MEMCTL=1
fi
if [[ "$MEMFABRIC" == 1 ]]; then
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-memfabric}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_memfabric}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-memfabric}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim_memfabric}"
elif [[ "$VAI_MMU" == 1 ]]; then
  # G4.4.4d opt-in 48-bit/four-level Vaiommu + hardware A/D + nested two-stage
  # + scanout + extended ATS/PRI transport in its own directories.
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-vaiommu}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_vaiommu}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-vaiommu}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$ATS_PRI" == 1 ]]; then
  # G4.4.4c opt-in bounded ATS/PRI page-request/invalidation service in its
  # own RTL/block/object directories so the default build and every checked-in
  # cycle/ABI contract are untouched.
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-atspr}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_atspr}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-atspr}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$PHYS_TMU" == 4 ]]; then
  # G6.9g/rptmux physical 4-TMU profile.  With sharedL1t/sharedL0t/sharedHier
  # the four physical TMUs expose four tagged requester ports to the shared
  # L0/L1T hierarchy in a separate combined directory; default private-cache
  # directories stay unchanged.
  PHYS_SUFFIX=""
  if [[ "$SHARED_HIER" == 1 ]]; then
    PHYS_SUFFIX="-shared-hier"
  elif [[ "$SHARED_L0T" == 1 ]]; then
    PHYS_SUFFIX="-shared-l0t"
  elif [[ "$SHARED_L1T" == 1 ]]; then
    PHYS_SUFFIX="-shared-l1t"
  fi
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-phys-tmu${PHYS_SUFFIX}}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_phys_tmu${PHYS_SUFFIX//-/_}}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-phys-tmu${PHYS_SUFFIX}}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$L1_X_PROFILE" == 1 ]]; then
  # G4.2g.4 opt-in 128 B L1D line mode in its own RTL/block/object
  # directories. The directory tag includes the coherent opt-in L2/sector
  # variants so stale block SV from a different profile is never reused.
  L1X_SUFFIX="-l1line${L1_LINE}"
  if [[ "$SF_ACTIVE" == 1 ]]; then L1X_SUFFIX+="-sf"; fi
  if [[ "$L2_LINE" != "64" ]]; then L1X_SUFFIX+="-l2line${L2_LINE}"; fi
  if [[ "$L2_COMP" == 1 ]]; then L1X_SUFFIX+="-l2comp"; fi
  if [[ "$L2_SIDE" == 1 ]]; then L1X_SUFFIX+="-l2sb"; fi
  L1X_TAG="${L1X_SUFFIX#-}"
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl${L1X_SUFFIX}}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_${L1X_TAG//-/_}}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks${L1X_SUFFIX}}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim_${L1X_TAG//-/_}}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$WEAK_MEM" == 1 ]]; then
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-weakmem}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_weakmem}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-weakmem}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$SHARED_HIER" == 1 ]]; then
  TMU_SUFFIX=""
  if [[ "$TMU_PROFILE" == 1 ]]; then TMU_SUFFIX="-tmu${TMU_SLICES}"; fi
  if [[ "$WIDE_SIM" == 1 ]]; then
    RTL_DIR="${AURORA_RTL_DIR:-build/rtl-shared-hier-wide${TMU_SUFFIX}}"
    OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_shared_hier_wide${TMU_SUFFIX//-/_}}"
    BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-shared-hier-wide${TMU_SUFFIX}}"
    JOBS="${JOBS:-1}"
  else
    RTL_DIR="${AURORA_RTL_DIR:-build/rtl-shared-hier${TMU_SUFFIX}}"
    OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_shared_hier${TMU_SUFFIX//-/_}}"
    BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-shared-hier${TMU_SUFFIX}}"
    JOBS="${JOBS:-2}"
  fi
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$COH_IO" == 1 ]]; then
  # G4.4.4a opt-in bounded cross-engine coherent I/O invalidation/fence
  # broadcast profile in its own RTL/block/object directories so the default
  # build and every checked-in cycle/ABI contract are untouched.
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-cohio}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_cohio}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-cohio}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$MCU_SHARED_MMU" == 1 ]]; then
  # G4.4.4b opt-in MCU aperture/device-IOMMU shared-MMU unification profile
  # (implies the shared GPU MMU/TLB hierarchy) in its own directories so the
  # default build and every checked-in cycle/ABI contract are untouched.
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-mcuio}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_mcuio}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-mcuio}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$TLB_INV" == 1 ]]; then
  # G4.4 continuation opt-in bounded remote/device-TLB invalidation protocol
  # in its own RTL/block/object directories so the default build and every
  # checked-in cycle contract are untouched.
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-tlb-inv}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_tlb_inv}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-tlb-inv}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$TEX_MMU" == 1 ]]; then
  # G6.6q.4b opt-in MMU-translated texture-address profile in its own
  # RTL/block/object directories so the default build and every checked-in
  # cycle contract are untouched.
  if [[ "$SHARED_MMU" == 1 ]]; then
    RTL_DIR="${AURORA_RTL_DIR:-build/rtl-texmmu-shared}"
    OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_texmmu_shared}"
    BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-texmmu-shared}"
  else
    RTL_DIR="${AURORA_RTL_DIR:-build/rtl-texmmu}"
    OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_texmmu}"
    BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-texmmu}"
  fi
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$SHARED_L0I_HIER" == 1 ]]; then
  # G6.6q.4c opt-in coherent private-CU-L1I plus shared-L0I hierarchy in its
  # own RTL/block/object directories so the default and flat shared-L0I
  # profiles keep their cycle contracts and ABIs.
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-shared-l0i-hier}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_shared_l0i_hier}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-shared-l0i-hier}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$SHARED_L0I" == 1 ]]; then
  # G6.6q.4a opt-in shared read-only L0 instruction-line cache profile in its
  # own RTL/block/object directories so the default build and its cycle
  # contracts are untouched.
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-shared-l0i}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_shared_l0i}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-shared-l0i}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$SCALAR_EXPORT" == 1 ]]; then
  # A3.2 opt-in scalar/uniform datapath and scalar export bus profile.
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-scalar}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_scalar}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-scalar}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim_scalar}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$ROP_ATOM" == 1 ]]; then
  # Opt-in G6.5j.4b bounded per-fragment atomic colour RMW profile in its own
  # RTL/block/object directories so the default build/ABI/cycles are untouched.
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-rop-atom}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_rop_atom}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-rop-atom}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$ROP_WIDE" == 1 ]]; then
  # Opt-in G6.5j wide ROP profile in its own RTL/block/object directories so
  # the default build and every checked-in cycle contract are untouched.
  if [[ "$WIDE_SIM" == 1 ]]; then
    RTL_DIR="${AURORA_RTL_DIR:-build/rtl-rop-wide-wide}"
    OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_rop_wide_wide}"
    BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-rop-wide-wide}"
    JOBS="${JOBS:-1}"
  else
    RTL_DIR="${AURORA_RTL_DIR:-build/rtl-rop-wide}"
    OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_rop_wide}"
    BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-rop-wide}"
    JOBS="${JOBS:-2}"
  fi
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$SHARED_L1T" == 1 ]]; then
  # Opt-in shared L1T texture cache profile, with or without the 2-CU wide
  # model, the G6.6s multi-slice proxy or the G6.6q.3 shared L0 line cache in
  # its own RTL/block/object directories so the default build and its cycle
  # contracts are untouched.
  TMU_SUFFIX=""
  if [[ "$TMU_PROFILE" == 1 ]]; then TMU_SUFFIX="-tmu${TMU_SLICES}"; fi
  L0_SUFFIX=""
  if [[ "$SHARED_L0T" == 1 ]]; then L0_SUFFIX="-l0t"; fi
  if [[ "$WIDE_SIM" == 1 ]]; then
    RTL_DIR="${AURORA_RTL_DIR:-build/rtl-shared-l1t-wide${L0_SUFFIX}${TMU_SUFFIX}}"
    OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_shared_l1t_wide${L0_SUFFIX//-/_}${TMU_SUFFIX//-/_}}"
    BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-shared-l1t-wide${L0_SUFFIX}${TMU_SUFFIX}}"
    JOBS="${JOBS:-1}"
  else
    RTL_DIR="${AURORA_RTL_DIR:-build/rtl-shared-l1t${L0_SUFFIX}${TMU_SUFFIX}}"
    OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_shared_l1t${L0_SUFFIX//-/_}${TMU_SUFFIX//-/_}}"
    BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-shared-l1t${L0_SUFFIX}${TMU_SUFFIX}}"
    JOBS="${JOBS:-2}"
  fi
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
elif [[ "$TMU_PROFILE" == 1 ]]; then
  # G6.6s opt-in bounded multi-slice texture requester profile in its own
  # RTL/block/object directories so default contracts stay untouched.
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-tmu${TMU_SLICES}}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_tmu${TMU_SLICES}}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-tmu${TMU_SLICES}}"
elif [[ "$SHARED_MMU" == 1 ]]; then
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-shared}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_shared}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-shared}"
elif [[ "$WIDE_SIM" == 1 ]]; then
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-wide}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_wide}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  # The 2-CU wide model's generated cc1plus units peak near 12 GB RSS, so
  # default to one compile job (two can OOM a 30 GB host with swap).
  JOBS="${JOBS:-1}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-wide}"
elif [[ "$MMA_SIM" == 1 ]]; then
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-mma}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_mma}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim_mma}"
  JOBS="${JOBS:-1}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-2000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks}"
elif [[ "$SCALE_OUT" == 1 ]]; then
  # A3.4c opt-in physical multi-scheduler SIMD / dedicated scalar-uniform
  # profile, optionally combined with the banked RF/collector/wave64 profile.
  SCALE_TAG="scale"
  if [[ "$SCHED_SIMD" == 1 ]]; then SCALE_TAG="simd${SCHEDULERS}"; elif [[ "$UNIFORM_SCHED" == 1 ]]; then SCALE_TAG="uniform"; fi
  if [[ "$SCHED_SIMD" == 1 && "$SCHED_WARPS" != "$SCHEDULERS" ]]; then
    SCALE_TAG="${SCALE_TAG}-w${SCHED_WARPS}"
  fi
  if [[ "$UNIFORM_SCHED" == 1 && "$SCHED_SIMD" == 1 ]]; then SCALE_TAG="${SCALE_TAG}-u${UNIFORM_REGS}"; fi
  if [[ "$RF_PROFILE" == 1 ]]; then
    if [[ "$RF_WAVE" == 1 ]]; then
      SCALE_TAG="${SCALE_TAG}-rf-g${RF_GPRS}"
      if [[ "$RF_WAVE64" == 1 ]]; then SCALE_TAG="${SCALE_TAG}w64"; fi
      SCALE_TAG="${SCALE_TAG}b${RF_BANKS}e${RF_ENTRIES}"
    else
      SCALE_TAG="${SCALE_TAG}-rf${RF_BANKS}e${RF_ENTRIES}"
    fi
  fi
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-${SCALE_TAG}}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_${SCALE_TAG//-/_}}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-${SCALE_TAG}}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim_${SCALE_TAG//-/_}}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  if [[ "$RF_WAVE64" == 1 ]]; then OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-2000}"; fi
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0} -DAURORA_SCALE_OUT=1"
  if [[ "$SCHED_PROFILE" == 1 ]]; then CFLAGS_OPT="${CFLAGS_OPT} -DAURORA_SCHED_SHELL=1"; fi
  if [[ "$SCHED_SIMD" == 1 ]]; then CFLAGS_OPT="${CFLAGS_OPT} -DAURORA_SCHED_SIMD=1"; fi
  if [[ "$RF_WAVE" == 1 ]]; then CFLAGS_OPT="${CFLAGS_OPT} -DAURORA_RF_WAVE=1"; fi
  if [[ "$UNIFORM_SCHED" == 1 ]]; then CFLAGS_OPT="${CFLAGS_OPT} -DAURORA_UNIFORM_SCHED=1"; fi
elif [[ "$SCHED_PROFILE" == 1 ]]; then
  # A3.4a opt-in bounded multi-scheduler warp shell profile, optionally
  # combined with the banked RF/operand collector (or A3.4b 64-GPR/wave64 RF)
  # in a distinct directory.
  RF_SUFFIX=""
  if [[ "$RF_PROFILE" == 1 ]]; then
    if [[ "$RF_WAVE" == 1 ]]; then
      RF_SUFFIX="-rf-g${RF_GPRS}"
      if [[ "$RF_WAVE64" == 1 ]]; then RF_SUFFIX="${RF_SUFFIX}w64"; fi
      RF_SUFFIX="${RF_SUFFIX}b${RF_BANKS}e${RF_ENTRIES}"
    else
      RF_SUFFIX="-rf${RF_BANKS}e${RF_ENTRIES}"
    fi
  fi
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-sched${SCHEDULERS}${RF_SUFFIX}}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_sched${SCHEDULERS}${RF_SUFFIX//-/_}}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-sched${SCHEDULERS}${RF_SUFFIX}}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim_sched${SCHEDULERS}${RF_SUFFIX//-/_}}"
  JOBS="${JOBS:-2}"
  RF_SPLIT=20000
  if [[ "$RF_WAVE64" == 1 ]]; then RF_SPLIT=2000; fi
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-$RF_SPLIT}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0} -DAURORA_SCHED_SHELL=1"
  if [[ "$RF_WAVE" == 1 ]]; then CFLAGS_OPT="${CFLAGS_OPT} -DAURORA_RF_WAVE=1"; fi
elif [[ "$RF_PROFILE" == 1 ]]; then
  RF_SUFFIX=""
  if [[ "$RF_WAVE" == 1 ]]; then
    RF_SUFFIX="-g${RF_GPRS}"
    if [[ "$RF_WAVE64" == 1 ]]; then RF_SUFFIX="${RF_SUFFIX}w64"; fi
    RF_SUFFIX="${RF_SUFFIX}b${RF_BANKS}e${RF_ENTRIES}"
  fi
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-rf${RF_SUFFIX}}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_rf${RF_SUFFIX//-/_}}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-rf${RF_SUFFIX}}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim_rf${RF_SUFFIX//-/_}}"
  JOBS="${JOBS:-2}"
  RF_SPLIT=20000
  if [[ "$RF_WAVE64" == 1 ]]; then RF_SPLIT=2000; fi
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-$RF_SPLIT}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
  if [[ "$RF_WAVE" == 1 ]]; then CFLAGS_OPT="${CFLAGS_OPT} -DAURORA_RF_WAVE=1"; fi
elif [[ "$L2X_PROFILE" == 1 ]]; then
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-l2x}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_l2x}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks-l2x}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim_l2x}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
else
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
  BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks}"
fi

# Block-elaboration pilot (docs/20-block-elaboration.md).
# build_blocks.sh reads AURORA_BLOCK_RTL_DIR from the environment, so export
# the selected (fast or wide) block directory before invoking it.
export AURORA_BLOCK_RTL_DIR="$BLOCK_RTL_DIR"
MONOLITHIC="${AURORA_MONOLITHIC:-0}"
case "$MONOLITHIC" in
  1|true|TRUE|yes|YES) MONOLITHIC=1 ;;
  *) MONOLITHIC=0 ;;
esac

# RTL paths are relative to the repository root; sbt runs from hw/.
rtl_path() { case "$1" in /*) printf '%s' "$1" ;; *) printf 'hw/%s' "$1" ;; esac; }

# ---- lock / environment ----------------------------------------------------
# Serialize heavy elaboration/Verilator builds across worktrees. A wide-model
# cc1plus translation unit can peak around 12 GB RSS; concurrent builds
# exhaust a 30 GB host and trigger the OOM killer. Wait for the shared lock.
# `AURORA_PROFILE_CHECK=1` stops after the complete profile validation and
# directory selection above, before touching `.tools`, the lock or any build
# tool; negative profile tests use that path to verify loud rejection without
# blocking behind another build or creating artifacts.
if [[ "${AURORA_PROFILE_CHECK:-0}" == "1" ]]; then
  echo "build_sim.sh: profile OK rtl=$RTL_DIR blocks=$BLOCK_RTL_DIR obj=$OBJ_DIR sim=$SIM_NAME" >&2
  exit 0
fi
exec 9>"/tmp/opencode/aurora-build.lock"
flock 9
source "$ROOT/scripts/env.sh"
cd "$ROOT"

# ---- RTL generation --------------------------------------------------------
BLOCK_ARGS=()
if [[ "$PARALLEL" == 1 ]]; then
  if (( BLOCK_JOB_LIMIT > 0 )); then
    BLOCK_ARGS+=(--parallel "$BLOCK_JOB_LIMIT")
  else
    BLOCK_ARGS+=(--parallel)
  fi
fi

if [[ "${SKIP_RTL:-0}" != "1" ]]; then
  if [[ "$MONOLITHIC" == 1 ]]; then
    "$ROOT/scripts/sbt.sh" hw "runMain aurora.Generator $RTL_DIR --monolithic"
  else
    "$ROOT/scripts/build_blocks.sh" "${BLOCK_ARGS[@]}"
    "$ROOT/scripts/sbt.sh" hw "runMain aurora.Generator $RTL_DIR"
  fi
fi

# ---- port ABI check --------------------------------------------------------
# Parallel block generation is only safe if no module is emitted twice and the
# top connects exactly the block ports; check that before Verilator spends
# minutes on a build that would fail (or, worse, silently bind a stale module).
# AURORA_ABI_CHECK=0 skips it; it is skipped for the monolithic flow, which
# does not consume the block files.
if [[ "$MONOLITHIC" == 0 && "${AURORA_ABI_CHECK:-1}" != "0" ]]; then
  TOP_SV="$(rtl_path "$RTL_DIR")/AuroraTop.sv"
  ABI_ARGS=(--top "$TOP_SV")
  ABI_OK=1
  for blk in L2 GpuMcu CP ROP CU; do
    sv="$(rtl_path "$BLOCK_RTL_DIR")/$blk.sv"
    if [[ ! -f "$sv" ]]; then
      ABI_OK=0
      break
    fi
    ABI_ARGS+=(--block "$sv")
  done
  if [[ -f "$TOP_SV" && "$ABI_OK" == 1 ]]; then
    python3 "$ROOT/scripts/check_block_abi.py" "${ABI_ARGS[@]}"
  else
    echo "[build_sim] ABI check skipped (missing generated SV; Verilator will" \
         "report the unresolved module)" >&2
  fi
fi

mkdir -p "$OBJ_DIR"

echo "[build_sim] wide=$WIDE_SIM phys_tmu=$PHYS_TMU shared_hier=$SHARED_HIER sched=$SCHEDULERS(${SCHED_WARPS:-2}w) shared_mmu=$SHARED_MMU mcu_shared_mmu=$MCU_SHARED_MMU tex_mmu=$TEX_MMU shared_l1t=$SHARED_L1T shared_l0t=$SHARED_L0T shared_l0i=$SHARED_L0I shared_l0i_hier=$SHARED_L0I_HIER weak_mem=$WEAK_MEM coh_io=$COH_IO memfabric=$MEMFABRIC ats_pri=$ATS_PRI l1x=$L1_X_PROFILE(line=$L1_LINE sf=$SF_ACTIVE) tmu_slices=$TMU_SLICES rop_wide=$ROP_WIDE rop_atom=$ROP_ATOM tlb_inv=$TLB_INV scalar=$SCALAR_EXPORT mma=$MMA_SIM rf=$RF_PROFILE(${RF_BANKS}b/${RF_ENTRIES}e,gprs=${RF_GPRS},wave64=${RF_WAVE64}) scale=$SCALE_OUT(simd=$SCHED_SIMD u=$UNIFORM_SCHED/${UNIFORM_REGS}) l2x=$L2X_PROFILE(line=$L2_LINE comp=$L2_COMP side=$L2_SIDE) monolithic=$MONOLITHIC rtl=$RTL_DIR" \
     "blocks=$BLOCK_RTL_DIR obj=$OBJ_DIR sim=$SIM_NAME" \
     "jobs=$JOBS split=$OUTPUT_SPLIT cflags=$CFLAGS_OPT" \
     "block_jobs=$([[ $PARALLEL == 1 ]] && echo "${BLOCK_JOB_LIMIT:-auto}" || echo 0)" >&2

RTL_SOURCES=()
if [[ "$MONOLITHIC" == 0 ]]; then
  # The top only references these modules; their bodies come from GenBlocks.
  # Every block file is mandatory: a missing one is an unresolved-module
  # error, not a silently smaller design. `CU.sv` contains the SIMT core, the
  # L1s and the shared memory; `CP.sv` contains DrawEngine; `GpuMcu.sv`
  # contains DeviceIommu/MMU/picorv32.
  for blk in L2 GpuMcu CP ROP CU; do
    RTL_SOURCES+=("$(rtl_path "$BLOCK_RTL_DIR")/$blk.sv")
  done
fi
RTL_SOURCES+=("$(rtl_path "$RTL_DIR")/AuroraTop.sv")
# The L2 set-state array is an external macro in both flows (block and
# monolithic): hw/rtl/l2_state_array.sv is its behavioural simulation model.
RTL_SOURCES+=("$ROOT/hw/rtl/l2_state_array.sv")

# Verilator 5.032's -O1 optimizer stalls on the default 4-way-L2 model (no
# output after several minutes); -O0 emits it quickly and only changes build
# time, not behaviour. Override with VERILATOR_OPT=-O1 to reproduce.
VERILATOR_OPT="${VERILATOR_OPT:--O0}"
# Cache generated Verilator C++ objects through the path-normalized sccache
# wrapper when available. The wrapper hashes generated headers as extra
# inputs whenever a PCH include is present, keeping cache reuse safe across
# worktrees while avoiding the uncompressed PCH cache limitation.
if [[ -z "${OBJCACHE:-}" && -x "$ROOT/scripts/sccache-wrapper.sh" && -x /usr/bin/sccache ]]; then
  export OBJCACHE="$ROOT/scripts/sccache-wrapper.sh"
fi
verilator --cc --exe --build "$VERILATOR_OPT" -j "$JOBS" \
  --output-split "$OUTPUT_SPLIT" --output-split-cfuncs "$OUTPUT_SPLIT" \
  -CFLAGS "$CFLAGS_OPT" \
  --top-module AuroraTop \
  -Mdir "$OBJ_DIR" \
  -o "$SIM_NAME" \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  "${RTL_SOURCES[@]}" sim/main.cpp \
  thirdparty/picorv32/picorv32.v
