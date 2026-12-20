#!/usr/bin/env python3
"""Verilator test for the in-GPU PicoRV32 firmware processor.

Builds the RV32IC firmware image, then runs the self-checking `--mcu-test`
inside `aurora_sim`.  The test covers firmware boot from local SRAM, heartbeat
and mailbox, the GPU-memory aperture, MCU-driven CP ring configuration,
doorbell, TIMESTAMP+FENCE completion, head writeback, CP status, mailbox and
hardware preemption, context save/restore, a second ring submission, nested
IRQ delivery/tail-chaining, idle→wake counters/latency, the safe-boot update
handshake, and the A2 firmware queue scheduler (priority, packet mode, queue
doorbell/completion, workgroup-boundary preemption/resume, queue fault
isolation/reset, legacy coexistence and the service opcode split).

The runner checks every named stage, not just the final banner, so a stage that
silently regresses (or is removed) fails the test.

Usage:
    python3 tests/run_gpu_mcu_sim.py [--sim PATH] [--skip-build]

Exits with code 77 (CTest SKIP) when the simulator has not been built yet.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SIM = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
FW_BIN = os.path.join(ROOT, "build", "gpu-fw", "gpu_fw.bin")
FW_SRC = os.path.join(ROOT, "sw", "gpu-fw")

# Every stage printed by run_mcu_test() in sim/main.cpp.  Keep in sync.
REQUIRED_STAGES = [
    "mcu-ready",
    "mcu-heartbeat",
    "mcu-mailbox-echo",
    "mcu-mailbox-heartbeat",
    "mcu-heartbeat-advance",
    "mcu-mem-aperture",
    "mcu-iommu-selftest",
    "mcu-iommu-status",
    "mcu-iommu-remap",
    "mcu-iommu-remap-ro",
    "mcu-iommu-fault-read",
    "mcu-iommu-fault-status",
    "mcu-iommu-fault-addr",
    "mcu-iommu-clear",
    "mcu-iommu-cleared",
    "mcu-cp-owner",
    "mcu-ctx-config",
    "mcu-cp-doorbell",
    "mcu-cp-fence",
    "mcu-cp-head",
    "mcu-cp-status",
    "mcu-cp-timestamp",
    "mcu-cp-rtl-head",
    "mcu-cp-rtl-fence",
    "mcu-preempt",
    "mcu-context-state",
    "mcu-cp-post-preempt",
    "mcu-preempt-hook",
    "mcu-context-restore",
    "mcu-context-restored",
    "mcu-cp-restored",
    "mcu-ring2-doorbell",
    "mcu-ring2-fence",
    "mcu-ring2-head",
    "mcu-ring2-timestamp",
    "mcu-ctx0-ring-doorbell",
    "mcu-ctx1-config",
    "mcu-ctx1-doorbell",
    "mcu-ctx1-fence",
    "mcu-ctx1-head",
    "mcu-ctx1-timestamp",
    "mcu-ctx0-timestamp",
    "mcu-ctx-state-0",
    "mcu-ctx-state-1",
    "mcu-ctx-count",
    "mcu-ctx0-switch",
    "mcu-ctx0-head",
    "mcu-ctx0-fence",
    "mcu-dispatch-launch",
    "mcu-dispatch-output",
    "mcu-dispatch-head",
    "mcu-dispatch-status",
    "mcu-dispatch-fence",
    "mcu-irq-armed",
    "mcu-irq-ping",
    "mcu-irq-count",
    "mcu-irq-disarm",
    "mcu-irq-rearm",
    "mcu-irq-nested-hold",
    "mcu-irq-nested-ping",
    "mcu-irq-pending-nest",
    "mcu-irq-nested-launch",
    "mcu-irq-nested-output",
    "mcu-irq-nest-max",
    "mcu-irq-nested-total",
    "mcu-irq-order",
    "mcu-irq-lost",
    "mcu-irq-no-trap",
    "mcu-irq-redisarm",
    "mcu-idle-enter",
    "mcu-idle-count",
    "mcu-idle-cycles",
    "mcu-idle-cp-mask",
    "mcu-idle-wake-ping",
    "mcu-idle-wake-count",
    "mcu-idle-latency",
    "mcu-idle-wake-doorbell",
    "mcu-idle-wake-doorbell-count",
    "mcu-idle-disabled",
    "mcu-idle-final-counters",
    "mcu-boot-info",
    "mcu-update-bad",
    "mcu-update-good",
    "mcu-update-status",
    # A2 firmware queue scheduler + service split
    "mcu-sched-init",
    "mcu-sched-bad-desc",
    "mcu-sched-q0-config",
    "mcu-sched-q0-doorbell",
    "mcu-sched-q1-config",
    "mcu-sched-q1-doorbell",
    "mcu-sched-ready",
    "mcu-sched-priority-enable",
    "mcu-sched-priority-done",
    "mcu-sched-priority-order",
    "mcu-sched-fence-irq",
    "mcu-sched-priority-output",
    "mcu-sched-pkt-disable",
    "mcu-sched-packet-mode",
    "mcu-sched-packet-done",
    "mcu-sched-preempt-disable",
    "mcu-sched-preempt-running",
    "mcu-sched-preempt-launched",
    "mcu-sched-preempt-request",
    "mcu-sched-preempt-paused",
    "mcu-sched-preempt-paused-output",
    "mcu-sched-preempt-b-output",
    "mcu-sched-resume",
    "mcu-sched-preempt-resumed",
    "mcu-sched-fault-disable",
    "mcu-sched-fault-isolated",
    "mcu-sched-fault-reset",
    "mcu-sched-disable",
    "mcu-sched-legacy-doorbell",
    "mcu-sched-legacy-direct",
    "mcu-sched-legacy-regression",
    "mcu-kcmd-config",
    "mcu-kcmd-bad-ring-cfg",
    "mcu-kcmd-bad-doorbell",
    "mcu-kcmd-doorbell",
    "mcu-kcmd-ring-drain",
    "mcu-kcmd-queues-ready",
    "mcu-kcmd-parallel-done",
    "mcu-kcmd-parallel-output",
    "mcu-kcmd-bad-engine",
    "mcu-kcmd-fault-recovery",
    "mcu-kcmd-bad-ring",
    "mcu-kcmd-bad-vm",
    "mcu-kcmd-bad-perm",
    "mcu-kcmd-enable-ops",
    "mcu-kcmd-query-status",
    "mcu-kcmd-reset",
    "mcu-kcmd-preempt-running",
    "mcu-kcmd-preempt-paused",
    "mcu-kcmd-preempt-reset",
    "mcu-svc-pwr-ctl",
    "mcu-svc-pwr-status",
    "mcu-svc-pwr-restore",
    "mcu-svc-boot-info",
    "mcu-svc-update-check",
    # A2b time-slice quantum + host/user doorbell MMIO
    "mcu-a2b-init",
    "mcu-a2b-db-config",
    "mcu-a2b-db-unmapped",
    "mcu-a2b-db-owner",
    "mcu-a2b-db-engine",
    "mcu-a2b-db-fault",
    "mcu-a2b-db-reserved",
    "mcu-a2b-db-disabled",
    "mcu-a2b-db-accepted",
    "mcu-a2b-db-state",
    "mcu-a2b-ts-ready",
    "mcu-a2b-quantum-config",
    "mcu-a2b-timeslice-done",
    "mcu-a2b-graphics-fallback",
    # A2c firmware packet producer + verified boot/update rollback
    "mcu-a2c-pkt-control-job",
    "mcu-a2c-pkt-control-ring-hdr",
    "mcu-a2c-pkt-control-ring-ts",
    "mcu-a2c-pkt-control-ring-fence",
    "mcu-a2c-pkt-control-done",
    "mcu-a2c-pkt-dispatch-job",
    "mcu-a2c-pkt-dispatch-ring",
    "mcu-a2c-pkt-dispatch-desc0",
    "mcu-a2c-pkt-dispatch-desc1",
    "mcu-a2c-pkt-dispatch-done",
    "mcu-a2c-boot-pending",
    "mcu-a2c-boot-hash-evidence",
    "mcu-a2c-reboot-ready",
    "mcu-a2c-update-applied",
    "mcu-a2c-explicit-rollback",
    "mcu-a2c-downgrade-rejected",
    "mcu-a2c-bad-payload",
    "mcu-a2c-stage-076",
    "mcu-a2c-boot-failed-reboot",
    "mcu-a2c-boot-rollback",
    "mcu-a2c-rollback-none",
    "mcu-a2c-rollback-ping",
    "mcu-a2c-recovery-update",
    "mcu-a2c-recovery-ping",
    # A2d persisted queue state + device-memory completion records
    "mcu-a2d-cq-bad-addr",
    "mcu-a2d-cq-bad-size",
    "mcu-a2d-cq-bad-entry",
    "mcu-a2d-cq-config",
    "mcu-a2d-q0-complete",
    "mcu-a2d-cq-record-complete",
    "mcu-a2d-cq-record-reset",
    "mcu-a2d-cq-record-fault",
    "mcu-a2d-cq-record-preempt",
    "mcu-a2d-cq-record-resumed",
    "mcu-a2d-persist-valid",
    "mcu-a2d-persist-reboot",
    "mcu-a2d-persist-restore",
    "mcu-a2d-persist-ready-queue",
    "mcu-a2d-persist-vm-queue",
    "mcu-a2d-persist-fault-queue",
    "mcu-a2d-rearm-done",
    "mcu-a2d-persist-wipe",
    "mcu-a2d-host-wipe",
    "mcu-a2d-wipe-reboot",
    "mcu-a2d-inflight-reboot",
    "mcu-a2d-inflight-fault",
    "mcu-a2d-inflight-meta",
    "mcu-a2d-inflight-query",
    "mcu-a2d-final-ping",
    # G7.4 service-split ownership/access control + isolated evidence
    "mcu-g74-init",
    "mcu-svc-claim-pm",
    "mcu-svc-claim-locked",
    "mcu-svc-pm-unauth",
    "mcu-svc-auth-wrong",
    "mcu-svc-claim-sec",
    "mcu-svc-sec-unauth",
    "mcu-svc-query-invalid",
    "mcu-svc-queries",
    "mcu-svc-auth-pm",
    "mcu-svc-pm-auth-ctl",
    "mcu-svc-pm-oneshot",
    "mcu-svc-pm-restore",
    "mcu-svc-sec-auth",
    "mcu-svc-sec-auth-info",
    "mcu-svc-sec-fail",
    "mcu-svc-release-wrong",
    "mcu-svc-release-pm",
    "mcu-svc-open-legacy",
    "mcu-svc-open-restore",
    "mcu-svc-clear-sec",
    "mcu-svc-clear-pm",
    "mcu-svc-session-locked",
    "mcu-svc-reset-clear",
    "mcu-svc-open-after-reset",
]


def build_firmware():
    script = os.path.join(ROOT, "scripts", "build_gpu_fw.sh")
    print("== building GPU firmware ==")
    subprocess.run(["bash", script], check=True, cwd=ROOT)


def firmware_is_stale() -> bool:
    """True when `gpu_fw.bin` is missing or older than any firmware source.

    An older image boots a firmware without the IOMMU/context stages this test
    checks, which looks exactly like an RTL regression. That misdiagnosis once
    caused the L2 set-state macro to be reverted, so never trust the binary
    without checking its inputs.
    """
    if not os.path.exists(FW_BIN):
        return True
    bin_mtime = os.path.getmtime(FW_BIN)
    for dirpath, _dirnames, filenames in os.walk(FW_SRC):
        for name in filenames:
            if os.path.getmtime(os.path.join(dirpath, name)) > bin_mtime:
                return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim", default=DEFAULT_SIM)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--max-cycles", default="20000000")
    args = parser.parse_args()

    if not os.path.exists(args.sim):
        print(f"SKIP: simulator not built at {args.sim}")
        print("      run scripts/build_sim.sh first")
        return 77

    if not args.skip_build:
        build_firmware()
    elif firmware_is_stale():
        # `--skip-build` still must not run a binary older than its sources:
        # the missing IOMMU/ctx1 stages would be reported as RTL failures.
        print("== firmware image is older than sw/gpu-fw; rebuilding ==")
        build_firmware()
    if not os.path.exists(FW_BIN):
        print(f"SKIP: firmware image missing at {FW_BIN}")
        return 77
    print(f"== firmware image: {os.path.getsize(FW_BIN)} bytes",
          flush=True)

    cmd = [args.sim, "--gpu-fw", FW_BIN, "--mcu-test",
           "--max-cycles", args.max_cycles]
    print("== running:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    sys.stdout.write(out)
    failed = [line for line in out.splitlines() if line.startswith("FAIL ")]
    missing = [name for name in REQUIRED_STAGES if f"PASS {name}" not in out]
    if proc.returncode != 0 or "GPU MCU TEST PASS" not in out or failed or missing:
        if failed:
            print("FAIL: stages reported failure:", ", ".join(failed), file=sys.stderr)
        if missing:
            print("FAIL: stages missing from output:", ", ".join(missing),
                  file=sys.stderr)
        print("FAIL: GPU MCU test did not pass", file=sys.stderr)
        return 1
    print(f"PASS: GPU MCU firmware test ({len(REQUIRED_STAGES)} stages)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
