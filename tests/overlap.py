"""Reference model for the opt-in A5d.2 graphics/compute overlap scheduler.

This is a small, independent scheduling/ordering model used by
``tests/test_overlap.py``. It mirrors the bounded RTL contract:

* default (overlap disabled) executes one command at a time on the shared
  engine, one queue at a time;
* with overlap enabled a graphics DRAW parks once it reaches its autonomous
  fixed-function stage, leaving the CP free to execute compute-class queue
  commands on an independent physical engine while the graphics head/fence
  remain at the DRAW until it completes;
* each queue keeps independent head/fence state, and compute commands retire
  (braided) while the graphics command is parked;
* a graphics/compute same-line write collision during the parked window is a
  loud hazard: both contexts fault with code 0x5f and preserve their heads;
* host control rejects reserved bits and writes while busy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

FAULT_OVERLAP = 0x5F
REJECT_RESERVED_CTL = 1
REJECT_BUSY = 2
REJECT_READONLY = 3


@dataclass
class Command:
    opcode: int
    fence: int
    head_bytes: int = 0x10
    writes: set[int] = field(default_factory=set)


@dataclass
class QueueCtx:
    ctx: int
    engine: int
    commands: list[Command]
    head: int = 0
    fence_ack: int = 0
    fault: int = 0
    pc: int = 0

    def done(self) -> bool:
        return self.pc >= len(self.commands) and self.fault == 0

    def current(self) -> Command | None:
        if self.pc >= len(self.commands):
            return None
        return self.commands[self.pc]

    def retire(self) -> None:
        cmd = self.commands[self.pc]
        self.head += cmd.head_bytes
        self.fence_ack = max(self.fence_ack, cmd.fence)
        self.pc += 1


@dataclass
class OverlapModel:
    enabled: bool = False
    queues: list[QueueCtx] = field(default_factory=list)
    parked: QueueCtx | None = None
    parked_writes: set[int] = field(default_factory=set)
    compute_writes: set[int] = field(default_factory=set)
    parks: int = 0
    parked_cycles: int = 0
    overlap_cycles: int = 0
    braid_retired: int = 0
    hazards: int = 0
    last_park_ctx: int = 0
    last_park_opcode: int = 0
    rejects: int = 0
    last_reject: int = 0
    fault: int = 0

    def graphics_like(self, q: QueueCtx) -> bool:
        return q.engine in (0, 1)

    def compute_like(self, q: QueueCtx) -> bool:
        return q.engine == 2

    def validate_ctl(self, value: int, busy: bool) -> bool:
        if value & ~0x3:
            self.rejects += 1
            self.last_reject = REJECT_RESERVED_CTL
            self.fault = FAULT_OVERLAP
            return False
        if busy:
            self.rejects += 1
            self.last_reject = REJECT_BUSY
            self.fault = FAULT_OVERLAP
            return False
        self.enabled = bool(value & 1)
        return True

    def write_ro(self) -> None:
        self.rejects += 1
        self.last_reject = REJECT_READONLY
        self.fault = FAULT_OVERLAP

    def _park(self, q: QueueCtx) -> None:
        cmd = q.current()
        assert cmd is not None
        self.parked = q
        self.parked_writes = set(cmd.writes)
        self.compute_writes = set()
        self.parks += 1
        self.last_park_ctx = q.ctx
        self.last_park_opcode = cmd.opcode
        q.pc += 1  # command is executing but head/fence retire on completion

    def _finish_parked(self) -> None:
        q = self.parked
        assert q is not None
        cmd = q.commands[q.pc - 1]
        q.head += cmd.head_bytes
        q.fence_ack = max(q.fence_ack, cmd.fence)
        self.parked = None
        self.parked_writes.clear()
        self.compute_writes.clear()

    def _run_compute_cmd(self, q: QueueCtx) -> Command | None:
        cmd = q.current()
        if cmd is None:
            return None
        if self.parked is not None:
            self.overlap_cycles += 1
            if self.parked_writes & cmd.writes:
                self.hazards += 1
                self.fault = FAULT_OVERLAP
                self.parked.fault = FAULT_OVERLAP
                q.fault = FAULT_OVERLAP
                self.parked = None
                self.parked_writes.clear()
                self.compute_writes.clear()
                return None
            self.compute_writes |= cmd.writes
        q.retire()
        if self.parked is not None:
            self.braid_retired += 1
        return cmd

    def step_serial(self) -> int:
        """One scheduler step in default serial mode; returns retired count."""
        if self.parked is not None:
            self._finish_parked()
            return 1
        for q in self.queues:
            if q.current() is not None and q.fault == 0:
                q.retire()
                return 1
        return 0

    def run_serial(self, max_steps: int = 1000) -> int:
        steps = 0
        while steps < max_steps:
            if self.parked is None and all(q.done() for q in self.queues):
                break
            if self.step_serial() == 0:
                break
            steps += 1
        return steps

    def run_overlap(self, max_steps: int = 1000) -> int:
        if not self.enabled:
            return self.run_serial(max_steps)
        steps = 0
        while steps < max_steps:
            if self.parked is None and all(q.done() for q in self.queues):
                break
            if self.parked is not None:
                self.parked_cycles += 1
                # Graphics fixed-function runs concurrently with any runnable
                # compute-class queue command.
                ran_compute = False
                for q in self.queues:
                    if self.compute_like(q) and q.fault == 0:
                        cmd = self._run_compute_cmd(q)
                        if cmd is not None:
                            ran_compute = True
                            break
                        if q.fault:
                            break
                if self.parked is not None and not ran_compute:
                    # Fixed-function stage eventually completes on its own.
                    self._finish_parked()
                steps += 1
                continue
            # Start a runnable graphics command; park DRAW immediately in the
            # model when a fixed-function stage is present. Non-DRAW commands
            # retire on the shared front-end.
            started = False
            for q in self.queues:
                if q.fault != 0:
                    continue
                cmd = q.current()
                if cmd is None:
                    continue
                if self.graphics_like(q) and cmd.opcode == 2:
                    self._park(q)
                    started = True
                    break
                q.retire()
                started = True
                break
            if not started:
                break
            steps += 1
        return steps


def make_scenario(enabled: bool = False, hazard: bool = False) -> OverlapModel:
    gfx_cmd = Command(opcode=2, fence=0x101, head_bytes=0x10,
                      writes={0x10000} if hazard else {0x4000})
    gfx_fence = Command(opcode=5, fence=0x101, head_bytes=0x10)
    # The model carries the DRAW fence on the DRAW itself for simplicity.
    gfx = QueueCtx(ctx=1, engine=1, commands=[gfx_cmd])
    cmp_cmds = [
        Command(opcode=1, fence=0x201, head_bytes=0x10,
                writes={0x10000} if hazard else {0x20000}),
        Command(opcode=1, fence=0x202, head_bytes=0x10,
                writes={0x10000} if hazard else {0x21000}),
    ]
    cmp = QueueCtx(ctx=3, engine=2, commands=cmp_cmds)
    _ = gfx_fence
    return OverlapModel(enabled=enabled, queues=[gfx, cmp])
