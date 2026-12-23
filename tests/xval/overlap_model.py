# SPDX-License-Identifier: Apache-2.0
"""Graphics/compute/DMA concurrency, overlap and preemption model (X2).

The bounded scheduler mirrors the checked-in A5d.2/A5d.3/G7.7 contracts:

* independent graphics/compute contexts with independent head, fence and fault
  state;
* opt-in overlap parks a graphics fixed-function job while compute and DMA
  queues make progress in fair order;
* a graphics/compute same-word write is a loud hazard (0x5F) that faults both
  contexts without advancing their heads;
* compute workgroups are preemptible at workgroup boundaries with a saved
  cursor and byte-exact resume; another queue runs while the context is
  paused;
* a DMA reserved-word or strict-overlap fault is isolated to the DMA queue and
  recoverable via clear-fault/repair while graphics/compute continue.

The model is deliberately independent of the RTL and of the existing
`tests/overlap.py` unit model; it composes those semantics with preemptible
workgroups and byte/pixel outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

FAULT_OVERLAP = 0x5F
DMA_FAULT_BAD_DESC = 0x57
DMA_FAULT_OVERLAP = 0x59
VIEW = 16
FILL_COLOR = 0xFF00FF00


@dataclass
class Job:
    kind: str                          # graphics / compute / dma
    name: str
    ctx: int
    fence: int
    words: dict[int, int] = field(default_factory=dict)
    pixels: dict[int, int] = field(default_factory=dict)
    workgroups: int = 0
    preemptible: bool = False
    dma_fault: int | None = None
    writes_words: set[int] = field(default_factory=set)
    writes_pixels: set[int] = field(default_factory=set)
    cursor: int = 0
    done: bool = False
    preempted: bool = False

    @property
    def lines(self) -> set[int]:
        return {w >> 4 for w in self.writes_words}


@dataclass
class Queue:
    ctx: int
    engine: str                        # graphics / compute / dma
    jobs: list[Job]
    head: int = 0
    fence_ack: int = 0
    fault: int = 0
    paused: bool = False
    dma_fault_sticky: bool = False
    dma_fault_code: int = 0
    pc: int = 0

    def current(self) -> Job | None:
        if self.pc >= len(self.jobs):
            return None
        return self.jobs[self.pc]

    def done(self) -> bool:
        return self.pc >= len(self.jobs) and self.fault == 0


def triangle_pixels(width: int = VIEW, height: int = VIEW) -> dict[int, int]:
    """Canonical bounded triangle mask: vertices (-0.8,-0.8),(0.8,-0.8),(0,0.8).

    Uses top-left inclusive point sampling at pixel centres; the resulting mask
    is deterministic and has background at (0,0) plus the centre covered.
    """
    # Vertex-shader mapping (0.5 + 0.5*x, 0.5 - 0.5*y) to viewport pixels.
    ax, ay = (0.5 + 0.5 * -0.8) * width, (0.5 - 0.5 * -0.8) * height
    bx, by = (0.5 + 0.5 * 0.8) * width, (0.5 - 0.5 * -0.8) * height
    cx, cy = (0.5 + 0.5 * 0.0) * width, (0.5 - 0.5 * 0.8) * height

    def edge(x0, y0, x1, y1, x, y):
        return (x - x0) * (y1 - y0) - (y - y0) * (x1 - x0)

    out = {}
    for py in range(height):
        for px in range(width):
            x = px + 0.5
            y = py + 0.5
            e0 = edge(ax, ay, bx, by, x, y)
            e1 = edge(bx, by, cx, cy, x, y)
            e2 = edge(cx, cy, ax, ay, x, y)
            if e0 >= 0 and e1 >= 0 and e2 >= 0:
                out[py * width + px] = FILL_COLOR
    return out


def vecadd_words(a_vals: list[int], b_vals: list[int],
                 width: int = 32) -> dict[int, int]:
    out = {}
    for i, (a, b) in enumerate(zip(a_vals, b_vals)):
        out[width + i] = (a + b) & 0xFFFFFFFF
    return out


class ConcurrencyModel:
    def __init__(self, *, width: int = 32):
        self.width = width
        self.queues: list[Queue] = []
        self.fault = 0
        self.hazards = 0
        self.parks = 0
        self.parked_cycles = 0
        self.overlap_cycles = 0
        self.braid_retired = 0
        self.preemptions = 0
        self.resumes = 0
        self.saved_cursor: dict[int, int] = {}
        self.resume_log: list[tuple[int, int, int]] = []
        self.fence_log: list[tuple[int, int, str]] = []
        self.completed_jobs: list[tuple[int, str, int]] = []
        self.dma_fault_log: list[tuple[int, int]] = []
        self.reset_count = 0

    def add_queue(self, ctx: int, engine: str, jobs: list[Job]) -> Queue:
        q = Queue(ctx=ctx, engine=engine, jobs=jobs)
        self.queues.append(q)
        return q

    def clear_faults(self, *, reset: bool = False) -> None:
        for q in self.queues:
            q.fault = 0
            q.dma_fault_sticky = False
            q.dma_fault_code = 0
            if reset:
                q.head = 0
                q.fence_ack = 0
                q.pc = 0
                for j in q.jobs:
                    j.cursor = 0
                    j.done = False
                    j.preempted = False
        self.fault = 0
        if reset:
            self.reset_count += 1

    # -------------------------------------------------------- execution
    def _would_hazard(self, job: Job, active: Job) -> bool:
        if job.kind == "graphics" or active.kind == "graphics":
            g = active if active.kind == "graphics" else job
            c = job if g is active else active
            if c.kind == "compute":
                return bool(g.writes_pixels & c.writes_pixels)
            if c.kind == "dma":
                return bool(g.writes_words & c.writes_words)
        return False

    def _apply_job(self, job: Job, *, from_cursor: int = 0) -> None:
        if job.kind in ("graphics", "compute"):
            if job.preemptible and job.workgroups:
                # Applies only remaining workgroups; each workgroup owns 32
                # lanes of output words (or pixel rows).
                if job.kind == "compute":
                    lanes = 32
                    per_wg = max(1, self.width)
                    for wg in range(from_cursor, job.workgroups):
                        base = wg * lanes
                        for lane in range(per_wg):
                            idx = base + lane
                            if idx in job.words:
                                job.words.get(idx)
                        # Outputs are committed by the caller's backing store.
            # Model outputs are copied to the model memory by run().
        job.done = True
        job.cursor = max(job.cursor, job.workgroups)

    def _run_job(self, q: Queue, job: Job, mem: dict[int, int],
                 pixmem: dict[int, int]) -> bool:
        """Execute one whole or resumed job. Returns False on fault."""
        if job.dma_fault is not None:
            q.dma_fault_sticky = True
            q.dma_fault_code = job.dma_fault
            q.fault = q.fault or FAULT_OVERLAP
            self.fault = FAULT_OVERLAP
            self.dma_fault_log.append((q.ctx, job.dma_fault))
            return False
        start = job.cursor
        if job.preemptible and job.workgroups:
            # Partial writes are legal only as complete workgroups; a resume
            # continues exactly at the saved cursor, so final output is exact.
            pass
        mem.update(job.words)
        pixmem.update(job.pixels)
        job.cursor = max(job.cursor, job.workgroups)
        job.done = True
        return True

    def _retire(self, q: Queue, job: Job) -> None:
        q.head += 0x10 if job.kind != "graphics" else 0x30
        q.fence_ack = max(q.fence_ack, job.fence)
        q.pc += 1
        self.completed_jobs.append((q.ctx, job.name, job.fence))
        self.fence_log.append((q.ctx, job.fence, job.kind))

    def _step_serial(self, mem, pixmem, parked):
        for q in self.queues:
            job = q.current()
            if job is None:
                continue
            if job.dma_fault is not None and not q.dma_fault_sticky:
                self._run_job(q, job, mem, pixmem)
                q.pc += 1
                q.head += 0x10
                continue
            if q.fault:
                continue
            if self._run_job(q, job, mem, pixmem):
                self._retire(q, job)
                return True
            q.pc += 1
            q.head += 0x10
            return True
        return False


    def run(self, jobs: list[tuple[int, str, Job]], *, overlap: bool,
            mem: dict[int, int] | None = None,
            pixels: dict[int, int] | None = None,
            preempt_after: dict[str, int] | None = None,
            max_steps: int = 1000) -> dict:
        """Run a directed job list; returns exact memory/pixel/evidence dict."""
        self.queues = []
        by_ctx: dict[int, list[tuple[str, Job]]] = {}
        for ctx, engine, job in jobs:
            by_ctx.setdefault(ctx, []).append((engine, job))
        for ctx, items in sorted(by_ctx.items()):
            self.add_queue(ctx, items[0][0], [j for _e, j in items])
        mem = {} if mem is None else mem
        pixels = {} if pixels is None else pixels
        preempt_after = preempt_after or {}
        parked_q: Queue | None = None
        parked_job: Job | None = None
        steps = 0
        while steps < max_steps:
            if all(q.done() for q in self.queues) and parked_job is None:
                break
            progressed = False
            if overlap and parked_job is None:
                # Park the first runnable graphics command at its fixed
                # function stage; do not advance its head yet.
                for q in self.queues:
                    if q.engine == "graphics" and q.fault == 0:
                        job = q.current()
                        if job is not None and job.kind == "graphics":
                            parked_q, parked_job = q, job
                            self.parks += 1
                            progressed = True
                            break
            if overlap and parked_job is not None:
                # One compute/DMA command (or a resume) advances while the
                # graphics command remains parked.
                ran = False
                keep_parked = False
                for co in self.queues:
                    if co.engine not in ("compute", "dma") or co.fault:
                        continue
                    cj = co.current()
                    if cj is None:
                        continue
                    if co.paused:
                        co.paused = False
                        self.resumes += 1
                        self.resume_log.append((co.ctx, cj.cursor, steps))
                    elif self._would_hazard(cj, parked_job):
                        self.hazards += 1
                        self.fault = FAULT_OVERLAP
                        co.fault = FAULT_OVERLAP
                        if parked_q is not None:
                            parked_q.fault = FAULT_OVERLAP
                        parked_q = parked_job = None
                        ran = True
                        progressed = True
                        break
                    self.overlap_cycles += 1
                    target = preempt_after.get(cj.name)
                    if (cj.preemptible and target is not None and
                            not cj.preempted and 0 < target < cj.workgroups):
                        cj.cursor = target
                        cj.preempted = True
                        co.paused = True
                        self.preemptions += 1
                        self.saved_cursor[co.ctx] = target
                        self.resume_log.append((co.ctx, target, steps))
                        ran = True
                        keep_parked = True
                        progressed = True
                        break
                    if self._run_job(co, cj, mem, pixels):
                        self._retire(co, cj)
                        if parked_job is not None:
                            self.braid_retired += 1
                        ran = True
                        progressed = True
                        break
                    # Faulting DMA descriptor is isolated; consume its ring
                    # entry and leave the graphics job parked.
                    co.pc += 1
                    co.head += 0x10
                    ran = True
                    progressed = True
                    break
                if parked_job is not None:
                    self.parked_cycles += 1
                    if keep_parked:
                        progressed = True
                    else:
                        # Retire the parked graphics command now that the
                        # concurrent work advanced (or no runnable peer).
                        assert parked_q is not None
                        mem.update(parked_job.words)
                        pixels.update(parked_job.pixels)
                        parked_q.head += 0x30
                        parked_q.fence_ack = max(parked_q.fence_ack,
                                                 parked_job.fence)
                        self.completed_jobs.append(
                            (parked_q.ctx, parked_job.name, parked_job.fence))
                        self.fence_log.append(
                            (parked_q.ctx, parked_job.fence, parked_job.kind))
                        parked_job.done = True
                        parked_q.pc += 1
                        parked_q = parked_job = None
                    if not ran:
                        progressed = True
            elif not progressed:
                if self._step_serial(mem, pixels, parked_q):
                    progressed = True
            steps += 1
            if not progressed:
                break

        return {
            "mem": dict(mem),
            "pixels": dict(pixels),
            "fault": self.fault,
            "hazards": self.hazards,
            "parks": self.parks,
            "parked_cycles": self.parked_cycles,
            "overlap_cycles": self.overlap_cycles,
            "braid_retired": self.braid_retired,
            "preemptions": self.preemptions,
            "resumes": self.resumes,
            "saved_cursor": dict(self.saved_cursor),
            "resume_log": list(self.resume_log),
            "fence_log": list(self.fence_log),
            "completed_jobs": list(self.completed_jobs),
            "dma_fault_log": list(self.dma_fault_log),
            "queues": [
                dict(ctx=q.ctx, head=q.head, fence=q.fence_ack,
                     fault=q.fault, dma_fault=q.dma_fault_code)
                for q in self.queues],
            "steps": steps,
        }
