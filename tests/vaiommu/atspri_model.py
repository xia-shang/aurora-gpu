"""Independent cycle-level reference model for the bounded ATS/PRI service.

Mirrors ``hw/src/main/scala/aurora/AtsPri.scala`` and
``docs/mmu-integration.md`` §12: four-entry PRG/PRGI FIFO, descriptor
validation (ASID/VMID/VA/range/permission/access/form/scope), ordered PRG
response handshake with backpressure, PRGI invalidation broadcast/ack wait,
retry/timeout/terminal-fault evidence, stale-epoch suppression, IRQ
pending/mask/W1C and the 15-word host window at ``0x28c4..0x28fc``.

The model is intentionally independent of the Chisel implementation and is
used by both the unit tests and the full-RTL script differential.
"""

from __future__ import annotations

QUEUE_DEPTH = 4
MAX_VA_PAGES = 64

OP_PRG, OP_PRGI = 0, 1
ACCESS_READ, ACCESS_WRITE, ACCESS_EXEC = 0, 1, 2
FORM_BOUNDED = 0
SCOPE_GLOBAL, SCOPE_VMID, SCOPE_ASID, SCOPE_VA = 0, 1, 2, 3
RESP_SUCCESS, RESP_FAILURE = 0, 2
RESP_TRANSLATE_FAULT = 1
RESP_ABORTED = 3

FAULT_NONE = 0
FAULT_BAD_DESC = 1
FAULT_DISABLED = 2
FAULT_QUEUE_FULL = 3
FAULT_UNSUPPORTED_FORM = 4
FAULT_UNSUPPORTED_OPCODE = 5
FAULT_UNSUPPORTED_ACCESS = 6
FAULT_BAD_PERMISSION = 7
FAULT_PRIVILEGE = 8
FAULT_PERMISSION = 9
FAULT_ACK_TIMEOUT = 10
FAULT_RETRY_EXHAUSTED = 11
FAULT_ABORTED = 12
FAULT_TRANSLATION = 13
FAULT_XLATE_UNSUPPORTED = 14

CAP_VALUE = 0x01403CFF

# Host window word indices relative to 0x28c4.
CAP = 0
CTL = 1
DOORBELL = 2
DESC = 3
VA_LO = 4
VA_HI = 5
RANGE_TIMEOUT = 6
STATUS = 7
QUEUE = 8
COMPLETED = 9
COUNTERS = 10
EVENTS = 11
LAST_COMPLETION = 12
LAST_FAULT = 13
IRQ = 14


def make_desc(opcode=OP_PRG, access=ACCESS_READ, perm=0b1001,
              form=FORM_BOUNDED, scope=SCOPE_GLOBAL, asid=0, vmid=0,
              user=1, reserved=0) -> int:
    return ((opcode & 3) | ((access & 7) << 2) | ((perm & 0xF) << 5) |
            ((form & 3) << 9) | ((scope & 3) << 11) |
            ((asid & 0x1FF) << 13) | ((vmid & 0xFF) << 22) |
            ((user & 1) << 30) | ((reserved & 1) << 31))


def make_range_timeout(pages=1, timeout=16, retries=2, reserved=0) -> int:
    return ((pages & 0xFF) | ((timeout & 0xFFFF) << 8) |
            ((retries & 0xF) << 24) | ((reserved & 0xF) << 28))


def tags_desc(scope: int, asid: int, vmid: int) -> int:
    return make_desc(scope=scope, asid=asid, vmid=vmid)


class AtsPriModel:
    def __init__(self) -> None:
        self.ctl_enable = False
        self.ctl_hold = False
        self.ctl_irq_enable = False
        self.ctl_engine = 0
        self.ctl_translate = False
        self.desc = 0
        self.va_lo = 0
        self.va_hi = 0
        self.range_timeout = 0
        self.irq_mask = 0
        self.irq_pend = 0
        self.queue: list[dict] = []
        self.tail_seq = 0
        self.head_seq = 0
        self.peak = 0
        self.completed = 0
        self.prg_ok = 0
        self.prgi_ok = 0
        self.timeouts = 0
        self.retries_total = 0
        self.faults = 0
        self.rejects = 0
        self.backpressure = 0
        self.stale = 0
        self.epoch = 0
        self.global_epoch = 0
        self.last_fault = dict(code=0, seq=0, opcode=0, scope=0,
                               terminal=False, attempt=0)
        self.last_comp = dict(seq=0, opcode=0, scope=0, response=0,
                              stale=False, faulted=False, exhausted=False,
                              retries=0, epoch=0)
        self.state = "idle"
        self.timer = 0
        self.retry = 0
        self.last_prg = None
        self.last_inv = None
        self.last_irq = False
        self.last_busy = False
        self.last_inv_active = False
        self.completion_log: list[dict] = []
        self.fault_log: list[dict] = []
        self.resp: list[dict] = []
        self.resp_peak = 0
        self.resp_log: list[dict] = []
        self.inv_log: list[dict] = []

    # ----------------------------------------------------------- descriptor
    def _desc_fields(self) -> dict:
        d = self.desc
        rt = self.range_timeout
        va = ((self.va_hi & 0xFFFFFFFF) << 32) | (self.va_lo & 0xFFFFFFFF)
        return dict(
            opcode=d & 3,
            access=(d >> 2) & 7,
            perm=(d >> 5) & 0xF,
            form=(d >> 9) & 3,
            scope=(d >> 11) & 3,
            asid=(d >> 13) & 0x1FF,
            vmid=(d >> 22) & 0xFF,
            user=(d >> 30) & 1,
            reserved=(d >> 31) & 1,
            va=va,
            pages=rt & 0xFF,
            timeout=(rt >> 8) & 0xFFFF,
            retries=(rt >> 24) & 0xF,
            range_reserved=(rt >> 28) & 0xF,
        )

    def _validate(self) -> tuple[bool, int, dict]:
        f = self._desc_fields()
        if self.ctl_translate and f["opcode"] == OP_PRG and \
                self.ctl_engine > 5:
            return False, FAULT_BAD_DESC, f
        if f["form"] != FORM_BOUNDED:
            return False, FAULT_UNSUPPORTED_FORM, f
        if f["opcode"] not in (OP_PRG, OP_PRGI):
            return False, FAULT_UNSUPPORTED_OPCODE, f
        if f["access"] not in (ACCESS_READ, ACCESS_WRITE, ACCESS_EXEC):
            return False, FAULT_UNSUPPORTED_ACCESS, f
        needs_va = (f["opcode"] == OP_PRG or f["scope"] == SCOPE_VA)
        scope_ok = (f["opcode"] != OP_PRG or f["scope"] == SCOPE_GLOBAL)
        aligned = (f["va"] & 0xFFF) == 0
        canonical_low = (f["va"] >> 39) == 0
        pages_ok = 1 <= f["pages"] <= MAX_VA_PAGES
        page_idx = (f["va"] >> 12) & 0x7FFFFFF
        end_ok = page_idx + f["pages"] <= (1 << 27)
        va_ok = aligned and canonical_low and pages_ok and end_ok
        basic_ok = (f["reserved"] == 0 and f["range_reserved"] == 0 and
                    scope_ok and (not needs_va or va_ok))
        if not basic_ok:
            return False, FAULT_BAD_DESC, f
        perm = f["perm"]
        r, w, x, u = perm & 1, (perm >> 1) & 1, (perm >> 2) & 1, (perm >> 3) & 1
        if (r | w | x) == 0 or (w and not r):
            return False, FAULT_BAD_PERMISSION, f
        if f["user"] != u:
            return False, FAULT_PRIVILEGE, f
        if f["access"] == ACCESS_READ:
            access_ok = bool(r)
        elif f["access"] == ACCESS_WRITE:
            access_ok = bool(w and r)
        else:
            access_ok = bool(x)
        if not access_ok:
            return False, FAULT_PERMISSION, f
        return True, FAULT_NONE, f

    # ------------------------------------------------------------- events
    def _events(self, host_wr, host_wdata, prg_ready, inv_busy, inv_ack,
                start_block) -> dict:
        valid, code, f = self._validate()
        doorbell = host_wr is not None and host_wr == DOORBELL and \
            bool(host_wdata & 1)
        enq_accept = (doorbell and self.ctl_enable and valid and
                      len(self.queue) < QUEUE_DEPTH)
        enq_fault = doorbell and not enq_accept
        enq_fault_code = (FAULT_DISABLED if not self.ctl_enable else
                          (code if not valid else FAULT_QUEUE_FULL))
        ctl_abort = (host_wr is not None and host_wr == CTL and
                     bool((host_wdata >> 3) & 1))
        head = self.queue[0] if self.queue else None
        head_avail = head is not None
        head_stale = (head_avail and head["opcode"] == OP_PRGI and
                      head["scope"] != SCOPE_GLOBAL and
                      head["global_epoch"] != self.global_epoch)
        stale_fire = self.state == "idle" and head_avail and head_stale
        start_prg = (self.state == "idle" and head_avail and not head_stale
                     and head["opcode"] == OP_PRG and not ctl_abort)
        start_inv = (self.state == "idle" and head_avail and not head_stale
                     and head["opcode"] == OP_PRGI and not start_block
                     and not ctl_abort)
        start_blocked = (self.state == "idle" and head_avail and
                         not head_stale and head["opcode"] == OP_PRGI and
                         start_block)
        prg_abort_fire = ctl_abort and self.state == "prg_resp" and head_avail
        inv_abort_fire = (ctl_abort and head_avail and
                          self.state in ("inv_dispatch", "inv_wait"))
        abort_fire = prg_abort_fire or inv_abort_fire
        resp_pop = (len(self.resp) > 0 and not self.ctl_hold and prg_ready)
        resp_space = (len(self.resp) < QUEUE_DEPTH) or resp_pop
        prg_clean = (self.state == "prg_resp" and head_avail and
                     not self.ctl_hold and resp_space and
                     not prg_abort_fire)
        inv_pulse = (self.state == "inv_dispatch" and head_avail and
                     not inv_busy and not abort_fire)
        inv_clean = (self.state == "inv_wait" and head_avail and inv_ack and
                     not self.ctl_hold and not abort_fire)
        eff_timeout = head["timeout"] if (head_avail and head["timeout"]) else 1
        wait_expired = (self.timer + 1) >= eff_timeout
        prg_timeout = (self.state == "prg_resp" and head_avail and
                       not prg_clean and not prg_abort_fire and wait_expired)
        inv_timeout = ((self.state == "inv_dispatch" and head_avail and
                        inv_busy and not abort_fire and wait_expired) or
                       (self.state == "inv_wait" and head_avail and
                        not inv_clean and not abort_fire and wait_expired))
        timeout_event = prg_timeout or inv_timeout
        retry_left = head_avail and self.retry < head["retries"]
        retry_fire = timeout_event and retry_left
        fail_fire = timeout_event and not retry_left
        clean_fire = prg_clean or inv_clean
        retire = stale_fire or clean_fire or fail_fire or abort_fire
        fail_push = (fail_fire and head_avail and head["opcode"] == OP_PRG
                     and resp_space)
        abort_push = prg_abort_fire and resp_space
        do_push = prg_clean or fail_push or abort_push
        push_code = (RESP_ABORTED if prg_abort_fire else
                     (RESP_FAILURE if fail_fire else RESP_SUCCESS))
        return dict(valid=valid, code=code, fields=f,
                    doorbell=doorbell, enq_accept=enq_accept,
                    enq_fault=enq_fault, enq_fault_code=enq_fault_code,
                    ctl_abort=ctl_abort, head=head, head_avail=head_avail,
                    head_stale=head_stale, stale_fire=stale_fire,
                    start_prg=start_prg, start_inv=start_inv,
                    start_blocked=start_blocked, prg_abort_fire=prg_abort_fire,
                    inv_abort_fire=inv_abort_fire, abort_fire=abort_fire,
                    resp_pop=resp_pop, resp_space=resp_space,
                    prg_clean=prg_clean, inv_pulse=inv_pulse,
                    inv_clean=inv_clean, wait_expired=wait_expired,
                    prg_timeout=prg_timeout, inv_timeout=inv_timeout,
                    timeout_event=timeout_event, retry_fire=retry_fire,
                    fail_fire=fail_fire, clean_fire=clean_fire,
                    retire=retire, fail_push=fail_push,
                    abort_push=abort_push, do_push=do_push,
                    do_pop=resp_pop, push_code=push_code)

    def _outputs(self, ev: dict, prg_ready, inv_busy) -> None:
        head = ev["head"]
        self.last_prg = None
        if len(self.resp) > 0 and not self.ctl_hold:
            r = self.resp[0]
            self.last_prg = dict(
                seq=r["seq"], asid=r["asid"], vmid=r["vmid"], va=r["va"],
                pages=r["pages"], access=r["access"], perm=r["perm"],
                responseCode=r["code"], paddr=r.get("paddr", 0),
                faultCode=r.get("faultCode", 0),
                pagesDone=r.get("pagesDone", 0))
        self.last_inv = None
        if ev["inv_pulse"] and head is not None:
            sc = head["scope"]
            self.last_inv = dict(
                scope=sc,
                asid=head["asid"] if sc in (SCOPE_ASID, SCOPE_VA) else 0,
                vmid=head["vmid"] if sc in (SCOPE_VMID, SCOPE_VA) else 0,
                va=head["va"] if sc == SCOPE_VA else 0,
                pages=head["pages"] if sc == SCOPE_VA else 0)
        self.last_irq = bool(self.ctl_irq_enable and
                             (self.irq_pend & self.irq_mask) != 0)
        self.last_busy = (self.state != "idle" or bool(self.queue) or
                          bool(self.resp))
        self.last_inv_active = self.state in ("inv_dispatch", "inv_wait")

    # -------------------------------------------------------------- clock
    def tick(self, host_wr: int | None = None, host_wdata: int = 0, *,
             prg_ready: bool = True, inv_busy: bool = False,
             inv_ack: bool = False, start_block: bool = False) -> None:
        """Advance one clock cycle with the supplied combinational inputs."""
        old = dict(
            state=self.state, timer=self.timer, retry=self.retry,
            queue=list(self.queue), qlen=len(self.queue),
            tail_seq=self.tail_seq, head_seq=self.head_seq,
            peak=self.peak, epoch=self.epoch, global_epoch=self.global_epoch,
            irq_pend=self.irq_pend, resp=list(self.resp),
        )
        ev = self._events(host_wr, host_wdata, prg_ready, inv_busy, inv_ack,
                          start_block)
        self._outputs(ev, prg_ready, inv_busy)
        head = ev["head"]
        if ev["inv_pulse"] and head is not None:
            self.inv_log.append(dict(self.last_inv))
        if ev["do_pop"] and len(old["resp"]) > 0:
            r = dict(old["resp"][0])
            r["responseCode"] = r["code"]
            r["paddr"] = r.get("paddr", 0)
            r["faultCode"] = r.get("faultCode", 0)
            r["pagesDone"] = r.get("pagesDone", 0)
            self.resp_log.append(r)
        # State transitions (ordered like the RTL when blocks).
        if ev["start_prg"]:
            self.state = "prg_resp"
            self.timer = 0
            self.retry = 0
        if ev["start_inv"]:
            self.state = "inv_dispatch"
            self.timer = 0
            self.retry = 0
        if (old["state"] == "inv_dispatch" and ev["head_avail"] and
                not inv_busy and not ev["abort_fire"]):
            self.state = "inv_wait"
            self.timer = 0
        if old["state"] == "prg_resp" and ev["head_avail"] and \
                not ev["abort_fire"]:
            if not ev["prg_clean"]:
                self.backpressure = (self.backpressure + 1) & 0xFF
                if not ev["prg_timeout"]:
                    self.timer = (old["timer"] + 1) & 0xFFFF
        if (old["state"] == "inv_dispatch" and ev["head_avail"] and
                inv_busy and not ev["abort_fire"]):
            self.backpressure = (self.backpressure + 1) & 0xFF
            if not ev["inv_timeout"]:
                self.timer = (old["timer"] + 1) & 0xFFFF
        if (old["state"] == "inv_wait" and ev["head_avail"] and
                not ev["abort_fire"]):
            if not ev["inv_clean"]:
                self.backpressure = (self.backpressure + 1) & 0xFF
                if not ev["inv_timeout"]:
                    self.timer = (old["timer"] + 1) & 0xFFFF
        if ev["start_blocked"]:
            self.backpressure = (self.backpressure + 1) & 0xFF
        if ev["timeout_event"] and not ev["abort_fire"]:
            self.timeouts = (self.timeouts + 1) & 0xFF
            if ev["retry_fire"]:
                self.retry = (old["retry"] + 1) & 0xF
                self.retries_total = (self.retries_total + 1) & 0xFF
                self.timer = 0
                self.state = ("prg_resp" if head["opcode"] == OP_PRG
                              else "inv_dispatch")
        if ev["retire"]:
            self.head_seq = (old["head_seq"] + 1) & 0xFF
            self.state = "idle"
            self.timer = 0
            self.retry = 0
        # Retire evidence.
        if ev["retire"]:
            self.completed = (self.completed + 1) & 0xFFFFFFFF
            self.last_comp = dict(
                seq=old["head_seq"], opcode=head["opcode"],
                scope=head["scope"],
                response=(RESP_ABORTED if ev["abort_fire"] else
                          (RESP_FAILURE if ev["fail_fire"] else
                           RESP_SUCCESS)),
                stale=ev["stale_fire"],
                faulted=ev["fail_fire"] or ev["abort_fire"],
                exhausted=ev["fail_fire"],
                retries=(0 if (ev["stale_fire"] or ev["abort_fire"])
                         else old["retry"]),
                epoch=((old["epoch"] + 1) & 0xFF
                       if ev["clean_fire"] else old["epoch"]))
            self.completion_log.append(dict(self.last_comp))
        if ev["stale_fire"]:
            self.stale = (self.stale + 1) & 0xFF
        if ev["clean_fire"]:
            self.epoch = (old["epoch"] + 1) & 0xFF
            if ev["prg_clean"]:
                self.prg_ok = (self.prg_ok + 1) & 0xFF
            else:
                self.prgi_ok = (self.prgi_ok + 1) & 0xFF
                if head["scope"] == SCOPE_GLOBAL:
                    self.global_epoch = (old["global_epoch"] + 1) & 0xFF
        # Response queue push/pop (pop old head then append new tail).
        new_resp = list(old["resp"])
        if ev["do_pop"] and new_resp:
            new_resp.pop(0)
        if ev["do_push"]:
            new_resp.append(dict(
                seq=old["head_seq"], asid=head["asid"], vmid=head["vmid"],
                va=head["va"], pages=head["pages"], access=head["access"],
                perm=head["perm"], code=ev["push_code"], paddr=0,
                faultCode=0, pagesDone=0))
        self.resp = new_resp
        if len(self.resp) > self.resp_peak:
            self.resp_peak = len(self.resp)
        # Queue enqueue/retire update.
        if ev["enq_accept"]:
            f = ev["fields"]
            entry = dict(
                opcode=f["opcode"], access=f["access"], perm=f["perm"],
                scope=f["scope"], asid=f["asid"], vmid=f["vmid"],
                va=f["va"], pages=f["pages"], timeout=f["timeout"],
                retries=f["retries"], global_epoch=old["global_epoch"])
            if ev["retire"]:
                self.queue.pop(0)
            self.queue.append(entry)
            self.tail_seq = (old["tail_seq"] + 1) & 0xFF
            if not ev["retire"]:
                new_len = old["qlen"] + 1
                if new_len > old["peak"]:
                    self.peak = new_len
        elif ev["retire"]:
            self.queue.pop(0)
        # Fault counters and latches.
        fault_events = int(ev["enq_fault"]) + int(ev["timeout_event"]) + \
            int(ev["abort_fire"])
        self.faults = (self.faults + fault_events) & 0xFF
        if ev["enq_fault"]:
            self.rejects = (self.rejects + 1) & 0xFF
            f = ev["fields"]
            self.last_fault = dict(
                code=ev["enq_fault_code"], seq=old["tail_seq"],
                opcode=f["opcode"], scope=f["scope"], terminal=True,
                attempt=0)
            self.fault_log.append(dict(self.last_fault))
        if ev["timeout_event"]:
            self.last_fault = dict(
                code=(FAULT_RETRY_EXHAUSTED if ev["fail_fire"]
                      else FAULT_ACK_TIMEOUT),
                seq=old["head_seq"], opcode=head["opcode"],
                scope=head["scope"], terminal=ev["fail_fire"],
                attempt=(old["retry"] + 1) & 0xFF)
            self.fault_log.append(dict(self.last_fault))
        if ev["abort_fire"]:
            self.last_fault = dict(
                code=FAULT_ABORTED, seq=old["head_seq"],
                opcode=head["opcode"], scope=head["scope"],
                terminal=True, attempt=0)
            self.fault_log.append(dict(self.last_fault))
        # Host register writes.
        if host_wr is not None:
            if host_wr == CTL:
                self.ctl_enable = bool(host_wdata & 1)
                self.ctl_hold = bool((host_wdata >> 1) & 1)
                self.ctl_irq_enable = bool((host_wdata >> 2) & 1)
                self.ctl_engine = (host_wdata >> 4) & 7
                self.ctl_translate = bool((host_wdata >> 7) & 1)
            elif host_wr == DESC:
                self.desc = host_wdata & 0xFFFFFFFF
            elif host_wr == VA_LO:
                self.va_lo = host_wdata & 0xFFFFFFFF
            elif host_wr == VA_HI:
                self.va_hi = host_wdata & 0xFFFFFFFF
            elif host_wr == RANGE_TIMEOUT:
                self.range_timeout = host_wdata & 0xFFFFFFFF
            elif host_wr == IRQ:
                self.irq_mask = host_wdata & 3
        # IRQ pending update (W1C clear then new events win).
        clear = 0
        if host_wr == IRQ:
            clear = (host_wdata >> 8) & 3
        set_mask = 0
        set_comp = ev["stale_fire"] or ev["clean_fire"]
        set_fault = (ev["enq_fault"] or ev["timeout_event"] or
                     ev["abort_fire"])
        if set_comp and set_fault:
            set_mask = 3
        elif set_comp:
            set_mask = 1
        elif set_fault:
            set_mask = 2
        self.irq_pend = (old["irq_pend"] & ~clear & 3) | set_mask

    # ------------------------------------------------------------- host bus
    def read(self, idx: int) -> int:
        if idx == CAP:
            return CAP_VALUE
        if idx == CTL:
            return ((int(self.ctl_enable)) | (int(self.ctl_hold) << 1) |
                    (int(self.ctl_irq_enable) << 2) |
                    ((self.ctl_engine & 7) << 4) |
                    (int(self.ctl_translate) << 7))
        if idx == DOORBELL:
            return 0
        if idx == DESC:
            return self.desc
        if idx == VA_LO:
            return self.va_lo
        if idx == VA_HI:
            return self.va_hi
        if idx == RANGE_TIMEOUT:
            return self.range_timeout
        if idx == STATUS:
            state_bits = {"idle": 0, "prg_resp": 1, "inv_dispatch": 2,
                          "inv_wait": 3}[self.state]
            irq = int(self.ctl_irq_enable and
                      (self.irq_pend & self.irq_mask) != 0)
            busy = self.state != "idle" or bool(self.queue) or bool(self.resp)
            status = int(self.ctl_enable)
            status |= int(busy) << 1
            status |= int(not busy) << 2
            status |= int(self.ctl_hold) << 3
            status |= int(bool(self.irq_pend & 1)) << 4
            status |= int(bool(self.irq_pend & 2)) << 5
            status |= irq << 6
            status |= int(self.state != "idle" and self.retry != 0) << 7
            status |= (state_bits & 0xF) << 8
            status |= (len(self.resp) & 0xF) << 12
            status |= (self.resp_peak & 0xFF) << 16
            return status & 0xFFFFFFFF
        if idx == QUEUE:
            return (((self.peak & 0xFF) << 24) |
                    ((self.head_seq & 0xFF) << 16) |
                    ((self.tail_seq & 0xFF) << 8) |
                    (len(self.queue) & 0xFF))
        if idx == COMPLETED:
            return self.completed & 0xFFFFFFFF
        if idx == COUNTERS:
            return (((self.retries_total & 0xFF) << 24) |
                    ((self.timeouts & 0xFF) << 16) |
                    ((self.prgi_ok & 0xFF) << 8) |
                    (self.prg_ok & 0xFF))
        if idx == EVENTS:
            return (((self.stale & 0xFF) << 24) |
                    ((self.backpressure & 0xFF) << 16) |
                    ((self.rejects & 0xFF) << 8) |
                    (self.faults & 0xFF))
        if idx == LAST_COMPLETION:
            c = self.last_comp
            return ((c["epoch"] & 0xFF) << 24) | \
                ((c["retries"] & 0xF) << 17) | \
                (int(c["exhausted"]) << 16) | \
                (int(c["faulted"]) << 15) | \
                (int(c["stale"]) << 14) | \
                ((c["response"] & 3) << 12) | \
                ((c["scope"] & 3) << 10) | \
                ((c["opcode"] & 3) << 8) | (c["seq"] & 0xFF)
        if idx == LAST_FAULT:
            f = self.last_fault
            return ((f["attempt"] & 0xFF) << 24) | \
                (int(f["terminal"]) << 20) | \
                ((f["scope"] & 3) << 18) | \
                ((f["opcode"] & 3) << 16) | \
                ((f["seq"] & 0xFF) << 8) | (f["code"] & 0xFF)
        if idx == IRQ:
            return (((self.irq_pend & 3) << 8) | (self.irq_mask & 3))
        return 0

    # ------------------------------------------- simulator-like bus helpers
    def host_write(self, idx: int, value: int, **kw) -> None:
        """Mirror command-driven TB W: one cycle with hostWr asserted."""
        self.tick(idx, value & 0xFFFFFFFF, **kw)

    def host_read(self, idx: int, **kw) -> int:
        """Combinational read with no clock advance."""
        return self.read(idx)

    def wait_eq(self, idx: int, mask: int, want: int, limit: int = 200000,
                **kw) -> int:
        """Mirror script X: read/check, then an extra step per failed poll."""
        elapsed = 0
        while elapsed < limit:
            got = self.host_read(idx, **kw) & mask
            elapsed += 1
            if got == want:
                return elapsed
            self.tick(None, 0, **kw)
            elapsed += 1
        raise TimeoutError(f"wait_eq idx={idx} mask={mask:#x} want={want:#x}")
