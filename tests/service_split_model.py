#!/usr/bin/env python3
"""Independent service-split ownership/access-control + evidence model.

Models the bounded G7.4 MCU mailbox front-end state around the existing
power/clock (PM, 0x50..0x5f) and update/security (SEC, 0x60..0x6f) firmware
service spaces and the service-control command space (0x80..0x84):

* two independent service channels, each with lock/owner, one-shot auth grant,
  sticky fault latch, 8-bit wrapping counters, last accept/reject/fault/auth
  and a domain-state word (PM: functional PWR_CTL; SEC: active slot/version,
  rollback floor and last status);
* reset default is open so legacy opcodes keep working unchanged;
* a locked service admits a service-space command only after a fresh
  SVC_AUTH grant from the matching owner, consuming the grant;
* rejected commands never reach the firmware (no domain mutation) and update
  only the addressed service's evidence; invalid service ids touch nothing.

This model is used by tests/run_g74_svc_sim.py for the full-RTL differential
and by tests/test_service_split.py.
"""

CAP_VALUE = 0x0008A201

SVC_PM = 0
SVC_SEC = 1

ERR_ARG = 1
ERR_LOCKED = 2
ERR_OPEN = 3
ERR_OWNER = 4
ERR_AUTH = 5

OP_CLAIM = 0x80
OP_AUTH = 0x81
OP_RELEASE = 0x82
OP_QUERY = 0x83
OP_CLEAR = 0x84

# Service group register order (10 words each).
REG_NAMES = [
    "STATE", "COUNTERS", "LAST_ACCEPT", "LAST_ACCEPT_ARG",
    "LAST_REJECT", "LAST_REJECT_ARG", "LAST_FAULT", "DOMAIN",
    "LAST_AUTH", "RESERVED",
]


class ServiceSplitModel:
    def __init__(self):
        self.pwr_ctl = 0
        self.sec_domain = 0x00007474
        self.reset()

    def reset(self):
        self.locked = [False, False]
        self.owner = [0, 0]
        self.auth_pending = [False, False]
        self.fault_latched = [False, False]
        self.accepts = [0, 0]
        self.rejects = [0, 0]
        self.faults = [0, 0]
        self.auths = [0, 0]
        self.last_op = [0, 0]
        self.last_err = [0, 0]
        self.last_accept = [0, 0]
        self.last_accept_arg = [0, 0]
        self.last_reject = [0, 0]
        self.last_reject_arg = [0, 0]
        self.last_fault = [0, 0]
        self.last_auth = [0, 0]

    # --- register packing -------------------------------------------------
    @staticmethod
    def _state_word(m, i):
        return ((m.last_op[i] & 0xFF) << 24) | \
               ((m.last_err[i] & 0xFF) << 16) | \
               ((m.owner[i] & 0xFF) << 8) | \
               (int(m.fault_latched[i]) << 2) | \
               (int(m.auth_pending[i]) << 1) | int(m.locked[i])

    @staticmethod
    def _counters_word(m, i):
        return ((m.auths[i] & 0xFF) << 24) | \
               ((m.faults[i] & 0xFF) << 16) | \
               ((m.rejects[i] & 0xFF) << 8) | (m.accepts[i] & 0xFF)

    def service_regs(self, i):
        domain = (self.pwr_ctl & 0xFFFFFFFF) if i == SVC_PM else \
            (self.sec_domain & 0xFFFFFFFF)
        return [
            self._state_word(self, i),
            self._counters_word(self, i),
            self.last_accept[i],
            self.last_accept_arg[i],
            self.last_reject[i],
            self.last_reject_arg[i],
            self.last_fault[i],
            domain,
            self.last_auth[i],
            0,
        ]

    def registers(self):
        """24 words in G74 window order (0x2780 + 4*i)."""
        status = (int(self.locked[0]) << 0) | \
                 (int(self.locked[1]) << 1) | \
                 (int(self.auth_pending[0]) << 2) | \
                 (int(self.auth_pending[1]) << 3) | \
                 (int(self.fault_latched[0]) << 4) | \
                 (int(self.fault_latched[1]) << 5)
        return [CAP_VALUE, status, 0, 0] + \
            self.service_regs(SVC_PM) + self.service_regs(SVC_SEC)

    # --- state helpers ----------------------------------------------------
    def _accept(self, svc, op, arg):
        self.accepts[svc] = (self.accepts[svc] + 1) & 0xFF
        self.last_accept[svc] = ((svc & 0xFF) << 16) | (op & 0xFF)
        self.last_accept_arg[svc] = arg & 0xFFFFFFFF
        self.last_op[svc] = op & 0xFF
        self.last_err[svc] = 0

    def _reject(self, svc, op, arg, err, source):
        self.rejects[svc] = (self.rejects[svc] + 1) & 0xFF
        self.faults[svc] = (self.faults[svc] + 1) & 0xFF
        self.fault_latched[svc] = True
        self.last_reject[svc] = ((svc & 0xFF) << 24) | \
            ((source & 0xFF) << 16) | ((err & 0xFF) << 8) | (op & 0xFF)
        self.last_reject_arg[svc] = arg & 0xFFFFFFFF
        self.last_fault[svc] = ((source & 0xFF) << 24) | \
            ((svc & 0xFF) << 16) | ((op & 0xFF) << 8) | (err & 0xFF)
        self.last_op[svc] = op & 0xFF
        self.last_err[svc] = err & 0xFF

    # --- control command space (0x80..0x84) -------------------------------
    def control(self, op, arg):
        svc = (arg >> 24) & 0xFF
        word = (arg >> 16) & 0xFF
        resv = arg & 0xFFFF
        svc_valid = svc < 2
        arg_ok = svc_valid and word != 0 and resv == 0
        clear_ok = svc_valid and resv == 0
        if not svc_valid:
            return ERR_ARG, 1
        locked = self.locked[svc]
        if op == OP_CLAIM:
            if not arg_ok:
                self._reject(svc, op, arg, ERR_ARG, 0)
                return ERR_ARG, 1
            if locked:
                self._reject(svc, op, arg, ERR_LOCKED, 0)
                return ERR_LOCKED, 1
            self.locked[svc] = True
            self.owner[svc] = word
            self.auth_pending[svc] = False
            self.last_op[svc] = op
            self.last_err[svc] = 0
            return 0, 0
        if op in (OP_AUTH, OP_RELEASE):
            if not arg_ok:
                err = ERR_ARG
            elif not locked:
                err = ERR_OPEN
            elif word != self.owner[svc]:
                err = ERR_OWNER
            else:
                err = 0
            if op == OP_AUTH:
                self.last_auth[svc] = ((svc & 0xFF) << 24) | \
                    ((word & 0xFF) << 8) | (err & 0xFF)
            if err:
                self._reject(svc, op, arg, err, 0)
                return err, 1
            if op == OP_AUTH:
                self.auth_pending[svc] = True
                self.auths[svc] = (self.auths[svc] + 1) & 0xFF
            else:
                self.locked[svc] = False
                self.owner[svc] = 0
                self.auth_pending[svc] = False
            self.last_op[svc] = op
            self.last_err[svc] = 0
            return 0, 0
        if op == OP_QUERY:
            field = word
            if not clear_ok or field > 8:
                self._reject(svc, op, arg, ERR_ARG, 0)
                return ERR_ARG, 1
            return self.service_regs(svc)[field], 0
        if op == OP_CLEAR:
            if not clear_ok:
                self._reject(svc, op, arg, ERR_ARG, 0)
                return ERR_ARG, 1
            if locked and word != self.owner[svc]:
                self._reject(svc, op, arg, ERR_OWNER, 0)
                return ERR_OWNER, 1
            self.fault_latched[svc] = False
            self.accepts[svc] = 0
            self.rejects[svc] = 0
            self.faults[svc] = 0
            self.auths[svc] = 0
            self.last_op[svc] = 0
            self.last_err[svc] = 0
            self.last_accept[svc] = 0
            self.last_accept_arg[svc] = 0
            self.last_reject[svc] = 0
            self.last_reject_arg[svc] = 0
            self.last_fault[svc] = 0
            self.last_auth[svc] = 0
            return 0, 0
        return ERR_ARG, 1

    # --- service-space mailbox gate --------------------------------------
    @staticmethod
    def service_of(op):
        if 0x50 <= op <= 0x5F:
            return SVC_PM
        if 0x60 <= op <= 0x6F:
            return SVC_SEC
        return None

    def gate_service(self, op, arg):
        svc = self.service_of(op)
        if svc is None:
            return None
        if self.locked[svc] and not self.auth_pending[svc]:
            self._reject(svc, op, arg, ERR_AUTH, 0)
            return ERR_AUTH, 1
        if self.locked[svc] and self.auth_pending[svc]:
            self.auth_pending[svc] = False
        return None

    def complete_service(self, op, arg, reply, status, fail_code=None):
        svc = self.service_of(op)
        assert svc is not None
        if status == 0:
            self._accept(svc, op, arg)
        else:
            code = fail_code if fail_code is not None else (status & 0xFF)
            self._reject(svc, op, arg, code, 1)
