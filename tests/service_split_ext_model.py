"""Bounded extended G7.4 service-split model: NVM (2) and telemetry (3)."""
from __future__ import annotations
CAP_VALUE = 0x00000301
SVC_NVM, SVC_TELEM = 2, 3
OP_EXT_CLAIM, OP_EXT_AUTH, OP_EXT_RELEASE = 0x85, 0x86, 0x87
OP_EXT_QUERY, OP_EXT_CLEAR, OP_EXT_CAP = 0x88, 0x89, 0x8a
ERR_ARG, ERR_LOCKED, ERR_OPEN, ERR_OWNER, ERR_AUTH = 1, 2, 3, 4, 5

class ExtServiceModel:
    def __init__(self):
        self.svc = {}
        for s in (SVC_NVM, SVC_TELEM):
            self.svc[s] = dict(locked=False, owner=0, auth=False, fault=False,
                               acc=0, rej=0, flt=0, auths=0, last_op=0,
                               last_err=0, last_acc=0, last_acc_arg=0,
                               last_rej=0, last_rej_arg=0, last_fault=0,
                               last_auth=0)

    def _reject(self, s, op, arg, err, src=0):
        v = self.svc[s]
        v['rej'] = (v['rej'] + 1) & 0xff
        v['flt'] = (v['flt'] + 1) & 0xff
        v['fault'] = True
        v['last_rej'] = ((s & 0xff) << 24) | ((src & 0xff) << 16) | \
                        ((err & 0xff) << 8) | (op & 0xff)
        v['last_rej_arg'] = arg & 0xffffffff
        v['last_fault'] = ((src & 0xff) << 24) | ((s & 0xff) << 16) | \
                          ((op & 0xff) << 8) | (err & 0xff)
        v['last_op'] = op & 0xff
        v['last_err'] = err & 0xff

    def state_word(self, s):
        v = self.svc[s]
        return ((v['last_op'] & 0xff) << 24) | ((v['last_err'] & 0xff) << 16) | \
               ((v['owner'] & 0xff) << 8) | ((1 if v['fault'] else 0) << 2) | \
               ((1 if v['auth'] else 0) << 1) | (1 if v['locked'] else 0)

    def counters_word(self, s):
        v = self.svc[s]
        return ((v['auths'] & 0xff) << 24) | ((v['flt'] & 0xff) << 16) | \
               ((v['rej'] & 0xff) << 8) | (v['acc'] & 0xff)

    def control(self, op, svc, owner, field, arg):
        if op == OP_EXT_CAP:
            return CAP_VALUE, 0, 0
        if svc not in (SVC_NVM, SVC_TELEM):
            return ERR_ARG, 1, ERR_ARG
        v = self.svc[svc]
        if op == OP_EXT_CLAIM:
            if owner == 0 or arg & 0xffff or (arg >> 16) & 0xff != owner:
                err = ERR_ARG
            elif v['locked']:
                err = ERR_LOCKED
            else:
                v.update(locked=True, owner=owner, auth=False,
                         last_op=op, last_err=0)
                return 0, 0, 0
        elif op in (OP_EXT_AUTH, OP_EXT_RELEASE):
            if owner == 0 or arg & 0xffff or (arg >> 16) & 0xff != owner:
                err = ERR_ARG
            elif not v['locked']:
                err = ERR_OPEN
            elif owner != v['owner']:
                err = ERR_OWNER
            else:
                err = 0
            if op == OP_EXT_AUTH:
                v['last_auth'] = ((svc & 0xff) << 24) | ((owner & 0xff) << 8) | err
            if err == 0:
                if op == OP_EXT_AUTH:
                    v['auth'] = True
                    v['auths'] = (v['auths'] + 1) & 0xff
                else:
                    v.update(locked=False, owner=0, auth=False)
                v['last_op'] = op; v['last_err'] = 0
                return 0, 0, 0
        elif op == OP_EXT_QUERY:
            if arg & 0xffff or field > 8:
                err = ERR_ARG
            else:
                if field == 0: val = self.state_word(svc)
                elif field == 1: val = self.counters_word(svc)
                elif field == 2: val = v['last_acc']
                elif field == 3: val = v['last_acc_arg']
                elif field == 4: val = v['last_rej']
                elif field == 5: val = v['last_rej_arg']
                elif field == 6: val = v['last_fault']
                elif field == 7: val = 0
                else: val = v['last_auth']
                return val, 0, 0
        elif op == OP_EXT_CLEAR:
            if arg & 0xffff or (v['locked'] and owner != v['owner']):
                err = ERR_ARG if arg & 0xffff else ERR_OWNER
            else:
                lk, ow = v['locked'], v['owner']
                self.svc[svc] = dict(locked=lk, owner=ow, auth=False, fault=False,
                                     acc=0, rej=0, flt=0, auths=0, last_op=0,
                                     last_err=0, last_acc=0, last_acc_arg=0,
                                     last_rej=0, last_rej_arg=0,
                                     last_fault=0, last_auth=0)
                return 0, 0, 0
        else:
            err = ERR_ARG
        self._reject(svc, op, arg, err, 0)
        return err, 1, err

    def gate(self, svc, op, arg):
        v = self.svc[svc]
        if v['locked'] and not v['auth']:
            self._reject(svc, op, arg, ERR_AUTH, 0)
            return ERR_AUTH
        if v['locked'] and v['auth']:
            v['auth'] = False
        return 0

    def complete(self, svc, op, arg, status):
        v = self.svc[svc]
        if status == 0:
            v['acc'] = (v['acc'] + 1) & 0xff
            v['last_acc'] = ((svc & 0xff) << 16) | (op & 0xff)
            v['last_acc_arg'] = arg & 0xffffffff
            v['last_op'] = op & 0xff; v['last_err'] = 0
        else:
            self._reject(svc, op, arg, status & 0xff, 1)
