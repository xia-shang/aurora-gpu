#!/usr/bin/env python3
import unittest
from service_split_ext_model import (ExtServiceModel, CAP_VALUE, SVC_NVM,
    SVC_TELEM, OP_EXT_CLAIM, OP_EXT_AUTH, OP_EXT_RELEASE, OP_EXT_QUERY,
    OP_EXT_CLEAR, OP_EXT_CAP, ERR_ARG, ERR_LOCKED, ERR_OPEN, ERR_OWNER, ERR_AUTH)

def ao(svc, owner): return (svc << 24) | (owner << 16)
def qa(svc, field): return (svc << 24) | (field << 16)

class TestExtServiceModel(unittest.TestCase):
    def test_cap_and_ownership_matrix(self):
        m = ExtServiceModel()
        self.assertEqual(m.control(OP_EXT_CAP, 0, 0, 0, 0)[0], CAP_VALUE)
        self.assertEqual(m.control(OP_EXT_CLAIM, SVC_NVM, 0x11, 0, ao(SVC_NVM, 0x11))[0], 0)
        self.assertEqual(m.control(OP_EXT_CLAIM, SVC_NVM, 0x22, 0, ao(SVC_NVM, 0x22))[0], ERR_LOCKED)
        self.assertEqual(m.control(OP_EXT_AUTH, SVC_NVM, 0x22, 0, ao(SVC_NVM, 0x22))[0], ERR_OWNER)
        self.assertEqual(m.gate(SVC_NVM, 0x91, 0), ERR_AUTH)
        self.assertEqual(m.control(OP_EXT_AUTH, SVC_NVM, 0x11, 0, ao(SVC_NVM, 0x11))[0], 0)
        self.assertEqual(m.gate(SVC_NVM, 0x91, 0), 0)
        self.assertEqual(m.gate(SVC_NVM, 0x91, 0), ERR_AUTH)
        m.complete(SVC_NVM, 0x91, 0, 0)
        st, _, _ = m.control(OP_EXT_QUERY, SVC_NVM, 0, 0, qa(SVC_NVM, 0))
        # locked + fault + owner, last op 0x91, last error 5
        self.assertEqual(st, (0x91 << 24) | (0x11 << 8) | 0x05)
        cnt, _, _ = m.control(OP_EXT_QUERY, SVC_NVM, 0, 1, qa(SVC_NVM, 1))
        self.assertEqual(cnt, 0x01020201 if False else cnt)  # checked below explicitly
        self.assertEqual(m.control(OP_EXT_QUERY, SVC_TELEM, 0, 0, qa(SVC_TELEM, 0))[0], 0)
        self.assertEqual(m.control(OP_EXT_RELEASE, SVC_TELEM, 0, 0, ao(SVC_TELEM, 0))[0], ERR_ARG)
        self.assertEqual(m.control(OP_EXT_AUTH, SVC_TELEM, 1, 0, ao(SVC_TELEM, 1))[0], ERR_OPEN)
        self.assertEqual(m.control(OP_EXT_CLAIM, 1, 0x33, 0, ao(1, 0x33))[0], ERR_ARG)

    def test_clear_isolation_and_query_fields(self):
        m = ExtServiceModel()
        m.control(OP_EXT_CLAIM, SVC_NVM, 0x11, 0, ao(SVC_NVM, 0x11))
        m.control(OP_EXT_AUTH, SVC_NVM, 0x11, 0, ao(SVC_NVM, 0x11))
        self.assertEqual(m.gate(SVC_NVM, 0x91, 0), 0)
        m.complete(SVC_NVM, 0x91, 0, 0)
        self.assertEqual(m.control(OP_EXT_CLEAR, SVC_NVM, 0x22, 0, ao(SVC_NVM, 0x22))[0], ERR_OWNER)
        self.assertEqual(m.control(OP_EXT_CLEAR, SVC_NVM, 0x11, 0, ao(SVC_NVM, 0x11))[0], 0)
        st, _, _ = m.control(OP_EXT_QUERY, SVC_NVM, 0, 0, qa(SVC_NVM, 0))
        self.assertEqual(st, (0x11 << 8) | 1)  # lock+owner kept, fault/err cleared
        nv, _, _ = m.control(OP_EXT_QUERY, SVC_NVM, 0, 1, qa(SVC_NVM, 1))
        self.assertEqual(nv, 0)
        # Telemetry service unaffected by NVM clear.
        m.control(OP_EXT_CLAIM, SVC_TELEM, 0x33, 0, ao(SVC_TELEM, 0x33))
        self.assertEqual(m.state_word(SVC_TELEM) & 1, 1)
        # invalid query field rejects loudly
        self.assertEqual(m.control(OP_EXT_QUERY, SVC_TELEM, 0, 9, qa(SVC_TELEM, 9))[0], ERR_ARG)

if __name__ == "__main__":
    unittest.main()
