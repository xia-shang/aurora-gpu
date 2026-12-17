"""Reference-emulator checks for bounded 2-D/3-D dispatch builtins/limits.

Run from the repository root::

    PYTHONPATH=sw python3 -m unittest tests.test_dispatch3d
"""

from __future__ import annotations

import unittest

from test_asm_sim import _run_source

SOURCE = """
    S2R R1, %tid.x
    S2R R2, %tid.y
    S2R R3, %tid.z
    S2R R4, %ctaid.x
    S2R R5, %ctaid.y
    S2R R6, %ctaid.z
    S2R R7, %ntid.x
    S2R R8, %ntid.y
    S2R R9, %ntid.z
    S2R R10, %nctaid.x
    S2R R11, %nctaid.y
    S2R R12, %nctaid.z
    IMAD R13, R4, R7, R1
    IMAD R14, R5, R8, R2
    IMAD R15, R6, R9, R3
    IMUL R16, R10, R7
    IMUL R17, R11, R8
    IMAD R18, R15, R17, R14
    IMAD R19, R18, R16, R13
    SHL R19, R19, 2
    MOV R20, 0x2000
    MOV R21, 0
    IADD R20, R20, R19
    SHL R22, R5, 4
    IADD R22, R22, R4
    SHL R23, R6, 8
    IADD R22, R22, R23
    SHL R23, R1, 12
    IADD R22, R22, R23
    SHL R23, R2, 16
    IADD R22, R22, R23
    SHL R23, R3, 20
    IADD R22, R22, R23
    SHL R23, R10, 24
    IADD R22, R22, R23
    STG [R20], R22
    EXIT
"""


class Dispatch3DEmulatorTest(unittest.TestCase):
    def check_shape(self, grid, block):
        result = _run_source(SOURCE, grid=grid, block=block)
        self.assertTrue(result.ok, result.fault)
        expected = {}
        width = grid[0] * block[0]
        height = grid[1] * block[1]
        for cz in range(grid[2]):
            for cy in range(grid[1]):
                for cx in range(grid[0]):
                    for tz in range(block[2]):
                        for ty in range(block[1]):
                            for tx in range(block[0]):
                                gx = cx * block[0] + tx
                                gy = cy * block[1] + ty
                                gz = cz * block[2] + tz
                                idx = (gz * height + gy) * width + gx
                                word = (cx | (cy << 4) | (cz << 8) |
                                        (tx << 12) | (ty << 16) |
                                        (tz << 20) | (grid[0] << 24))
                                expected[0x2000 + idx * 4] = word
        for off in range(0, 0x800, 4):
            addr = 0x2000 + off
            got = int.from_bytes(result.memory[addr:addr + 4], "little")
            self.assertEqual(got, expected.get(addr, 0),
                             f"grid={grid} block={block} addr={addr:#x}")

    def test_2d_and_3d_shapes(self):
        self.check_shape((5, 3, 1), (4, 2, 1))
        self.check_shape((3, 2, 2), (4, 2, 1))
        self.check_shape((4, 3, 2), (2, 2, 2))

    def test_limits_reject_loudly(self):
        with self.assertRaises(ValueError):
            _run_source(SOURCE, grid=(65536, 1, 1), block=(1, 1, 1))
        with self.assertRaises(ValueError):
            _run_source(SOURCE, grid=(65535, 65535, 65535),
                        block=(1, 1, 1))
        with self.assertRaises(ValueError):
            _run_source(SOURCE, grid=(1, 1, 1), block=(16, 16, 1))
        with self.assertRaises(ValueError):
            _run_source(SOURCE, grid=(1, 1, 1), block=(129, 1, 1))


if __name__ == "__main__":
    unittest.main()
