"""Shared Python/C++ exact ASTC decoder random differential (G6.6r.3)."""

from __future__ import annotations

import unittest

import astc_differential


class TestAstcDifferential(unittest.TestCase):
    def test_python_cpp_random_edge_and_fault_matrix(self) -> None:
        result = astc_differential.run_differential(
            n_random=4000, n_structured=512)
        self.assertEqual(result["mismatches"], 0)
        self.assertGreater(result["valid"], 1000)
        self.assertGreater(result["rejected"], 100)
        self.assertGreater(result["volume_cases"], 500)
        self.assertGreater(result["volume_valid"], 50)
        self.assertGreater(result["volume_rejected"], 100)
        self.assertGreater(result["f16_cases"], 3000)
        self.assertGreater(result["f16_valid"], 500)
        self.assertGreater(result["f16_rejected"], 2000)


if __name__ == "__main__":
    unittest.main()
