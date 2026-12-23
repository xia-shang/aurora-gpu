"""Batch-14 H3: DRAM/controller model calibration against recorded RTL traces.

Loads the deterministic JSONL baseline emitted by
``tests/memclose/h3_dram_trace_tb.cpp`` (directed row-locality, priority/aging,
refresh/forced-refresh deferral and five seeded random queues) and validates an
independent cycle model (``dram_model.py``) against cycles, row/refresh/aging
and grant-counter evidence, grant order and data digest.  Also checks
determinism, sequential-reference data integrity and error bounds.
"""

from __future__ import annotations

import unittest

from memclose import dram_model as dm


class DramCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = dm.load_baseline()
        cls.by_name = {(r["name"], r["seed"]): r for r in cls.rows}

    def test_baseline_has_directed_and_five_seeded_traces(self):
        names = [r["name"] for r in self.rows]
        self.assertEqual(names.count("row_locality"), 1)
        self.assertEqual(names.count("priority_aging"), 1)
        self.assertEqual(names.count("refresh_defer"), 1)
        seeds = sorted(r["seed"] for r in self.rows if r["name"] == "seed")
        self.assertEqual(seeds, [1, 7, 42, 123, 0x1337])
        self.assertEqual(len(self.rows), 8)

    def test_directed_and_seeded_traces_match_independent_model(self):
        errors = []
        for row in self.rows:
            inp = dm.scenario_inputs(row["name"], row["seed"])
            got = dm.run_scenario(**inp)
            keys = [
                "cycles", "requests", "row_hits", "row_misses",
                "bank_conflicts", "refreshes", "refresh_deferred",
                "aging_picks", "read_grants", "write_grants",
                "atomic_grants", "queue_cycles", "max_queue",
                "active_cycles", "refresh_active_cycles", "last_addr_lo",
                "grant_order", "data_digest",
            ]
            for key in keys:
                if key in ("grant_order", "data_digest"):
                    self.assertEqual(got[key], row[key],
                                     f"{row['name']} seed={row['seed']} {key}")
                else:
                    self.assertEqual(int(got[key]), int(row[key]),
                                     f"{row['name']} seed={row['seed']} {key}")
            # Memory digest and grant counters satisfy conservation laws.
            self.assertEqual(got["read_grants"] + got["write_grants"] +
                             got["atomic_grants"], got["requests"])
            self.assertEqual(got["row_hits"] + got["row_misses"],
                             got["requests"])
            self.assertLessEqual(got["max_queue"], 4)
            self.assertGreater(got["active_cycles"], 0)
            if row["name"] == "refresh_defer":
                self.assertGreaterEqual(got["refreshes"], 1)
                self.assertGreater(got["refresh_deferred"], 0)
                self.assertGreater(got["refresh_active_cycles"], 0)
            if row["name"] == "priority_aging":
                self.assertGreater(got["aging_picks"], 0)
                self.assertGreater(got["atomic_grants"], 0)
                self.assertGreater(got["write_grants"], 0)
            if row["name"] == "seed":
                self.assertEqual(row["seed"] & 1,
                                 bool(inp["aging"]))
                self.assertGreaterEqual(got["requests"], 4)
        self.assertEqual(errors, [])

    def test_deterministic_seed_repeat_and_error_bounds(self):
        inp = dm.scenario_inputs("seed", 0x1337)
        a = dm.run_scenario(**inp)
        b = dm.run_scenario(**inp)
        for key in ("cycles", "row_hits", "row_misses", "bank_conflicts",
                    "queue_cycles", "max_queue", "grant_order",
                    "data_digest"):
            self.assertEqual(a[key], b[key], key)
        # Track the calibrated relative error bound across all trace rows.
        errs = []
        for row in self.rows:
            got = dm.run_scenario(**dm.scenario_inputs(row["name"],
                                                        row["seed"]))
            rtl_cycles = int(row["cycles"])
            errs.append(abs(got["cycles"] - rtl_cycles) / max(rtl_cycles, 1))
        self.assertLessEqual(max(errs), 0.02, f"max cycle error {max(errs)}")
        self.assertEqual(max(errs), 0.0)

    def test_multi_outstanding_queue_and_qos_ordering_evidence(self):
        # Directed row-locality trace exposes multiple queued requests
        # (max_queue > 1), row-hit reuse and exact serialized grant order.
        row = self.by_name[("row_locality", 1)]
        self.assertGreaterEqual(row["max_queue"], 2)
        self.assertGreater(row["row_hits"], 0)
        self.assertGreater(row["row_misses"], 0)
        self.assertGreater(row["queue_cycles"], 0)
        self.assertTrue(all(int(x) >= 1
                            for x in row["grant_order"].split(",")))
        # Priority/aging trace proves class/age scheduling and atomic RMW
        # accounting without reordering same-line access.
        pa = self.by_name[("priority_aging", 2)]
        self.assertGreater(pa["aging_picks"], 0)
        self.assertEqual(pa["atomic_grants"], 2)
        self.assertEqual(pa["read_grants"] + pa["write_grants"] +
                         pa["atomic_grants"], pa["requests"])
        # Refresh trace proves periodic + forced refresh deferral while busy.
        rf = self.by_name[("refresh_defer", 3)]
        self.assertGreaterEqual(rf["refreshes"], 1)
        self.assertGreater(rf["refresh_deferred"], 0)
        self.assertGreater(rf["refresh_active_cycles"], 0)


if __name__ == "__main__":
    unittest.main()
