"""A3.4a reference model and configuration tests for the bounded
multi-scheduler warp shell.

Pure-Python cycle model of ``WarpSchedulerShell`` in
``hw/src/main/scala/aurora/Scheduler.scala``: 1, 2 or 4 scheduler contexts
over resident warps owned by ``warp % schedulers``, per-scheduler local
round-robin/GTO pick, deterministic top-level fair round-robin or oldest-age
priority arbitration into one shared issue slot, and per-scheduler
eligible/grant/issue/stall counters. Complements the Scala configuration and
equivalence benches, the standalone Verilator bench (``tests/sched/run.sh``)
and the opt-in full-RTL differential (``tests/run_sched_shell_sim.py``).
"""

from __future__ import annotations

import random
import unittest


def validate_config(warps: int, schedulers: int) -> None:
    if schedulers not in (1, 2, 4):
        raise ValueError("schedulers must be 1, 2 or 4")
    if warps < 1 or warps % schedulers != 0 or warps < schedulers:
        raise ValueError(
            "warps must be a multiple of schedulers with >= 1 warp each")


class SchedulerShellModel:
    """Cycle model matching the RTL registered state and counters."""

    def __init__(self, warps: int, schedulers: int, policy: str = "rr",
                 age_bits: int = 16) -> None:
        validate_config(warps, schedulers)
        if policy not in ("rr", "gto"):
            raise ValueError("policy must be rr or gto")
        self.warps = warps
        self.schedulers = schedulers
        self.per_sched = warps // schedulers
        self.policy = policy
        self.age_bits = age_bits
        self.age_max = (1 << age_bits) - 1
        self.rr = [0] * schedulers
        self.top_rr = 0
        self.ages = [0] * warps
        self.clear_counters()

    def clear_counters(self) -> None:
        self.grants = 0
        self.eligible = 0
        self.gto_overrides = 0
        self.ps_eligible = [0] * 4
        self.ps_grants = [0] * 4
        self.ps_issues = [0] * 4
        self.ps_stalls = [0] * 4

    def owned(self, s: int, p: int) -> int:
        return s + p * self.schedulers

    @staticmethod
    def _pe(vec: list[bool]) -> int:
        # Chisel PriorityEncoder assumes a set bit; on all-zero it yields the
        # last index. The legacy WarpScheduler and shell therefore use that
        # deterministic off-valid fallback; keep it for exact S=1 equivalence.
        for i, bit in enumerate(vec):
            if bit:
                return i
        return len(vec) - 1

    def comb(self, enable: bool, ready: int) -> dict:
        local_any = [False] * self.schedulers
        local_p = [0] * self.schedulers
        local_w = [0] * self.schedulers
        local_age = [0] * self.schedulers
        p = self.per_sched
        for s in range(self.schedulers):
            rbits = [((ready >> self.owned(s, i)) & 1) != 0
                     for i in range(p)]
            local_any[s] = any(rbits)
            rr_vec = [rbits[(self.rr[s] + off) % p] for off in range(p)]
            rr_p = (self.rr[s] + self._pe(rr_vec)) % p
            local_ages = [self.ages[self.owned(s, i)] for i in range(p)]
            max_local = max(
                [local_ages[i] if rbits[i] else 0 for i in range(p)])
            gto_p = self._pe([rbits[i] and local_ages[i] == max_local
                              for i in range(p)])
            local_p[s] = gto_p if self.policy == "gto" else rr_p
            local_w[s] = self.owned(s, local_p[s])
            local_age[s] = self.ages[local_w[s]] if local_any[s] else 0
        any_valid = any(local_any)
        if self.schedulers == 1:
            top_sched = 0
        elif self.policy == "rr":
            top_vec = [local_any[(self.top_rr + off) % self.schedulers]
                       for off in range(self.schedulers)]
            top_sched = (self.top_rr + self._pe(top_vec)) % self.schedulers
        else:
            max_age = max(local_age[s] if local_any[s] else 0
                          for s in range(self.schedulers))
            top_sched = self._pe([
                local_any[s] and local_age[s] == max_age
                for s in range(self.schedulers)])
        chosen_sched = top_sched if any_valid else 0
        return {
            "chosen": local_w[chosen_sched],
            "chosen_sched": chosen_sched,
            "valid": enable and any_valid,
            "local_ready": [
                [((ready >> self.owned(s, i)) & 1) != 0 for i in range(p)]
                for s in range(self.schedulers)],
            "local_any": local_any,
            "local_p": local_p,
        }

    def step(self, *, enable: bool, ready: int, fire: bool,
             perf_clear: bool = False) -> dict:
        c = self.comb(enable, ready)
        chosen = c["chosen"]
        chosen_sched = c["chosen_sched"]
        old_chosen_age = self.ages[chosen]
        min_age = min(
            [self.ages[w] for w in range(self.warps)
             if (ready >> w) & 1] or [self.age_max])
        # State updates happen independent of perf_clear, like the RTL.
        if enable:
            for w in range(self.warps):
                if not ((ready >> w) & 1):
                    continue
                if fire and chosen == w:
                    self.ages[w] = 0
                elif self.ages[w] != self.age_max:
                    self.ages[w] += 1
        if fire:
            s = chosen_sched
            if self.schedulers == 1:
                self.top_rr = 0
            else:
                self.top_rr = 0 if s == self.schedulers - 1 else s + 1
            if s < self.schedulers:
                lp = c["local_p"][s]
                if self.per_sched == 1:
                    self.rr[s] = 0
                else:
                    self.rr[s] = 0 if lp == self.per_sched - 1 else lp + 1
        if perf_clear:
            self.clear_counters()
            return c
        if enable:
            self.eligible += bin(ready & ((1 << self.warps) - 1)).count("1")
            for s in range(self.schedulers):
                bits = c["local_ready"][s]
                self.ps_eligible[s] += sum(1 for b in bits if b)
                if c["local_any"][s]:
                    self.ps_grants[s] += 1
                if c["local_any"][s] and not (fire and chosen_sched == s):
                    self.ps_stalls[s] += 1
        if fire:
            self.grants += 1
            if chosen_sched < self.schedulers:
                self.ps_issues[chosen_sched] += 1
            if self.policy == "gto" and old_chosen_age > min_age:
                self.gto_overrides += 1
        return c


class LegacySchedulerModel:
    """Independent model of the original single-scheduler WarpScheduler."""

    def __init__(self, warps: int, policy: str, age_bits: int = 16) -> None:
        self.warps = warps
        self.policy = policy
        self.age_max = (1 << age_bits) - 1
        self.rr = 0
        self.ages = [0] * warps
        self.grants = 0
        self.eligible = 0
        self.gto_overrides = 0

    def step(self, *, enable: bool, ready: int, fire: bool) -> dict:
        bits = [((ready >> w) & 1) != 0 for w in range(self.warps)]
        if self.policy == "rr":
            rot = [bits[(self.rr + off) % self.warps]
                   for off in range(self.warps)]
            chosen = (self.rr + SchedulerShellModel._pe(rot)) % self.warps
        else:
            ages = self.ages
            max_age = max([ages[w] if bits[w] else 0
                           for w in range(self.warps)])
            chosen = SchedulerShellModel._pe(
                [bits[w] and ages[w] == max_age for w in range(self.warps)])
        valid = enable and any(bits)
        min_age = min([self.ages[w] for w in range(self.warps) if bits[w]]
                      or [self.age_max])
        old_age = self.ages[chosen]
        if enable:
            for w in range(self.warps):
                if not bits[w]:
                    continue
                if fire and chosen == w:
                    self.ages[w] = 0
                elif self.ages[w] != self.age_max:
                    self.ages[w] += 1
        if fire:
            self.rr = 0 if chosen == self.warps - 1 else chosen + 1
            self.grants += 1
            if self.policy == "gto" and old_age > min_age:
                self.gto_overrides += 1
        if enable:
            self.eligible += sum(1 for b in bits if b)
        return {"chosen": chosen, "valid": valid}


class TestSchedulerShellModel(unittest.TestCase):
    def test_validate_configs_and_negative_cases(self) -> None:
        for warps, schedulers in ((2, 1), (2, 2), (4, 1), (4, 2),
                                  (4, 4), (8, 4)):
            validate_config(warps, schedulers)
        for warps, schedulers in ((2, 4), (1, 2), (8, 3), (4, 0), (4, 8)):
            with self.assertRaises(ValueError):
                validate_config(warps, schedulers)
        with self.assertRaises(ValueError):
            SchedulerShellModel(4, 2, policy="bad")

    def test_s1_exactly_matches_legacy_scheduler(self) -> None:
        rng = random.Random(0xA34A)
        for policy in ("rr", "gto"):
            sh = SchedulerShellModel(4, 1, policy, age_bits=5)
            legacy = LegacySchedulerModel(4, policy, age_bits=5)
            for cyc in range(300):
                ready = rng.randrange(16)
                enable = rng.random() < 0.8
                fire = enable and rng.random() < 0.7
                c = sh.step(enable=enable, ready=ready, fire=fire)
                l = legacy.step(enable=enable, ready=ready, fire=fire)
                self.assertEqual(c["chosen"], l["chosen"])
                self.assertEqual(c["valid"], l["valid"])
                self.assertEqual(sh.grants, legacy.grants)
                self.assertEqual(sh.eligible, legacy.eligible)
                self.assertEqual(sh.gto_overrides, legacy.gto_overrides)
                self.assertEqual(sh.ps_issues[0], legacy.grants)
                self.assertEqual(sh.ps_eligible[0], legacy.eligible)

    def test_two_scheduler_hierarchical_round_robin(self) -> None:
        m = SchedulerShellModel(4, 2, "rr")
        seq = [m.step(enable=True, ready=0b1111, fire=True)["chosen"]
               for _ in range(8)]
        self.assertEqual(seq, [0, 1, 2, 3, 0, 1, 2, 3])
        for s in range(2):
            self.assertEqual(m.ps_eligible[s], 16)
            self.assertEqual(m.ps_grants[s], 8)
            self.assertEqual(m.ps_issues[s], 4)
            self.assertEqual(m.ps_stalls[s], 4)
        self.assertEqual(m.eligible, 32)
        self.assertEqual(m.grants, 8)
        self.assertEqual(sum(m.ps_issues), m.grants)
        self.assertEqual(m.grants, 8)
        # Sparse mask: scheduler 1 has no eligible owned warp (owns {1, 3}).
        m = SchedulerShellModel(4, 2, "rr")
        seq = [m.step(enable=True, ready=0b0101, fire=True)["chosen"]
               for _ in range(4)]
        self.assertEqual(seq, [0, 2, 0, 2])
        self.assertEqual(m.ps_eligible[1], 0)
        self.assertEqual(m.ps_issues[0], 4)
        self.assertEqual(m.ps_issues[1], 0)

    def test_four_scheduler_sparse_and_single_issue(self) -> None:
        m = SchedulerShellModel(4, 4, "rr")
        seq = [m.step(enable=True, ready=0b1010, fire=True)
               for _ in range(3)]
        self.assertEqual([c["chosen"] for c in seq], [1, 3, 1])
        self.assertEqual([c["chosen_sched"] for c in seq], [1, 3, 1])
        self.assertEqual(m.grants, 3)
        self.assertEqual(sum(m.ps_issues), 3)
        self.assertEqual(m.ps_eligible[0], 0)
        self.assertEqual(m.ps_eligible[1], 3)
        self.assertEqual(m.ps_eligible[2], 0)
        self.assertEqual(m.ps_eligible[3], 3)

    def test_gto_priority_and_age_progression(self) -> None:
        m = SchedulerShellModel(4, 2, "gto", age_bits=8)
        seq = [m.step(enable=True, ready=0b1111, fire=True)["chosen"]
               for _ in range(4)]
        self.assertEqual(seq, [0, 2, 1, 3])
        self.assertEqual(m.gto_overrides, 3)
        # Enabled no-fire cycles grant/stall without issuing; age advances.
        m = SchedulerShellModel(4, 2, "gto", age_bits=3)
        m.step(enable=False, ready=0b1111, fire=False)
        self.assertEqual(m.eligible, 0)
        for _ in range(12):
            m.step(enable=True, ready=0b1111, fire=False)
        self.assertEqual(m.grants, 0)
        self.assertEqual(m.ps_issues[0], 0)
        self.assertEqual(m.ps_grants[0], 12)
        self.assertEqual(m.ps_stalls[0], 12)
        self.assertEqual(max(m.ages), 7)

    def test_perf_clear_and_scoreboard_ready_mask(self) -> None:
        m = SchedulerShellModel(4, 2, "rr")
        m.step(enable=True, ready=0b1111, fire=True)
        self.assertGreater(m.eligible, 0)
        m.step(enable=True, ready=0b1111, fire=True, perf_clear=True)
        self.assertEqual(m.eligible, 0)
        self.assertEqual(m.grants, 0)
        self.assertEqual((m.ps_eligible, m.ps_grants, m.ps_issues,
                          m.ps_stalls), ([0] * 4, [0] * 4, [0] * 4, [0] * 4))
        # A scoreboard-pending warp is cleared from the ready mask; the shell
        # never selects it while it is blocked.
        pending = 0b0100  # warp 2 blocked (owned by scheduler 0)
        ready = 0b1111 & ~pending
        for _ in range(8):
            c = m.step(enable=True, ready=ready, fire=True)
            self.assertNotEqual(c["chosen"], 2)
            self.assertTrue(c["valid"])

    def test_randomized_invariants_and_rf_interaction(self) -> None:
        rng = random.Random(0x5C4ED)
        for warps, schedulers in ((4, 2), (4, 4), (8, 2), (8, 4)):
            for policy in ("rr", "gto"):
                m = SchedulerShellModel(warps, schedulers, policy, 5)
                issued_total = 0
                for _ in range(250):
                    ready = rng.randrange(1 << warps)
                    enable = rng.random() < 0.85
                    fire = enable and any((ready >> w) & 1
                                          for w in range(warps))
                    if rng.random() < 0.05:
                        m.step(enable=enable, ready=ready, fire=fire,
                               perf_clear=True)
                        issued_total = 0
                        continue
                    before = m.grants
                    c = m.step(enable=enable, ready=ready, fire=fire)
                    self.assertEqual(c["valid"], enable and ready != 0)
                    # One shared issue slot per fire.
                    self.assertLessEqual(m.grants - before, 1)
                    if fire and c["valid"]:
                        self.assertEqual(m.grants - before, 1)
                        self.assertEqual(c["chosen"] % schedulers,
                                         c["chosen_sched"])
                    issued_total += 1 if fire else 0
                    self.assertEqual(m.eligible,
                                     sum(m.ps_eligible[:schedulers]))
                    self.assertEqual(m.grants,
                                     sum(m.ps_issues[:schedulers]))
                    for s in range(schedulers):
                        self.assertEqual(m.ps_grants[s],
                                         m.ps_issues[s] + m.ps_stalls[s])
                    for s in range(schedulers, 4):
                        self.assertEqual(m.ps_eligible[s], 0)
        # Banked RF / operand collector and the multi-scheduler shell share
        # the same single issue slot and ready mask; config accepts both.
        m = SchedulerShellModel(4, 2, "rr")
        ready = 0b0111  # e.g. a warp held in a collector bank conflict
        c = m.step(enable=True, ready=ready, fire=True)
        self.assertEqual(c["chosen"] % 2, c["chosen_sched"])
        self.assertTrue(c["valid"])

    def test_source_wiring_and_profile_rejection(self) -> None:
        import pathlib
        root = pathlib.Path(__file__).resolve().parents[1]
        sched = (root / "hw/src/main/scala/aurora/Scheduler.scala").read_text()
        cfg = (root / "hw/src/main/scala/aurora/Config.scala").read_text()
        simcfg = (root / "hw/src/main/scala/aurora/SimConfig.scala").read_text()
        build = (root / "scripts/build_sim.sh").read_text()
        top = (root / "hw/src/main/scala/aurora/AuroraTop.scala").read_text()
        cu = (root / "hw/src/main/scala/aurora/ComputeUnit.scala").read_text()
        main = (root / "sim/main.cpp").read_text()
        self.assertIn("class WarpSchedulerShell", sched)
        self.assertIn("Warp `w` is owned by scheduler", sched)
        self.assertIn("schedulers: Int = 1", cfg)
        self.assertIn("schedulers>1 does not support scalarExport", cfg)
        self.assertIn('AURORA_SCHEDULERS', simcfg)
        self.assertIn("AURORA_SCHEDULERS must be 1, 2 or 4", build)
        self.assertIn("AURORA_SCHEDULERS=$SCHEDULERS requires AURORA_WARPS",
                      build)
        self.assertIn("build/rtl-sched${SCHEDULERS}", build)
        self.assertIn("AURORA_SCHED_SHELL", build)
        self.assertIn("schedShellStats", top)
        self.assertIn("schedShellPerf", cu)
        self.assertIn("scheduler_shell", main)


if __name__ == "__main__":
    unittest.main()
