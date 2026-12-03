"""Tests for the G1.4 litmus corpus and its outcome checker.

Runs the whole corpus under the reference emulator and checks that:

* every variant observes only a permitted outcome;
* the SC reference model never produces a weak-only outcome;
* the checker *rejects* each frozen weak outcome when the acq/rel or fence
  style is used (so a future weak model that produced one would fail), and
  accepts it in relaxed/weak mode;
* the checked-in gem5 arch-gate programs are in sync with the corpus and
  their golden windows contain permitted outcomes.

Run from the repository root::

    PYTHONPATH=sw python3 -m unittest discover -s tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sw"))
sys.path.insert(0, str(ROOT / "tests/litmus"))

import corpus  # noqa: E402
import run_litmus  # noqa: E402
from aurora_asm import golden  # noqa: E402


class LitmusCorpusTest(unittest.TestCase):
    def test_corpus_self_check(self) -> None:
        self.assertEqual(run_litmus.self_check(), [])

    def test_expected_test_set(self) -> None:
        self.assertEqual({t.name for t in corpus.TESTS},
                         {"mp", "sb", "lb", "iriw", "wrc", "rwc"})
        self.assertEqual(len(corpus.variants()), 6 * 3 * 3)

    def test_programs_in_sync(self) -> None:
        self.assertEqual(run_litmus.check_programs(), [])

    def test_all_variants_only_permitted_outcomes(self) -> None:
        seen_weak = 0
        for variant in corpus.variants():
            outcome, _steps, _lane_steps = run_litmus.run_variant(variant)
            reason = corpus.check_outcome(variant, outcome, model="sc")
            self.assertIsNone(reason, variant.name)
            self.assertIn(outcome, variant.allowed, variant.name)
            if outcome in variant.test.weak_outcomes:
                seen_weak += 1
        # The SC model must not produce a weak-only outcome.
        self.assertEqual(seen_weak, 0)

    def test_forbidden_outcomes_are_rejected(self) -> None:
        for test in corpus.TESTS:
            for weak in test.weak_outcomes:
                with self.subTest(test=test.name, outcome=weak):
                    relaxed = corpus.Variant(test, "GPU", "relaxed")
                    self.assertIsNone(corpus.check_outcome(
                        relaxed, weak, model="weak"))
                    # Relaxed permits it, but the SC model cannot produce it.
                    self.assertIsNotNone(corpus.check_outcome(
                        relaxed, weak, model="sc"))
                    for style in ("acqrel", "fence"):
                        variant = corpus.Variant(test, "GPU", style)
                        self.assertIsNotNone(corpus.check_outcome(
                            variant, weak, model="weak"))
                        self.assertIn(weak, variant.forbidden)

    def test_gate_programs_cover_every_test(self) -> None:
        names = {corpus.gate_vector_name(v) for v in corpus.GATE_VARIANTS}
        self.assertEqual(names, {
            "litmus_mp", "litmus_sb", "litmus_lb", "litmus_iriw",
            "litmus_wrc", "litmus_rwc", "litmus_mp_relaxed",
            "litmus_mp_fence",
        })

    def test_golden_windows_hold_permitted_outcomes(self) -> None:
        results = {r.name: r for r in golden.generate_all()}
        for variant in corpus.GATE_VARIANTS:
            name = corpus.gate_vector_name(variant)
            result = results[name]
            window = {variant.test.outcome_addrs[i]:
                      int.from_bytes(result.gold[
                          variant.test.outcome_addrs[i] - result.gold_base:
                          variant.test.outcome_addrs[i] - result.gold_base + 4],
                          "little")
                      for i in range(len(variant.test.outcome_addrs))}
            outcome = tuple(window[addr] for addr in variant.test.outcome_addrs)
            self.assertIsNone(
                corpus.check_outcome(variant, outcome, model="sc"),
                f"{name}: {outcome}")


if __name__ == "__main__":
    unittest.main()
