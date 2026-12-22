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
import weak_cases  # noqa: E402
import weak_model  # noqa: E402
from aurora_asm import assembler, golden  # noqa: E402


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


class WeakModelTest(unittest.TestCase):
    """Independent bounded store-buffer model for the G5.xd RTL slice."""

    def test_sc_model_matches_corpus_sc_sets(self) -> None:
        for test in corpus.TESTS:
            if test.name not in weak_model.CANONICAL_MAKERS:
                continue
            case = weak_model.canonical_case(test.name, "relaxed", "GPU")
            self.assertEqual(weak_model.permitted_outcomes(case, "sc"),
                             test.sc_outcomes, test.name)

    def test_weak_model_subset_of_spec_permitted(self) -> None:
        for test_name in weak_model.CANONICAL_MAKERS:
            test = corpus.TESTS_BY_NAME[test_name]
            for style in corpus.STYLES:
                for scope in corpus.SCOPES:
                    case = weak_model.canonical_case(test_name, style, scope)
                    weak = weak_model.permitted_outcomes(case, "weak")
                    sc = weak_model.permitted_outcomes(case, "sc")
                    spec = corpus.Variant(test, scope, style)
                    self.assertTrue(sc <= weak, (test_name, style, scope))
                    self.assertTrue(weak <= spec.allowed,
                                    (test_name, style, scope, weak - spec.allowed))
                    if style != "relaxed":
                        self.assertEqual(weak, sc, (test_name, style, scope))
                    self.assertTrue(weak, (test_name, style, scope))

    def test_store_buffering_weak_witness(self) -> None:
        for scope in weak_model.SCOPES:
            relaxed = weak_model.canonical_case("sb", "relaxed", scope)
            self.assertIn((0, 0), weak_model.permitted_outcomes(relaxed, "weak"))
            self.assertNotIn((0, 0), weak_model.permitted_outcomes(relaxed, "sc"))
            for style in ("acqrel", "fence"):
                ordered = weak_model.canonical_case("sb", style, scope)
                self.assertNotIn(
                    (0, 0), weak_model.permitted_outcomes(ordered, "weak"),
                    (style, scope))

    def test_message_passing_forbids_flag_before_data(self) -> None:
        for style in ("acqrel", "fence"):
            for scope in weak_model.SCOPES:
                case = weak_model.canonical_case("mp", style, scope)
                self.assertNotIn(
                    (1, 0), weak_model.permitted_outcomes(case, "weak"),
                    (style, scope))

    def test_iriw_single_coherence_forbids_disagreement(self) -> None:
        # This bounded single-L1/L2 slice is multi-copy atomic: the classical
        # IRIW disagreement is forbidden even in relaxed mode (honest gap).
        self.assertNotIn(
            (1, 0, 1, 0),
            weak_model.permitted_outcomes(
                weak_model.canonical_case("iriw", "relaxed", "GPU"), "weak"))

    def test_illegal_model_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            weak_model.canonical_case("mp", "bogus", "GPU")
        with self.assertRaises(ValueError):
            weak_model.canonical_case("mp", "relaxed", "BOGUS")
        with self.assertRaises(ValueError):
            weak_model.Op("load", addr="x", dest=0, order="rel").validated()
        with self.assertRaises(ValueError):
            weak_model.LitmusCase(
                "bad",
                ((weak_model.Op("load", addr="x", dest=0),),),
                2,
            ).validated()

    def test_canonical_assembly_emits_and_assembles(self) -> None:
        for test_name in weak_model.CANONICAL_MAKERS:
            for style in corpus.STYLES:
                for scope in corpus.SCOPES:
                    case = weak_model.canonical_case(test_name, style, scope)
                    text = weak_cases.emit_source(case)
                    program = assembler.assemble(
                        text, filename=f"<weak:{test_name}:{style}:{scope}>")
                    self.assertTrue(program.words)


    def test_tso_model_and_seq_cst_scope(self) -> None:
        for test_name in weak_model.CANONICAL_MAKERS:
            for style in corpus.STYLES:
                for scope in corpus.SCOPES:
                    case = weak_model.canonical_case(test_name, style, scope)
                    sc = weak_model.permitted_outcomes(case, "sc")
                    weak = weak_model.permitted_outcomes(case, "weak")
                    tso = weak_model.permitted_outcomes(case, "tso")
                    self.assertTrue(sc <= tso, (test_name, style, scope))
                    self.assertEqual(tso, weak, (test_name, style, scope))
                    spec = corpus.Variant(
                        corpus.TESTS_BY_NAME[test_name], scope, style)
                    self.assertTrue(tso <= spec.allowed,
                                    (test_name, style, scope))
        for scope in weak_model.SCOPES:
            seq_sb = weak_model.make_seq_cst_sb(scope)
            self.assertNotIn((0, 0),
                             weak_model.permitted_outcomes(seq_sb, "tso"))
            self.assertNotIn((0, 0),
                             weak_model.permitted_outcomes(seq_sb, "sc"))
            self.assertEqual(
                weak_model.permitted_outcomes(seq_sb, "tso"),
                weak_model.permitted_outcomes(seq_sb, "sc"))
            seq_mp = weak_model.make_seq_cst_mp(scope)
            self.assertNotIn((1, 0),
                             weak_model.permitted_outcomes(seq_mp, "tso"))
            # seq_cst source lowers through the AISA ACQ_REL/ACQ/REL tokens
            src = weak_cases.emit_source(seq_sb)
            asm = assembler.assemble(src, filename=f"<seq:{scope}>")
            self.assertTrue(asm.text_words)
            # Relaxed SB admits the weak store-buffered outcome.
            sb = weak_model.canonical_case("sb", "relaxed", scope)
            self.assertIn((0, 0), weak_model.permitted_outcomes(sb, "tso"))
            self.assertNotIn((0, 0), weak_model.permitted_outcomes(sb, "sc"))

    def test_scope_order_field_faults(self) -> None:
        for bad in ("rel", "acq_rel"):
            with self.assertRaises(ValueError):
                weak_model.Op("load", addr="x", dest=0, order=bad).validated()
        for bad in ("acq", "acq_rel"):
            with self.assertRaises(ValueError):
                weak_model.Op("store", addr="x", value=1,
                              order=bad).validated()
        for kind in ("store", "load", "fence"):
            with self.assertRaises(ValueError):
                weak_model.Op(kind, addr="x",
                              dest=0 if kind == "load" else None,
                              scope="BOGUS").validated()
        with self.assertRaises(ValueError):
            weak_model.Op("barrier").validated()
        with self.assertRaises(ValueError):
            weak_model.Op("store", addr="x", value=1, order="rel",
                          scoped=False).validated()
        with self.assertRaises(ValueError):
            weak_model.Op("load", addr="x", dest=0, order="acq",
                          scoped=False).validated()
        # Valid boundary controls: CTA seq_cst and legal v1 fence.
        op = weak_model.Op("store", addr="x", value=1, scope="CTA",
                           order="seq_cst").validated()
        self.assertEqual(op.scope, "CTA")
        weak_model.Op("fence", order="acq_rel", scoped=False,
                      scope="SYS").validated()
        weak_model.Op("fence", order="relaxed", scoped=False,
                      scope="GPU").validated()
        with self.assertRaises(ValueError):
            weak_model.permitted_outcomes(
                weak_model.canonical_case("mp", "relaxed", "GPU"),
                "invalid_model")

    def test_seeded_random_model_has_permitted_and_forbidden_sets(self) -> None:
        for seed in range(8):
            case = weak_cases.random_case(seed)
            weak = weak_model.permitted_outcomes(case, "weak")
            sc = weak_model.permitted_outcomes(case, "sc")
            forbidden = weak_model.forbidden_outcomes(case, "weak")
            self.assertTrue(weak, seed)
            self.assertTrue(sc <= weak, seed)
            self.assertTrue(weak & forbidden == frozenset(), seed)
            emits = weak_cases.emit_source(case)
            self.assertIn(".kernel", emits)


if __name__ == "__main__":
    unittest.main()
