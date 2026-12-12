"""Guard the product docs against re-introduced tensor/accelerator claims.

P0 of the graphics-GPU plan removes tensor/MMA/cooperative-matrix/LLM claims
from the product documents.  The legacy ISA/history documents and the explicit
"Legacy, out of product scope" sections are allowed to keep them.

The check is deliberately mechanical: a banned term may only appear while the
enclosing Markdown heading stack contains a heading with "legacy" in it.  ATX
headings inside fenced code blocks (shell comments) are not section headings.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Product documents.  Legacy ISA/history documents (docs/01, docs/16,
# docs/mma.md, docs/ai-kernels.md) are intentionally not listed.
PRODUCT_DOCS = (
    "README.md",
    "sw/vulkan/README.md",
    "docs/00-vision.md",
    "docs/05-vulkan.md",
    "docs/07-roadmap.md",
    "docs/12-llvm-compiler.md",
    "docs/13-real-gpu-roadmap.md",
    "docs/14-verification-plan.md",
)

# Acronyms use word boundaries so ordinary words such as "command" or
# "summary" do not match; identifiers such as demo_llm / mma_f16 are caught by
# the trailing-separator alternative.
BANNED = re.compile(
    r"\b(?:MMA|GEMV|GEMM|FP8|TF32|INT4)\b"
    r"|\bcooperative\b"
    r"|\bLLM\b"
    r"|\btensor"
    r"|(?:mma|gemm|gemv|llm)[_./-]",
    re.IGNORECASE,
)

ATX_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


def _violations(path: Path) -> list[tuple[int, str, str]]:
    """Return (line number, enclosing heading, offending line)."""
    stack: list[tuple[int, str]] = []
    found: list[tuple[int, str, str]] = []
    in_fence = False

    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if FENCE.match(raw):
            in_fence = not in_fence
            continue

        if not in_fence:
            heading = ATX_HEADING.match(raw)
            if heading:
                level = len(heading.group(1))
                text = heading.group(2)
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text))

        if not BANNED.search(raw):
            continue
        if any("legacy" in text.lower() for _, text in stack):
            continue

        enclosing = stack[-1][1] if stack else "<document start>"
        found.append((lineno, enclosing, raw.strip()))

    return found


class TestProductDocScope(unittest.TestCase):
    def test_product_docs_have_no_unlabelled_accelerator_claims(self) -> None:
        failures: list[str] = []
        for rel in PRODUCT_DOCS:
            path = ROOT / rel
            self.assertTrue(path.is_file(), f"missing product doc: {rel}")
            for lineno, heading, line in _violations(path):
                failures.append(f"{rel}:{lineno} (heading {heading!r}): {line}")

        self.assertFalse(
            failures,
            "tensor/accelerator terms outside a Legacy heading:\n"
            + "\n".join(failures),
        )


if __name__ == "__main__":
    unittest.main()
