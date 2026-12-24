#!/usr/bin/env python3
"""A fake deqp-vk used only to self-test tests/cts/run_cts.py.

It mirrors the dEQP command-line shape closely enough for the harness: repeated
``--deqp-case=`` patterns, ``--deqp-log-filename=``, and dEQP's per-case result
lines plus the ``Test run totals`` summary.  It is not a CTS implementation and
never produces a conformance result.

The status is derived from the case-name suffix so a test can request each
outcome without a table:

  dEQP-VK.fake.pass                  -> Pass
  dEQP-VK.fake.fail                  -> Fail
  dEQP-VK.fake.not_supported         -> NotSupported
  dEQP-VK.fake.quality_warning       -> QualityWarning
  dEQP-VK.fake.two_line              -> Pass, printed in the older
                                        result-on-the-next-line form
  anything else                      -> Pass

Set ``FAKE_DEQP_VALIDATION=1`` to emit a validation-layer error line.
Set ``FAKE_DEQP_EXIT=<n>`` to return a non-zero process status after printing.
Set ``FAKE_DEQP_DUPLICATE=1`` to emit a conflicting duplicate result line.
"""

from __future__ import annotations

import fnmatch
import os
import sys
from pathlib import Path


def status_for(name: str) -> str:
    suffix = name.rsplit(".", 1)[-1]
    return {
        "fail": "Fail",
        "not_supported": "NotSupported",
        "quality_warning": "QualityWarning",
        "two_line": "Pass",
    }.get(suffix, "Pass")


def trie_names(text: str) -> list[str]:
    def parse_node(i: int) -> tuple[list[str], int]:
        assert text[i] == "{"
        i += 1
        names: list[str] = []
        while i < len(text) and text[i] != "}":
            j = i
            while j < len(text) and text[j] not in "{,}":
                j += 1
            segment = text[i:j]
            if j < len(text) and text[j] == "{":
                children, j = parse_node(j)
                names.extend(f"{segment}.{child}" for child in children)
            else:
                names.append(segment)
            i = j
            if i < len(text) and text[i] == ",":
                i += 1
        if i < len(text) and text[i] == "}":
            i += 1
        return names, i

    stripped = text.strip()
    if not stripped:
        return []
    names, _ = parse_node(0)
    return names

def main(argv: list[str]) -> int:
    patterns: list[str] = []
    log_path = None
    for arg in argv:
        if arg.startswith("--deqp-case="):
            patterns.extend(p for p in arg.split("=", 1)[1].split(",") if p)
        elif arg.startswith("--deqp-caselist-file="):
            path = Path(arg.split("=", 1)[1])
            patterns.extend(trie_names(path.read_text()))
        elif arg.startswith("--deqp-caselist="):
            patterns.extend(trie_names(arg.split("=", 1)[1]))
        elif arg.startswith("--deqp-log-filename="):
            log_path = Path(arg.split("=", 1)[1])
        elif arg in ("--help", "-h"):
            print("fake deqp-vk: --deqp-case=... --deqp-caselist-file=... "
                  "--deqp-log-filename=...")
            return 0
    # The fake only knows the cases a test asks for.  A wildcard selects the
    # fixed corpus below, which keeps the stub deterministic.
    corpus = [
        "dEQP-VK.fake.pass",
        "dEQP-VK.fake.fail",
        "dEQP-VK.fake.not_supported",
        "dEQP-VK.fake.quality_warning",
        "dEQP-VK.fake.two_line",
    ]
    selected: list[str] = []
    for pattern in patterns:
        if pattern in corpus:
            selected.append(pattern)
        else:
            selected.extend(n for n in corpus if fnmatch.fnmatchcase(n, pattern))
    selected = list(dict.fromkeys(selected))

    print(f"fake deqp-vk: {len(selected)} case(s)")
    counts = {"Pass": 0, "Fail": 0, "NotSupported": 0, "QualityWarning": 0}
    for name in selected:
        status = status_for(name)
        counts[status] = counts.get(status, 0) + 1
        if name.endswith(".two_line"):
            print(f"Test case '{name}'..")
            print("Test case duration in microseconds = 10 us")
            print(status)
        else:
            print(f"Test case '{name}'..{status}")
    total = len(selected)
    warnings = counts.get("QualityWarning", 0)
    print(
        f"Test run totals: Passed: {counts['Pass']}/{total} "
        f"Failed: {counts['Fail']}/{total} "
        f"Not supported: {counts['NotSupported']}/{total} "
        f"Quality warnings: {warnings}/{total} "
        f"Warnings: {warnings}/{total}"
    )
    if os.environ.get("FAKE_DEQP_VALIDATION") == "1":
        print("Validation Error: VUID-vkCmdDraw-None-00000 fake validation error")
    if os.environ.get("FAKE_DEQP_DUPLICATE") == "1" and selected:
        print(f"Test case '{selected[0]}'..Fail")
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            "<?xml version=\"1.0\"?><FakeDeqpLog cases=\"%d\"/>\n" % total
        )
    return int(os.environ.get("FAKE_DEQP_EXIT", "0"))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
