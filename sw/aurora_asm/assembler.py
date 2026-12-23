"""AISA v1/v2 two-pass assembler.

Syntax is documented in ``sw/aurora_asm/README.md``.  The assembler is a pure
library at its core (:func:`assemble`, :func:`assemble_file`) and also provides
a CLI::

    PYTHONPATH=sw python3 -m aurora_asm.assembler in.s -o out.hex \
        --isa v2 --emit-json out.json --bin out.bin --listing out.lst \
        --image out.img

The CLI is also reachable as ``python3 -m aurora_asm.asm``.

``--isa v1`` (the CLI default) restricts source to the AISA v1 target: class 7
(v2-C) mnemonics and v2-L 128-bit words are rejected.  ``--isa v2`` accepts
the v1 ISA, the v2-C extension words and the 128-bit v2-L words.  The library
keeps ``isa="auto"`` as its default so existing callers that assemble v2
source keep working; pass ``isa="v1"``/``"v2"`` to select a target explicitly.
A source file may also write ``.isa v2`` to raise the target from that line.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from . import isa

__all__ = [
    "AssemblyError", "InstructionRecord", "AssembledProgram",
    "assemble", "assemble_file", "validate_divergence", "ISA_MODES",
    "MAX_MASK_STACK_DEPTH", "DEFAULT_DATA_BASE", "main",
]

DEFAULT_DATA_BASE = 0x1000
DEFAULT_IMAGE_DATA_OFFSET = 0x100000
CONST_BANK_SIZE = 0x10000  # 64 KiB constant bank (LDC)

#: Accepted assembler targets.  ``auto`` is the permissive library default;
#: the CLI default is ``v1`` (docs/16-aisa-v2.md §8.3).
ISA_MODES = ("auto", "v1", "v2")


# ---------------------------------------------------------------------------
# Errors and source locations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceLine:
    filename: str
    lineno: int
    text: str


class AssemblyError(Exception):
    """An assembly error with file/line context."""

    def __init__(self, message: str, line: SourceLine | None = None):
        self.message = message
        self.line_info = line
        super().__init__(self._format())

    def _format(self) -> str:
        if self.line_info is None:
            return f"error: {self.message}"
        loc = f"{self.line_info.filename}:{self.line_info.lineno}"
        return f"{loc}: error: {self.message}"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self._format()


def _fail(line: SourceLine | None, message: str) -> "AssemblyError":
    raise AssemblyError(message, line)


# ---------------------------------------------------------------------------
# Text handling helpers
# ---------------------------------------------------------------------------


def _strip_comment(text: str) -> str:
    """Remove ``;``/``#``/``//`` comments, respecting quoted strings."""
    out: list[str] = []
    quote: str | None = None
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if quote is not None:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c in ('"', "'"):
            quote = c
            out.append(c)
            i += 1
            continue
        if c in (";", "#"):
            break
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            break
        out.append(c)
        i += 1
    return "".join(out)


def _split_operands(text: str) -> list[str]:
    """Split a comma-separated operand list, respecting []/() and strings."""
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    quote: str | None = None
    i = 0
    while i < len(text):
        c = text[i]
        if quote is not None:
            current.append(c)
            if c == "\\" and i + 1 < len(text):
                current.append(text[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c in ('"', "'"):
            quote = c
            current.append(c)
        elif c in "[(":
            depth += 1
            current.append(c)
        elif c in "])":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced closing bracket")
            current.append(c)
        elif c == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(c)
        i += 1
    if quote is not None:
        raise ValueError("unterminated string literal")
    if depth != 0:
        raise ValueError("unbalanced bracket")
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


_ESCAPES = {
    "n": 0x0A, "t": 0x09, "r": 0x0D, "0": 0x00, "\\": 0x5C,
    '"': 0x22, "'": 0x27, "a": 0x07, "b": 0x08, "f": 0x0C, "v": 0x0B,
}


def _parse_string_literal(text: str, line: SourceLine) -> bytes:
    text = text.strip()
    if not text.startswith('"'):
        _fail(line, f"expected a quoted string, got {text!r}")
    out = bytearray()
    i = 1
    while i < len(text):
        c = text[i]
        if c == '"':
            rest = text[i + 1:].strip()
            if rest:
                _fail(line, f"unexpected text after string literal: {rest!r}")
            return bytes(out)
        if c == "\\":
            i += 1
            if i >= len(text):
                _fail(line, "unterminated escape sequence")
            esc = text[i]
            if esc == "x":
                hex_digits = text[i + 1:i + 3]
                if len(hex_digits) != 2 or not re.fullmatch(
                        r"[0-9A-Fa-f]{2}", hex_digits):
                    _fail(line, f"invalid \\x escape {text[i - 1:i + 3]!r}")
                out.append(int(hex_digits, 16))
                i += 3
                continue
            if esc in _ESCAPES:
                out.append(_ESCAPES[esc])
                i += 1
                continue
            _fail(line, f"unknown escape sequence \\{esc}")
        out.append(ord(c) & 0xFF)
        i += 1
    _fail(line, "unterminated string literal")


# ---------------------------------------------------------------------------
# Expression evaluation
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(?P<num>0[xX][0-9A-Fa-f_]+|0[bB][01_]+|0[oO][0-7_]+|[0-9][0-9_]*)"
    r"|(?P<ident>[A-Za-z_.$][A-Za-z0-9_.$]*)"
    r"|(?P<op><<|>>|[-+*/%&|^~()])"
    r")"
)


class _Expression:
    """Small C-style integer expression evaluator."""

    def __init__(self, text: str, symbols: dict[str, int], dot: int,
                 line: SourceLine):
        self.text = text
        self.symbols = symbols
        self.dot = dot
        self.line = line
        self.tokens = self._tokenize(text)
        self.pos = 0

    def _tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        pos = 0
        while pos < len(text):
            m = _TOKEN_RE.match(text, pos)
            if not m or m.end() == pos:
                snippet = text[pos:].strip()
                if not snippet:
                    break
                _fail(self.line, f"invalid expression near {snippet!r}")
            tokens.append(m.group(0).strip())
            pos = m.end()
        if not tokens:
            _fail(self.line, "empty expression")
        return tokens

    def _peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _next(self) -> str:
        tok = self._peek()
        if tok is None:
            _fail(self.line, f"unexpected end of expression {self.text!r}")
        self.pos += 1
        return tok

    def evaluate(self) -> int:
        value = self._parse_or()
        if self._peek() is not None:
            _fail(self.line, f"unexpected token {self._peek()!r} in {self.text!r}")
        return value

    def _parse_or(self) -> int:
        value = self._parse_xor()
        while self._peek() == "|":
            self._next()
            value |= self._parse_xor()
        return value

    def _parse_xor(self) -> int:
        value = self._parse_and()
        while self._peek() == "^":
            self._next()
            value ^= self._parse_and()
        return value

    def _parse_and(self) -> int:
        value = self._parse_shift()
        while self._peek() == "&":
            self._next()
            value &= self._parse_shift()
        return value

    def _parse_shift(self) -> int:
        value = self._parse_add()
        while self._peek() in ("<<", ">>"):
            op = self._next()
            rhs = self._parse_add()
            if rhs < 0:
                _fail(self.line, "negative shift count")
            value = value << rhs if op == "<<" else value >> rhs
        return value

    def _parse_add(self) -> int:
        value = self._parse_mul()
        while self._peek() in ("+", "-"):
            op = self._next()
            rhs = self._parse_mul()
            value = value + rhs if op == "+" else value - rhs
        return value

    def _parse_mul(self) -> int:
        value = self._parse_unary()
        while self._peek() in ("*", "/", "%"):
            op = self._next()
            rhs = self._parse_unary()
            if rhs == 0 and op in ("/", "%"):
                _fail(self.line, "division by zero in expression")
            if op == "*":
                value *= rhs
            else:
                q = abs(value) // abs(rhs)
                if (value < 0) != (rhs < 0):
                    q = -q
                value = q if op == "/" else value - q * rhs
        return value

    def _parse_unary(self) -> int:
        tok = self._peek()
        if tok in ("+", "-", "~"):
            self._next()
            value = self._parse_unary()
            if tok == "-":
                return -value
            if tok == "~":
                return ~value
            return value
        return self._parse_primary()

    def _parse_primary(self) -> int:
        tok = self._next()
        if tok == "(":
            value = self._parse_or()
            if self._next() != ")":
                _fail(self.line, f"expected ')' in {self.text!r}")
            return value
        if tok[0].isdigit():
            raw = tok.replace("_", "")
            try:
                if raw.lower().startswith("0x"):
                    return int(raw, 16)
                if raw.lower().startswith("0b"):
                    return int(raw, 2)
                if raw.lower().startswith("0o"):
                    return int(raw, 8)
                return int(raw, 10)
            except ValueError:
                _fail(self.line, f"invalid number {tok!r}")
        if tok == ".":
            return self.dot
        if re.fullmatch(r"[A-Za-z_.$][A-Za-z0-9_.$]*", tok):
            if tok in self.symbols:
                return self.symbols[tok]
            _fail(self.line, f"undefined symbol {tok!r}")
        _fail(self.line, f"unexpected token {tok!r} in {self.text!r}")


def _eval_expr(text: str, symbols: dict[str, int], dot: int,
               line: SourceLine) -> int:
    return _Expression(text.strip(), symbols, dot, line).evaluate()


# ---------------------------------------------------------------------------
# Mnemonic / type-suffix resolution
# ---------------------------------------------------------------------------

_SUFFIX_TOKENS = {
    "SAT", "UN", "U", "S",
    "U8", "S8", "U16", "S16", "U32", "S32", "U64", "S64",
    "64", "128",
    *{f"T{i}" for i in range(8)},
}

_GENERIC_TYPE_SUFFIX = {
    "U8": 0, "S8": 1, "U16": 2, "S16": 3, "U32": 4, "S32": 5,
    "U64": 6, "S64": 6, "64": 6, "128": 7, "U": 1, "S": 0, "UN": 1,
}


def _suffix_to_typ(mode: str, suffix: str, line: SourceLine) -> int:
    if mode == isa.TM_FIXED:
        _fail(line, f"type suffix .{suffix} is not valid for this instruction")
    m = re.fullmatch(r"T([0-7])", suffix)
    if m:
        return int(m.group(1))
    if mode == isa.TM_MEM:
        mapping = {"U8": 0, "S8": 1, "U16": 2, "S16": 3, "U32": 4,
                   "S32": 5, "U64": 6, "64": 6, "128": 7, "U": 4, "S": 5}
        if suffix in mapping:
            return mapping[suffix]
    elif mode == isa.TM_UNSIGNED:
        if suffix in ("U", "U8", "U16", "U32", "U64"):
            return 1
        if suffix in ("S", "S8", "S16", "S32", "S64"):
            return 0
    elif mode == isa.TM_SEXT:
        mapping = {"U8": 0, "S8": 1, "U16": 2, "S16": 3, "U32": 4,
                   "S32": 5, "U": 0, "S": 1, "U64": 6, "S64": 6, "64": 6,
                   "128": 7}
        if suffix in mapping:
            return mapping[suffix]
    elif mode == isa.TM_FP_CMP:
        if suffix == "UN":
            return 1
    elif mode == isa.TM_FP:
        pass  # only .T<n> and .SAT are valid for FP operands
    elif mode == isa.TM_NONE:
        if suffix in _GENERIC_TYPE_SUFFIX:
            return _GENERIC_TYPE_SUFFIX[suffix]
    _fail(line, f"type suffix .{suffix} is not valid for this instruction")


def _resolve_mnemonic(mnemonic: str, line: SourceLine
                      ) -> tuple[isa.OpInfo | isa.LongOpInfo, int, bool]:
    """Resolve a possibly suffixed mnemonic to (opinfo, typ, sat)."""
    name = mnemonic.strip().upper()
    info = isa.lookup_mnemonic(name)
    if info is not None:
        return info, info.default_typ, False
    long_info = isa.lookup_long_mnemonic(name)
    if long_info is not None:
        # v2-L mnemonics are exact: no .SAT/.T<n>/type suffix may follow.
        return long_info, long_info.typ, False

    suffixes: list[str] = []
    base = name
    while True:
        base, sep, suffix = base.rpartition(".")
        if not sep:
            _fail(line, f"unknown instruction mnemonic {mnemonic!r}")
        if suffix not in _SUFFIX_TOKENS:
            _fail(line, f"unknown instruction mnemonic {mnemonic!r}")
        suffixes.insert(0, suffix)
        info = isa.lookup_mnemonic(base)
        long_info = isa.lookup_long_mnemonic(base)
        if info is not None or long_info is not None:
            if long_info is not None:
                _fail(line, f"v2-L instruction {long_info.mnemonic} does not "
                            f"take a suffix")
            break

    typ = info.default_typ
    typ_set = False
    sat = False
    sat_set = False
    for suffix in suffixes:
        if suffix == "SAT":
            if sat_set:
                _fail(line, "duplicate .SAT suffix")
            if info.typ_mode == isa.TM_FIXED:
                _fail(line, f"{info.mnemonic} does not take a .SAT suffix")
            sat = True
            sat_set = True
            continue
        if suffix == "S64" and info.cls == isa.CLS_MEM and \
                info.op in (10, 11, 12):
            if info.fixed_imm18 not in (1, 2):
                _fail(line, f"{info.mnemonic} .S64 is defined only for "
                            f"atomic MIN/MAX")
            if typ_set:
                _fail(line, f"multiple type suffixes in {mnemonic!r}")
            if sat_set:
                _fail(line, "duplicate .S64/.SAT suffix")
            typ = isa.TYP_U64
            typ_set = True
            sat = True
            sat_set = True
            continue
        if typ_set:
            _fail(line, f"multiple type suffixes in {mnemonic!r}")
        typ = _suffix_to_typ(info.typ_mode, suffix, line)
        typ_set = True
    if info.cls == isa.CLS_SYS and sat:
        _fail(line, f"{info.mnemonic} does not take a .SAT suffix")
    if (info.cls == isa.CLS_SYS and info.typ_mode == isa.TM_NONE
            and (typ_set or sat)):
        _fail(line, f"{info.mnemonic} does not take a type or .SAT suffix")
    return info, typ, sat


# ---------------------------------------------------------------------------
# Layout / parsed program
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InstructionRecord:
    addr: int
    word: int
    source: str
    filename: str
    lineno: int
    #: High 64-bit half of a v2-L 128-bit word (``None`` for a 64-bit word).
    word_hi: int | None = None

    @property
    def long(self) -> bool:
        return self.word_hi is not None

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "addr": self.addr,
            "hex": f"{self.word:016x}",
            "word": f"0x{self.word:016x}",
            "file": self.filename,
            "line": self.lineno,
            "source": self.source,
        }
        if self.word_hi is not None:
            data["hex_hi"] = f"{self.word_hi:016x}"
            data["word_hi"] = f"0x{self.word_hi:016x}"
            data["width"] = 16
        else:
            data["width"] = 8
        return data


@dataclass
class AssembledProgram:
    """Result of assembling one source file."""

    text_words: list[int]
    text_base: int
    data: bytes
    data_base: int
    labels: dict[str, int]
    records: list[InstructionRecord]
    kernel: str | None
    entry: int
    filename: str
    #: Target that was actually used (``v1``/``v2``); ``auto`` resolves to
    #: ``v2`` when any v2 construct was emitted, else ``v1``.
    isa_mode: str = "v1"

    # -- capability descriptor (docs/16-aisa-v2.md §3.4, §8.3) -------------
    @property
    def isa_version(self) -> int:
        """The AISA version this image targets (``S2R %isa_version``)."""
        return isa.ISA_VERSION if self.isa_mode == "v2" else isa.ISA_VERSION_V1

    @property
    def isa_features(self) -> int:
        """Feature bitmask advertised by the target machine."""
        return isa.ISA_FEATURES if self.isa_mode == "v2" else 0

    @property
    def e_flags(self) -> int:
        """ELF ``e_flags`` proposal: bit 0 marks an AISA v2 image (§8.3)."""
        return 1 if self.isa_mode == "v2" else 0

    def capability_descriptor(self) -> dict[str, object]:
        """Tool-readable capability metadata (also emitted in ``to_dict``)."""
        return {
            "isa": self.isa_mode,
            "isa_version": f"0x{self.isa_version:08x}",
            "isa_features": f"0x{self.isa_features:08x}",
            "e_flags": self.e_flags,
            "feature_names": [
                name for bit, name in enumerate(isa.ISA_FEATURE_NAMES)
                if self.isa_features & (1 << bit)
            ],
        }

    def elf_note(self) -> bytes:
        """The ``.note.aurora.isa`` ELF note payload for this image."""
        from . import capability
        return capability.build_note(
            isa_version=self.isa_version,
            isa_features=self.isa_features,
            e_flags=self.e_flags,
        )

    # -- conversions ------------------------------------------------------
    @property
    def words(self) -> list[int]:
        return self.text_words

    def to_bin(self) -> bytes:
        return b"".join(word.to_bytes(8, "little") for word in self.text_words)

    def to_hex(self) -> str:
        """``$readmemh`` image: one 16-hex-digit word (numeric value) per line."""
        return "".join(f"{word:016x}\n" for word in self.text_words)

    def image(self, data_offset: int | None = None) -> bytes:
        """Flat little-endian byte image.

        Code is written at :attr:`text_base` (normally 0).  Data is written at
        its assembled address unless ``data_offset`` is given, in which case it
        is placed at that file offset instead.  Gaps are zero-filled.
        """
        code = self.to_bin()
        data = self.data
        if not data:
            return code
        offset = self.data_base if data_offset is None else int(data_offset)
        if offset < 0:
            raise ValueError("data_offset must be non-negative")
        size = max(len(code), offset + len(data))
        out = bytearray(size)
        out[:len(code)] = code
        out[offset:offset + len(data)] = data
        return bytes(out)

    def segments(self) -> list[tuple[str, int, bytes]]:
        segs: list[tuple[str, int, bytes]] = []
        if self.text_words:
            segs.append(("text", self.text_base, self.to_bin()))
        if self.data:
            segs.append(("data", self.data_base, self.data))
        return segs

    def write_image(self, memory: bytearray | memoryview) -> None:
        """Load code at ``text_base`` and data at ``data_base``."""
        code = self.to_bin()
        if self.text_base + len(code) > len(memory):
            raise ValueError(
                f"memory too small for code ({self.text_base + len(code)} bytes)")
        memory[self.text_base:self.text_base + len(code)] = code
        if self.data:
            end = self.data_base + len(self.data)
            if end > len(memory):
                raise ValueError(f"memory too small for data ({end} bytes)")
            memory[self.data_base:end] = self.data

    def to_dict(self) -> dict[str, object]:
        return {
            "format": "aurora-asm",
            "version": 1,
            "filename": self.filename,
            "isa": self.isa_mode,
            "isa_version": f"0x{self.isa_version:08x}",
            "isa_features": f"0x{self.isa_features:08x}",
            "e_flags": self.e_flags,
            "kernel": self.kernel,
            "entry": self.entry,
            "text_base": self.text_base,
            "text_size": len(self.to_bin()),
            "text_words": [f"0x{word:016x}" for word in self.text_words],
            "data_base": self.data_base,
            "data_size": len(self.data),
            "data_hex": self.data.hex(),
            "labels": dict(sorted(self.labels.items())),
            "segments": [
                {"kind": kind, "addr": addr, "size": len(payload)}
                for kind, addr, payload in self.segments()
            ],
            "instructions": [rec.to_dict() for rec in self.records],
        }


@dataclass
class _Item:
    kind: str  # "layout", "instr", "bytes"
    seg: str
    addr: int
    line: SourceLine
    info: isa.OpInfo | None = None
    operands_text: str = ""
    pe: bool = False
    pi: bool = False
    pred: int = 0
    directive: str = ""
    args: list[str] = field(default_factory=list)
    payload: bytes = b""
    size: int = 0
    typ: int = 0
    sat: bool = False
    #: True for a 128-bit v2-L word; ``info`` is then an
    #: :class:`aurora_asm.isa.LongOpInfo`.
    long: bool = False
    #: Target in force at this source line (see :data:`ISA_MODES`).
    isa_mode: str = "auto"


_PRED_PREFIX_RE = re.compile(r"^@\s*(!?)\s*[Pp]([0-7])\s+")
_LABEL_RE = re.compile(r"^\s*([A-Za-z_.$][A-Za-z0-9_.$]*)\s*:")
_BRACKET_RE = re.compile(r"^\[(.*)\]$", re.S)


def _strip_labels(text: str) -> tuple[list[str], str]:
    labels: list[str] = []
    while True:
        m = _LABEL_RE.match(text)
        if not m:
            return labels, text
        labels.append(m.group(1))
        text = text[m.end():]


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


# ---------------------------------------------------------------------------
# Assembler
# ---------------------------------------------------------------------------


class _Assembler:
    def __init__(self, source: str, filename: str, data_base: int,
                 isa_mode: str = "auto"):
        if isa_mode not in ISA_MODES:
            raise ValueError(f"isa mode {isa_mode!r} is not one of {ISA_MODES}")
        self.source = source
        self.filename = filename
        self.data_base = data_base
        self.isa_mode = isa_mode
        self.saw_v2 = False
        self.symbols: dict[str, int] = {}       # labels + equates (pass 1 state)
        self.labels: dict[str, int] = {}
        self.equates: dict[str, int] = {}
        self.items: list[_Item] = []
        self.kernel: str | None = None
        self.entry: int = 0
        self._entry_set = False

    # -- pass 1 -----------------------------------------------------------
    def layout(self) -> None:
        self.text_pc = 0
        self.data_pc = self.data_base
        self.seg = "text"
        self.text_pc = 0

        for lineno, raw in enumerate(self.source.splitlines(), start=1):
            line = SourceLine(self.filename, lineno, raw.rstrip("\n"))
            text = _strip_comment(raw)
            labels, text = _strip_labels(text)
            for name in labels:
                self._define_label(name, line)

            body = text.strip()
            if not body:
                continue
            if body.startswith("."):
                self._directive(body, line)
            else:
                self._instruction_layout(body, line)

    def _current_pc(self) -> int:
        return self.text_pc if self.seg == "text" else self.data_pc

    def _set_pc(self, value: int) -> None:
        if self.seg == "text":
            self.text_pc = value
        else:
            self.data_pc = value

    def _define_label(self, name: str, line: SourceLine) -> None:
        if name in self.labels or name in self.equates:
            _fail(line, f"duplicate symbol {name!r}")
        addr = self._current_pc()
        self.labels[name] = addr
        self.symbols[name] = addr

    def _directive(self, body: str, line: SourceLine) -> None:
        parts = body.split(None, 1)
        directive = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if directive == ".isa":
            value = rest.lower()
            if value not in ISA_MODES:
                _fail(line, f".isa expects one of {', '.join(ISA_MODES)}, "
                            f"got {rest!r}")
            self.isa_mode = value
            return
        if directive == ".text":
            self.seg = "text"
            self.items.append(_Item("layout", "text", self.text_pc, line))
            return
        if directive == ".data":
            self.seg = "data"
            self.items.append(_Item("layout", "data", self.data_pc, line))
            return
        if directive == ".kernel":
            if not rest:
                _fail(line, ".kernel requires a name")
            name = rest.split()[0]
            if not re.fullmatch(r"[A-Za-z_.$][A-Za-z0-9_.$]*", name):
                _fail(line, f"invalid kernel name {name!r}")
            self.seg = "text"
            self.text_pc = _align_up(self.text_pc, 8)
            self.items.append(_Item("layout", "text", self.text_pc, line))
            self._define_label(name, line)
            if not self._entry_set:
                self.kernel = name
                self.entry = self.text_pc
                self._entry_set = True
            return
        if directive == ".org":
            if not rest:
                _fail(line, ".org requires an address")
            value = _eval_expr(rest, self.symbols, self._current_pc(), line)
            if value < 0:
                _fail(line, f".org address {value} is negative")
            if value < self._current_pc():
                _fail(line, ".org cannot move the location counter backwards")
            self._set_pc(value)
            self.items.append(_Item("layout", self.seg, value, line))
            return
        if directive == ".align":
            if not rest:
                _fail(line, ".align requires an alignment")
            value = _eval_expr(rest, self.symbols, self._current_pc(), line)
            if value <= 0 or value & (value - 1):
                _fail(line, f".align requires a positive power of two, got {value}")
            new_pc = _align_up(self._current_pc(), value)
            self._set_pc(new_pc)
            self.items.append(_Item("layout", self.seg, new_pc, line))
            return
        if directive == ".equ":
            if not rest:
                _fail(line, ".equ requires NAME, expression")
            m = re.fullmatch(r"([A-Za-z_.$][A-Za-z0-9_.$]*)\s*,\s*(.+)", rest)
            if not m:
                _fail(line, ".equ syntax is: .equ NAME, expression")
            name, expr = m.group(1), m.group(2)
            if name in self.labels or name in self.equates:
                _fail(line, f"duplicate symbol {name!r}")
            value = _eval_expr(expr, self.symbols, self._current_pc(), line)
            self.equates[name] = value
            self.symbols[name] = value
            return
        if directive in (".word", ".dword", ".qword", ".byte"):
            width = {".word": 4, ".dword": 8, ".qword": 16, ".byte": 1}[directive]
            if not rest:
                _fail(line, f"{directive} requires at least one value")
            try:
                args = _split_operands(rest)
            except ValueError as exc:
                _fail(line, str(exc))
            if not args:
                _fail(line, f"{directive} requires at least one value")
            size = width * len(args)
            addr = self._current_pc()
            self._set_pc(addr + size)
            self.items.append(_Item("bytes", self.seg, addr, line,
                                    directive=directive, args=args, size=size))
            return
        if directive in (".asciz", ".ascii", ".string"):
            if not rest:
                _fail(line, f"{directive} requires a quoted string")
            payload = _parse_string_literal(rest, line)
            if directive in (".asciz", ".string"):
                payload += b"\x00"
            addr = self._current_pc()
            self._set_pc(addr + len(payload))
            self.items.append(_Item("bytes", self.seg, addr, line,
                                    directive=directive, payload=payload,
                                    size=len(payload)))
            return
        _fail(line, f"unknown directive {directive!r}")

    def _instruction_layout(self, body: str, line: SourceLine) -> None:
        rest = body
        pe = pi = False
        pred = 0
        m = _PRED_PREFIX_RE.match(rest)
        if m:
            pi = bool(m.group(1))
            pred = int(m.group(2))
            pe = True
            rest = rest[m.end():].strip()
            if not rest:
                _fail(line, "missing instruction after predicate")
        elif rest.startswith("@"):
            _fail(line, f"malformed predicate prefix in {body!r}")

        parts = rest.split(None, 1)
        mnemonic = parts[0]
        operands_text = parts[1] if len(parts) > 1 else ""
        info, typ, sat = _resolve_mnemonic(mnemonic, line)
        long = isinstance(info, isa.LongOpInfo)
        if long:
            if self.isa_mode == "v1":
                _fail(line, f"{info.mnemonic} is an AISA v2-L instruction; "
                            f"assemble with --isa v2 (or add '.isa v2')")
            if self._current_pc() % 16:
                _fail(line, "v2-L instruction is not 16-byte aligned "
                            f"(address 0x{self._current_pc():x}); use .align 16")
            self.saw_v2 = True
        elif info.cls == isa.CLS_SYS:
            if self.isa_mode == "v1":
                _fail(line, f"{info.mnemonic} is an AISA v2 class-7 "
                            f"instruction; assemble with --isa v2 (or add "
                            f"'.isa v2')")
            self.saw_v2 = True
        elif info.v2_only:
            if self.isa_mode == "v1":
                _fail(line, f"{info.mnemonic} is an AISA v2 instruction "
                            f"(a reserved AISA v1 word); assemble with "
                            f"--isa v2 (or add '.isa v2')")
            self.saw_v2 = True
        if self._current_pc() % 8:
            _fail(line, "instruction is not 8-byte aligned "
                        f"(address 0x{self._current_pc():x}); use .align 8")

        # Immediate forms are defined for ALU/MISC-style rb operands and for
        # the class-7 64-bit AND/OR/XOR/shift ops 21..26.  Op 31's immediate
        # variants select through rc[4] (see _encode_operand).
        if (not long and info.allows_imm_form
                and info.cls not in (isa.CLS_ALU, isa.CLS_MISC)
                and not (info.cls == isa.CLS_SYS and 21 <= info.op <= 26)):
            _fail(line, f"{info.mnemonic} does not support an immediate form")

        addr = self._current_pc()
        size = 16 if long else 8
        self._set_pc(addr + size)
        self.items.append(_Item(
            "instr", self.seg, addr, line, info=info,
            operands_text=operands_text.strip(), pe=pe, pi=pi, pred=pred,
            size=size, typ=typ, sat=sat, long=long, isa_mode=self.isa_mode,
        ))

    # -- pass 2 -----------------------------------------------------------
    def emit(self) -> tuple[dict[int, int], dict[int, int], list[InstructionRecord]]:
        text_map: dict[int, int] = {}
        data_map: dict[int, int] = {}
        records: list[InstructionRecord] = []
        for item in self.items:
            if item.kind == "layout":
                continue
            if item.kind == "instr":
                assert item.info is not None
                target = text_map if item.seg == "text" else data_map
                if item.long:
                    linst = self._encode_long(item)
                    lo, hi = isa.encode_long(linst)
                    if item.addr % 16:
                        _fail(item.line,
                              "internal error: unaligned v2-L instruction")
                    self._emit(target, item.addr,
                               lo.to_bytes(8, "little") + hi.to_bytes(8, "little"),
                               item.line)
                    records.append(InstructionRecord(
                        addr=item.addr, word=lo, word_hi=hi,
                        source=item.line.text.strip(),
                        filename=item.line.filename, lineno=item.line.lineno))
                    continue
                inst = self._encode_instruction(
                    item, item.typ, item.sat, item.operands_text)
                word = isa.encode(inst)
                if item.addr % 8:
                    _fail(item.line, "internal error: unaligned instruction")
                payload = word.to_bytes(8, "little")
                self._emit(target, item.addr, payload, item.line)
                records.append(InstructionRecord(
                    addr=item.addr, word=word, source=item.line.text.strip(),
                    filename=item.line.filename, lineno=item.line.lineno))
            elif item.kind == "bytes":
                if item.payload:
                    payload = item.payload
                else:
                    payload = self._encode_data(item)
                target = text_map if item.seg == "text" else data_map
                self._emit(target, item.addr, payload, item.line)
        return text_map, data_map, records

    @staticmethod
    def _emit(target: dict[int, int], addr: int, payload: bytes,
              line: SourceLine) -> None:
        for offset, byte in enumerate(payload):
            a = addr + offset
            if a in target:
                _fail(line, f"overlapping output at address 0x{a:x}")
            target[a] = byte

    def _encode_data(self, item: _Item) -> bytes:
        width = {".byte": 1, ".word": 4, ".dword": 8,
                 ".qword": 16}[item.directive]
        out = bytearray()
        for arg in item.args:
            value = _eval_expr(arg, self.symbols, item.addr, item.line)
            if item.directive == ".byte":
                if not -128 <= value <= 255:
                    _fail(item.line, f".byte value {value} does not fit in 8 bits")
                out += (value & 0xFF).to_bytes(1, "little")
            else:
                if not -(1 << (width * 8 - 1)) <= value < (1 << (width * 8)):
                    _fail(item.line,
                          f"{item.directive} value {value} does not fit in "
                          f"{width * 8} bits")
                out += (value & ((1 << (width * 8)) - 1)).to_bytes(width, "little")
        return bytes(out)

    # -- instruction operand encoding ------------------------------------
    def _encode_instruction(self, item: _Item, typ: int, sat: bool,
                            operands_text: str) -> isa.Instruction:
        info = item.info
        assert info is not None
        line = item.line
        self._encoding_addr = item.addr
        inst = isa.Instruction(cls=info.cls, op=info.op, typ=typ, sat=sat)
        if info.fixed_rc is not None:
            inst = inst.replace(rc=info.fixed_rc)
        if item.pe:
            if not info.predicable:
                _fail(line, f"{info.mnemonic} is warp-convergent and cannot "
                            f"take an @P predicate")
            if info.uses_pred_field or info.writes_predicate:
                _fail(line, f"{info.mnemonic} cannot be predicated with @P")
            inst = inst.replace(pe=True, pi=item.pi, pred=item.pred)
        if info.fixed_rd is not None:
            inst = inst.replace(rd=info.fixed_rd)
        if info.fixed_imm18 is not None:
            inst = inst.replace(imm18=info.fixed_imm18)

        if operands_text:
            try:
                raw_operands = _split_operands(operands_text)
            except ValueError as exc:
                _fail(line, str(exc))
        else:
            raw_operands = []

        required = [opnd for opnd in info.operands if not opnd.optional]
        if len(raw_operands) < len(required):
            _fail(line, f"{info.mnemonic} expects at least {len(required)} "
                        f"operand(s), got {len(raw_operands)}")
        if len(raw_operands) > len(info.operands):
            _fail(line, f"{info.mnemonic} expects at most {len(info.operands)} "
                        f"operand(s), got {len(raw_operands)}")

        for opnd, text in zip(info.operands, raw_operands):
            inst = self._encode_operand(inst, info, opnd, text.strip(), line)

        # Immediate-form bit is set by _encode_operand; memory-pair alignment
        # rules that depend on typ are checked here.
        inst = self._check_memory_pairs(inst, info, line)
        # Scoped-memory class-7 forms carry scope/order in the v2-C fields that
        # are reserved for the numeric slice (docs/16-aisa-v2.md §7.3).
        if info.scope is not None:
            order = info.order if info.order is not None else 0
            inst = inst.replace(
                abs_a=bool(info.scope & 2), neg_a=bool(info.scope & 1),
                abs_b=bool(order & 2), neg_b=bool(order & 1))
        if info.mnemonic == "LOP3" and inst.imm18 > 0xFF:
            _fail(line, f"LOP3 LUT 0x{inst.imm18:x} does not fit in 8 bits")
        if info.mnemonic == "UEXP" and inst.imm18 > 0xFFFF:
            _fail(line, f"UEXP tag 0x{inst.imm18:x} does not fit in 16 bits")
        return inst

    def _encode_operand(self, inst: isa.Instruction, info: isa.OpInfo,
                        opnd: isa.Operand, text: str,
                        line: SourceLine) -> isa.Instruction:
        kind = opnd.kind
        role = opnd.role

        if kind in ("gpr", "gpr_pair"):
            pair = kind == "gpr_pair"
            neg = absv = False
            reg_text = text
            if opnd.absneg:
                neg, absv, reg_text = self._split_absneg(text, line)
                if (absv or neg) and role not in ("ra", "rb"):
                    _fail(line, "abs/neg is only available on the first two "
                                "FP sources")
            try:
                uni, idx = self._parse_reg_operand(reg_text, line)
            except AssemblyError:
                if info.cls == isa.CLS_FP:
                    _fail(line, "FP immediate forms are not supported in "
                                "AISA v1.0")
                raise
            self._check_pair(idx, pair, line, info.mnemonic)
            self._check_v1_reg(idx, line, info.mnemonic)
            if role == "rd" and uni:
                _fail(line, "uniform registers cannot be a destination here; "
                            "use MOV.U/S2UR")
            if role == "ra" and opnd.absneg:
                inst = inst.replace(abs_a=absv, neg_a=neg)
            elif role == "rb" and opnd.absneg:
                inst = inst.replace(abs_b=absv, neg_b=neg)
            return self._set_reg(inst, role, idx, uni)
        if kind in ("ur", "ur_pair"):
            try:
                idx = isa.parse_ur(text)
            except ValueError as exc:
                _fail(line, str(exc))
            self._check_pair(idx, kind == "ur_pair", line, info.mnemonic,
                             what="uniform register")
            return self._set_reg(inst, role, idx, True)
        if kind == "pred":
            try:
                return inst.replace(rd=isa.parse_pred(text))
            except ValueError as exc:
                _fail(line, str(exc))
        if kind in ("pred_src", "pred_sel"):
            if text.startswith("!"):
                _fail(line, "a predicate selector cannot be inverted")
            try:
                return inst.replace(pred=isa.parse_pred(text))
            except ValueError as exc:
                _fail(line, str(exc))
        if kind == "pred_branch":
            inverted = text.startswith("!")
            if inverted:
                text = text[1:].strip()
            try:
                pred = isa.parse_pred(text)
            except ValueError as exc:
                _fail(line, str(exc))
            return inst.replace(pe=True, pi=inverted, pred=pred)
        if kind in ("pair_or_imm", "scalar_or_imm", "pair_or_imm_rc"):
            # The class-7 64-bit ALU immediate forms accept either a register
            # operand or a signed 18-bit immediate.  pair_or_imm/scalar_or_imm
            # use the class-7 immediate-form opcode bit; pair_or_imm_rc uses
            # rc[4] because op 31 | 0x20 is the v2-L prefix.  Register-looking
            # tokens always take the register path so misaligned pairs fail
            # loudly instead of being parsed as symbols.
            if re.fullmatch(r"(?:[Rr]\d+|[Uu][Rr]\d+|[Pp]\d+)", text):
                uni, idx = self._parse_reg_operand(text, line)
                if kind in ("pair_or_imm", "pair_or_imm_rc"):
                    self._check_pair(idx, True, line, info.mnemonic)
                self._check_v1_reg(idx, line, info.mnemonic)
                if role == "rd" and uni:
                    _fail(line, "uniform registers cannot be a destination here")
                return self._set_reg(inst, role, idx, uni)
            value = _eval_expr(text, self.symbols, self._dot_for(inst), line)
            value = self._check_simm18(value, line)
            if kind == "pair_or_imm_rc":
                base_rc = info.fixed_rc if info.fixed_rc is not None else 0
                return inst.replace(imm18=value & isa.MASK18,
                                    rc=base_rc | 0x10,
                                    rb=0, rb_uni=False)
            return inst.replace(imm18=value & isa.MASK18, rb=0,
                                rb_uni=False,
                                op=inst.op | isa.OP_IMM_FORM)
        if kind == "gpr_or_imm":
            try:
                uni, idx = self._parse_reg_operand(text, line)
            except AssemblyError:
                if info.cls == isa.CLS_FP:
                    _fail(line, "FP immediate forms are not supported in AISA v1.0")
                value = _eval_expr(text, self.symbols, self._dot_for(inst), line)
                value = self._check_simm18(value, line)
                inst = inst.replace(imm18=value & isa.MASK18)
                return inst.replace(op=inst.op | isa.OP_IMM_FORM)
            if role == "rd" and uni:
                _fail(line, "uniform registers cannot be a destination here")
            self._check_v1_reg(idx, line, info.mnemonic)
            return self._set_reg(inst, role, idx, uni)
        if kind == "ur_or_imm":
            if re.fullmatch(r"[Uu][Rr]([0-9]|1[0-5])", text):
                return self._set_reg(inst, role, isa.parse_ur(text), True)
            if re.fullmatch(r"[Rr]([0-9]|[12][0-9]|3[01])", text):
                _fail(line, "expected a uniform register (UR0..UR15) or an "
                            "immediate")
            value = _eval_expr(text, self.symbols, self._dot_for(inst), line)
            value = self._check_simm18(value, line)
            inst = inst.replace(imm18=value & isa.MASK18)
            return inst.replace(op=inst.op | isa.OP_IMM_FORM)
        if kind == "imm_raw":
            value = _eval_expr(text, self.symbols, self._dot_for(inst), line)
            if not 0 <= value <= isa.MASK18:
                _fail(line, f"value {value} does not fit in the unsigned "
                            f"18-bit field [0, {isa.MASK18}]")
            return inst.replace(imm18=value)
        if kind == "sr":
            try:
                return inst.replace(imm18=isa.parse_special_register(text))
            except ValueError as exc:
                _fail(line, str(exc))
        if kind == "mem_g" or kind == "mem_s":
            uni, base, offset = self._parse_mem(text, line)
            pair = kind == "mem_g"
            self._check_pair(base, pair, line, info.mnemonic,
                             what="address base")
            self._check_v1_reg(base, line, info.mnemonic)
            return inst.replace(ra=base, ra_uni=uni,
                                imm18=self._check_simm18(offset, line) & isa.MASK18)
        if kind == "mem_g_atom" or kind == "mem_s_atom":
            uni, base, offset = self._parse_mem(text, line)
            pair = kind == "mem_g_atom"
            self._check_pair(base, pair, line, info.mnemonic,
                             what="address base")
            self._check_v1_reg(base, line, info.mnemonic)
            if offset != 0:
                _fail(line, "atomic instructions cannot encode an immediate "
                            "byte offset (imm18[2:0] is the atomic selector); "
                            "add the offset to the base register instead")
            return inst.replace(ra=base, ra_uni=uni)
        if kind == "mem_c":
            m = _BRACKET_RE.match(text)
            if not m:
                _fail(line, f"expected a constant-bank address [offset], got {text!r}")
            value = _eval_expr(m.group(1), self.symbols, self._dot_for(inst), line)
            if not 0 <= value < CONST_BANK_SIZE:
                _fail(line, f"constant offset {value} is outside the 64 KiB "
                            f"constant bank")
            return inst.replace(imm18=value)
        if kind == "cs2r":
            lowered = text.lower()
            if lowered in ("%zero", "$zero", "zero"):
                return inst.replace(imm18=0)
            if lowered in ("%clock", "$clock", "clock"):
                return inst.replace(imm18=1)
            value = _eval_expr(text, self.symbols, self._dot_for(inst), line)
            if not 0 <= value <= isa.MASK18:
                _fail(line, f"CS2R selector {value} does not fit in imm18")
            return inst.replace(imm18=value)
        if kind in ("label_rel", "label_abs"):
            target = _eval_expr(text, self.symbols, self._dot_for(inst), line)
            if target < 0:
                _fail(line, f"branch target {target} is negative")
            if target % 8:
                _fail(line, f"branch target 0x{target:x} is not 8-byte aligned")
            if kind == "label_abs":
                if target >= 0x100000:
                    _fail(line, f"jump target 0x{target:x} is outside the "
                                f"1 MiB absolute range")
                return inst.replace(imm18=target // 8)
            delta = (target - (self._dot_for(inst) + 8)) // 8
            if not isa.fits_signed(delta, 18):
                _fail(line, f"branch target 0x{target:x} is out of range "
                            f"(+/-1 MiB)")
            return inst.replace(imm18=delta & isa.MASK18)
        if kind == "exit_reg":
            uni, idx = self._parse_reg_operand(text, line)
            if uni:
                _fail(line, "EXIT exit-code operand must be a GPR")
            self._check_v1_reg(idx, line, info.mnemonic)
            return inst.replace(rd=idx)
        _fail(line, f"internal error: unsupported operand kind {kind!r}")

    # -- v2-L 128-bit instruction encoding --------------------------------
    def _encode_long(self, item: _Item) -> isa.LongInstruction:
        info = item.info
        assert isinstance(info, isa.LongOpInfo)
        line = item.line
        self._encoding_addr = item.addr
        inst = isa.LongInstruction(vcls=info.cls, vop=info.op, typ=item.typ)
        if info.scope is not None:
            inst = inst.replace(scope=info.scope, flags=info.flags or 0)
        if item.pe:
            if not info.predicable:
                _fail(line, f"{info.mnemonic} is warp-convergent and cannot "
                            f"take an @P predicate")
            inst = inst.replace(pe=True, pi=item.pi, pred=item.pred)

        if item.operands_text:
            try:
                raw_operands = _split_operands(item.operands_text)
            except ValueError as exc:
                _fail(line, str(exc))
        else:
            raw_operands = []
        required = [opnd for opnd in info.operands if not opnd.optional]
        if len(raw_operands) < len(required):
            _fail(line, f"{info.mnemonic} expects at least {len(required)} "
                        f"operand(s), got {len(raw_operands)}")
        if len(raw_operands) > len(info.operands):
            _fail(line, f"{info.mnemonic} expects at most {len(info.operands)} "
                        f"operand(s), got {len(raw_operands)}")
        for opnd, text in zip(info.operands, raw_operands):
            inst = self._encode_long_operand(
                inst, info, opnd, text.strip(), line)
        if item.isa_mode == "v1":
            _fail(line, f"{info.mnemonic} is an AISA v2-L instruction")
        return inst

    def _encode_long_operand(self, inst: isa.LongInstruction,
                             info: isa.LongOpInfo, opnd: isa.Operand,
                             text: str, line: SourceLine) -> isa.LongInstruction:
        kind = opnd.kind
        role = opnd.role
        if kind == "gpr8":
            try:
                idx = isa.parse_gpr8(text)
            except ValueError as exc:
                _fail(line, str(exc))
            return inst.replace(**{role: idx})
        if kind == "gpr8_pair":
            try:
                idx = isa.parse_gpr8(text)
            except ValueError as exc:
                _fail(line, str(exc))
            if idx & 1:
                _fail(line, f"{info.mnemonic} needs an even 64-bit base pair, "
                            f"got {isa.format_gpr(idx)}")
            if idx > 126:
                _fail(line, f"{info.mnemonic} base pair R{idx}:R{idx + 1} is "
                            f"out of range")
            return inst.replace(**{role: idx})
        if kind == "vreg":
            try:
                idx = isa.parse_vreg(text)
            except ValueError as exc:
                _fail(line, str(exc))
            return inst.replace(**{role: idx})
        if kind == "ur8":
            try:
                idx = isa.parse_ur8(text)
            except ValueError as exc:
                _fail(line, str(exc))
            return inst.replace(**{role: idx})
        if kind == "mem_g32":
            base, offset = self._parse_long_mem(text, line)
            return inst.replace(ra=base, imm32=offset)
        if kind == "imm32":
            value = _eval_expr(text, self.symbols, self._dot_for(None), line)
            # A raw 32-bit pattern is accepted as well, matching the v1
            # ``imm18`` convention (``MOV`` writes the low 32 bits).
            if not -(1 << 31) <= value <= isa.MASK32:
                _fail(line, f"immediate {value} does not fit in the 32-bit "
                            f"field [-2147483648, 4294967295]")
            return inst.replace(imm32=value)
        _fail(line, f"internal error: unsupported v2-L operand kind {kind!r}")

    def _parse_long_mem(self, text: str, line: SourceLine) -> tuple[int, int]:
        """Parse ``[Rbase+offset]`` for a v2-L 128-bit memory operand."""
        m = _BRACKET_RE.match(text.strip())
        if not m:
            _fail(line, f"expected a memory operand [base+offset], got {text!r}")
        inner = m.group(1).strip()
        reg_match = re.match(r"([Rr](?:12[0-7]|1[01][0-9]|[1-9][0-9]|[0-9]))", inner)
        if not reg_match:
            _fail(line, f"v2-L memory operand needs an R0..R63 base: {text!r}")
        reg_text = reg_match.group(1)
        rest = inner[reg_match.end():].strip()
        if rest and rest[0] not in "+-":
            _fail(line, f"expected '+' or '-' after the base register: {text!r}")
        offset = 0
        if rest:
            offset = _eval_expr(rest, self.symbols, self._dot_for(None), line)
        try:
            base = isa.parse_gpr8(reg_text)
        except ValueError as exc:
            _fail(line, str(exc))
        if base & 1:
            _fail(line, f"v2-L memory base must be an even 64-bit pair, got "
                        f"{isa.format_gpr(base)}")
        if base > 126:
            _fail(line, f"v2-L memory base pair R{base}:R{base + 1} is out of "
                        f"range")
        if not isa.fits_signed(offset, 32):
            _fail(line, f"memory offset {offset} is outside the signed 32-bit "
                        f"range [-2147483648, 2147483647]")
        return base, offset

    # -- operand helpers --------------------------------------------------
    def _dot_for(self, inst: isa.Instruction) -> int:
        # The address of the instruction being encoded is not stored on the
        # Instruction, so relative expressions use the current layout item.
        return self._encoding_addr

    def _parse_reg_operand(self, text: str, line: SourceLine) -> tuple[bool, int]:
        text = text.strip()
        if re.fullmatch(r"[Uu][Rr]([0-9]|1[0-5])", text):
            return True, isa.parse_ur(text)
        if re.fullmatch(r"[Rr](6[0-3]|[1-5][0-9]|[0-9])", text):
            return False, isa.parse_gpr(text)
        if text and (text[0].isdigit() or text[0] in "+-(") or "|" in text:
            _fail(line, f"expected a register, got {text!r}")
        try:
            kind, idx = isa.parse_register(text)
        except ValueError as exc:
            _fail(line, str(exc))
        if kind == "pred":
            _fail(line, f"expected a GPR/UR operand, got predicate {text!r}")
        if kind == "vreg":
            _fail(line, f"vector register {text!r} is only valid in a v2-L "
                        f"instruction")
        return kind == "ur", idx

    def _split_absneg(self, text: str, line: SourceLine) -> tuple[bool, bool, str]:
        neg = False
        absv = False
        text = text.strip()
        if text.startswith("-"):
            neg = True
            text = text[1:].strip()
        elif text.startswith("+"):
            text = text[1:].strip()
        if text.startswith("|"):
            if not text.endswith("|") or len(text) < 3:
                _fail(line, f"malformed absolute-value operand {text!r}")
            absv = True
            text = text[1:-1].strip()
        elif "|" in text:
            _fail(line, f"malformed absolute-value operand {text!r}")
        return neg, absv, text

    def _parse_mem(self, text: str, line: SourceLine) -> tuple[bool, int, int]:
        m = _BRACKET_RE.match(text.strip())
        if not m:
            _fail(line, f"expected a memory operand [base+offset], got {text!r}")
        inner = m.group(1).strip()
        reg_match = re.match(
            r"([Uu][Rr](?:1[0-5]|[0-9])|[Rr](?:6[0-3]|[1-5][0-9]|[0-9]))",
            inner)
        if not reg_match:
            _fail(line, f"memory operand needs a base register: {text!r}")
        reg_text = reg_match.group(1)
        rest = inner[reg_match.end():].strip()
        if rest:
            if rest[0] not in "+-":
                _fail(line, f"expected '+' or '-' after the base register: {text!r}")
        offset = 0
        if rest:
            offset = _eval_expr(rest, self.symbols, self._dot_for(None), line)
        if reg_text.upper().startswith("UR"):
            return True, isa.parse_ur(reg_text), offset
        return False, isa.parse_gpr(reg_text), offset

    @staticmethod
    def _set_reg(inst: isa.Instruction, role: str, idx: int,
                 uni: bool) -> isa.Instruction:
        changes: dict[str, object] = {role: idx}
        if role in ("rd", "ra", "rb"):
            changes[role + "_uni"] = uni
        return inst.replace(**changes)

    @staticmethod
    def _check_pair(idx: int, pair: bool, line: SourceLine,
                    mnemonic: str, what: str = "register") -> None:
        if pair and (idx & 1):
            _fail(line, f"{mnemonic} needs an aligned even {what} pair, "
                        f"got index {idx}")

    @staticmethod
    def _check_v1_reg(idx: int, line: SourceLine, mnemonic: str) -> None:
        if idx >= isa.MAX_GPR_V1:
            _fail(line, f"{mnemonic} is a 64-bit word with 5-bit register "
                        f"fields, so it addresses R0..R31 only; R32..R63 needs "
                        f"a v2-L instruction (--isa v2)")

    @staticmethod
    def _check_simm18(value: int, line: SourceLine) -> int:
        if not isa.fits_signed(value, 18):
            _fail(line, f"immediate {value} is outside the signed 18-bit "
                        f"range [-131072, 131071]")
        return value

    def _check_memory_pairs(self, inst: isa.Instruction, info: isa.OpInfo,
                            line: SourceLine) -> isa.Instruction:
        op = info.op
        scoped = info.cls == isa.CLS_SYS and info.scope is not None
        if info.cls != isa.CLS_MEM and not scoped:
            return inst
        if scoped:
            load_ops = (16,)          # LDG.<order>.<scope>
            store_ops = (17,)         # STG.<order>.<scope>
            atom_ops = (18, 19, 20)   # ATOM / RED / ATOMS
        else:
            load_ops = (0, 2, 4, 6, 16, 18)  # LDG/LD/LDS/LDC/LDL/LDS.64
            store_ops = (1, 3, 5, 17, 19)    # STG/ST/STS/STL/STS.64
            atom_ops = (10, 11, 12)          # RED/ATOM/ATOMS
        # 64-bit loads write a pair; 64-bit stores consume a pair.
        if inst.typ == isa.TYP_U64:
            if op in load_ops:
                if inst.rd & 1:
                    _fail(line, f"{info.mnemonic} with 64-bit width needs an "
                                f"even destination pair")
            if op in store_ops:
                if inst.rb & 1:
                    _fail(line, f"{info.mnemonic} with 64-bit width needs an "
                                f"even source pair")
            if op in atom_ops:
                if inst.rb & 1:
                    _fail(line, f"{info.mnemonic} with 64-bit width needs an "
                                f"even operand pair")
                if op in (11, 12, 18, 20) and inst.rd & 1:
                    _fail(line, f"{info.mnemonic} with 64-bit width needs an "
                                f"even destination pair")
                if (inst.imm18 & 7) == 7:
                    # CAS compare value pair
                    if inst.rc & 1:
                        _fail(line, f"{info.mnemonic} CAS needs an even compare pair")
        return inst


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


MAX_MASK_STACK_DEPTH = 8
"""AISA v2 mask-stack depth (docs/16-aisa-v2.md §4.1)."""


def _record_line(rec: InstructionRecord) -> SourceLine:
    return SourceLine(rec.filename, rec.lineno, rec.source)


def validate_divergence(records: Sequence[InstructionRecord],
                        text_size: int) -> None:
    """Statically validate the AISA v2 structured control flow.

    The checks are deliberately static and conservative; the emulator and the
    gem5 interpreter add the dynamic checks (a divergent branch without a
    region, a BSYNC reached out of order, mask-stack overflow/underflow,
    double arrival and an unbalanced region).  Here we reject:

    * a ``BSYNC`` with no matching ``BSSY`` (or a ``BSSY`` left open);
    * a ``BSSY`` whose reconvergence target is not exactly its ``BSYNC``;
    * a ``PBREAK`` outside a statically enclosing region;
    * more than 8 simultaneously open regions (static depth).

    Regions are matched by address order, so a region's ``BSYNC`` must follow
    its ``BSSY`` and inner regions must close before outer ones.
    """
    text_records = [rec for rec in records if rec.addr < text_size]
    if not text_records:
        return
    bsync_addrs: set[int] = set()
    for rec in text_records:
        inst = isa.decode(rec.word)
        if inst.cls == isa.CLS_CTRL and inst.op_base == 11:
            bsync_addrs.add(rec.addr)
    stack: list[tuple[int, int]] = []  # (bssy addr, reconvergence target)
    for rec in text_records:
        inst = isa.decode(rec.word)
        if inst.cls != isa.CLS_CTRL:
            continue
        op = inst.op_base
        line = _record_line(rec)
        if op == 10:  # BSSY
            target = rec.addr + 8 + inst.simm18 * 8
            if target & 7:
                _fail(line, f"BSSY reconvergence target 0x{target:x} is not "
                            f"8-byte aligned")
            if target <= rec.addr:
                _fail(line, f"BSSY reconvergence target 0x{target:x} must "
                            f"follow the BSSY at 0x{rec.addr:x}")
            if target not in bsync_addrs:
                _fail(line, f"BSSY target 0x{target:x} is not a BSYNC "
                            f"instruction in this program")
            if len(stack) >= MAX_MASK_STACK_DEPTH:
                _fail(line, f"mask-stack depth {MAX_MASK_STACK_DEPTH} exceeded "
                            f"(BSSY at 0x{rec.addr:x})")
            stack.append((rec.addr, target))
        elif op == 11:  # BSYNC
            if not stack:
                _fail(line, f"BSYNC at 0x{rec.addr:x} has no matching BSSY")
            bssy_addr, target = stack[-1]
            if target != rec.addr:
                _fail(line, f"BSYNC at 0x{rec.addr:x} does not close the "
                            f"innermost region opened by BSSY 0x{bssy_addr:x} "
                            f"(target 0x{target:x})")
            stack.pop()
        elif op == 16:  # PBREAK
            if not stack:
                _fail(line, f"PBREAK at 0x{rec.addr:x} is outside a "
                            f"BSSY/BSYNC region")
    if stack:
        bssy_addr, target = stack[-1]
        rec = next(r for r in text_records if r.addr == bssy_addr)
        _fail(_record_line(rec), f"BSSY at 0x{bssy_addr:x} has no matching "
                                 f"BSYNC (target 0x{target:x})")


def assemble(source: str, *, filename: str = "<string>",
             data_base: int = DEFAULT_DATA_BASE,
             check_divergence: bool = True,
             isa: str = "auto") -> AssembledProgram:
    """Assemble AISA source text into an :class:`AssembledProgram`."""
    if data_base < 0:
        raise ValueError("data_base must be non-negative")
    if isa not in ISA_MODES:
        raise ValueError(f"isa mode {isa!r} is not one of {ISA_MODES}")
    asm = _Assembler(source, filename, int(data_base), isa)
    asm.layout()
    text_map, data_map, records = asm.emit()

    text_size = (max(text_map) + 1) if text_map else 0
    text_size = _align_up(text_size, 8)
    if check_divergence:
        validate_divergence(records, text_size)
    text_bytes = bytearray(text_size)
    for addr, byte in text_map.items():
        text_bytes[addr] = byte
    text_words = [
        int.from_bytes(text_bytes[offset:offset + 8], "little")
        for offset in range(0, text_size, 8)
    ]

    if data_map:
        data_lo = min(data_map)
        data_hi = max(data_map) + 1
        data_bytes = bytearray(data_hi - data_lo)
        for addr, byte in data_map.items():
            data_bytes[addr - data_lo] = byte
    else:
        data_lo = data_base
        data_bytes = bytearray()

    text_lo, text_hi = 0, text_size
    if text_size and data_bytes:
        data_hi = data_lo + len(data_bytes)
        if text_lo < data_hi and data_lo < text_hi:
            raise AssemblyError(
                f"text segment [0x{text_lo:x},0x{text_hi:x}) overlaps data segment "
                f"[0x{data_lo:x},0x{data_hi:x})")

    return AssembledProgram(
        text_words=text_words,
        text_base=0,
        data=bytes(data_bytes),
        data_base=data_lo,
        labels=dict(sorted(asm.labels.items())),
        records=records,
        kernel=asm.kernel,
        entry=asm.entry,
        filename=filename,
        isa_mode=("v2" if asm.saw_v2 else
                  ("v1" if asm.isa_mode == "auto" else asm.isa_mode)),
    )


def assemble_file(path: str | Path, *,
                  data_base: int = DEFAULT_DATA_BASE,
                  check_divergence: bool = True,
                  isa: str = "auto") -> AssembledProgram:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    return assemble(text, filename=str(p), data_base=data_base,
                    check_divergence=check_divergence, isa=isa)


# ---------------------------------------------------------------------------
# Outputs / CLI
# ---------------------------------------------------------------------------


def _write_listing(program: AssembledProgram) -> str:
    lines = [
        f"; aurora-asm listing for {program.filename}",
        f"; text_base=0x{program.text_base:x} text_size=0x{len(program.to_bin()):x} "
        f"data_base=0x{program.data_base:x} data_size=0x{len(program.data):x}",
    ]
    if program.labels:
        lines.append("; labels:")
        for name, addr in sorted(program.labels.items(), key=lambda kv: kv[1]):
            lines.append(f";   0x{addr:08x}  {name}")
    lines.append("")
    for rec in program.records:
        if rec.word_hi is not None:
            lines.append(f"{rec.addr:08x}  {rec.word:016x} {rec.word_hi:016x}  "
                         f"{rec.source}")
        else:
            lines.append(f"{rec.addr:08x}  {rec.word:016x}  {rec.source}")
    return "\n".join(lines) + "\n"


def _parse_int(text: str) -> int:
    return int(text, 0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aurora_asm",
        description="Assemble AISA v1 source (Aurora GPU).")
    parser.add_argument("input", help="input .s file")
    parser.add_argument("-o", "--output", help="output 64-bit hex file "
                        "(one 16-hex-digit word per line)")
    parser.add_argument("--json", "--emit-json", dest="json_path",
                        help="emit JSON listing (labels, words, source lines)")
    parser.add_argument("--bin", dest="bin_path",
                        help="emit raw little-endian binary (8 bytes/instruction)")
    parser.add_argument("--image", dest="image_path",
                        help="emit flat little-endian byte image (code at 0, "
                             "data at its address or --image-data-offset)")
    parser.add_argument("--image-data-offset", type=_parse_int, default=None,
                        help="relocate data segment to this image offset "
                             "(default: its assembled address)")
    parser.add_argument("--listing", dest="listing_path",
                        help="emit human-readable listing")
    parser.add_argument("--elf-note", dest="elf_note_path",
                        help="emit the .note.aurora.isa ELF capability note")
    parser.add_argument("--capability", dest="capability_path",
                        help="emit an aurora-isa capability JSON file "
                             "(isa_version, isa_features, e_flags)")
    parser.add_argument("--data-base", type=_parse_int, default=DEFAULT_DATA_BASE,
                        help=f"initial .data address (default 0x{DEFAULT_DATA_BASE:x})")
    parser.add_argument("--no-check-divergence", action="store_true",
                        help="skip the static AISA v2 BSSY/BSYNC/PBREAK "
                             "structured-CFG validation")
    parser.add_argument("--isa", choices=ISA_MODES, default="v1",
                        help="source target: v1 (default) rejects AISA v2 "
                             "class-7 and v2-L instructions; v2 accepts them; "
                             "auto is the permissive library default")
    parser.add_argument("--quiet", action="store_true", help="suppress summary")
    args = parser.parse_args(argv)

    try:
        program = assemble_file(args.input, data_base=args.data_base,
                                check_divergence=not args.no_check_divergence,
                                isa=args.isa)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"error: cannot read {args.input}: {exc}", file=sys.stderr)
        return 2
    except AssemblyError as exc:
        print(str(exc), file=sys.stderr)
        if exc.line_info is not None:
            print(f"    {exc.line_info.text}", file=sys.stderr)
            caret = "    " + " " * max(0, 0)
            print(caret + "^", file=sys.stderr)
        return 2

    if not any([args.output, args.json_path, args.bin_path, args.image_path,
                args.listing_path, args.elf_note_path,
                args.capability_path]):
        args.output = str(Path(args.input).with_suffix(".hex"))

    try:
        if args.output:
            Path(args.output).write_text(program.to_hex(), encoding="ascii")
        if args.bin_path:
            Path(args.bin_path).write_bytes(program.to_bin())
        if args.image_path:
            Path(args.image_path).write_bytes(
                program.image(args.image_data_offset))
        if args.json_path:
            Path(args.json_path).write_text(
                json.dumps(program.to_dict(), indent=2) + "\n",
                encoding="utf-8")
        if args.listing_path:
            Path(args.listing_path).write_text(_write_listing(program),
                                               encoding="utf-8")
        if args.elf_note_path:
            Path(args.elf_note_path).write_bytes(program.elf_note())
        if args.capability_path:
            metadata = {
                "format": "aurora-isa",
                "version": 1,
                "filename": program.filename,
                "kernel": program.kernel,
                "entry": program.entry,
                **program.capability_descriptor(),
            }
            Path(args.capability_path).write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"error: cannot write output: {exc}", file=sys.stderr)
        return 2

    if not args.quiet:
        print(f"assembled {program.filename}: {len(program.text_words)} "
              f"instruction(s), {len(program.data)} data byte(s), "
              f"{len(program.labels)} label(s)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
