"""Offset-preserving lexical masks for Metal/C++ source inspection.

Callers perform translation-phase trigraph replacement and line splicing when
needed. Raw literals, quoted escapes and comments are consumed as whole tokens.
"""
from __future__ import annotations

import re


_TOKEN = re.compile(
    r'(?P<number>(?:[0-9]|\.[0-9])(?:[a-zA-Z_0-9.]|\'[a-zA-Z_0-9]|(?<=[eEpP])[+-])*)'
    r'|(?<!\w)(?:u8|[uUL])?R"(?P<delimiter>[^\s()\\]{0,16})\('
    r'|(?:u8|[uUL])?[\"\']|//|/\*'
)
_NEWLINE = re.compile(r"[\r\n]")


def _mask(source: str, literals: bool) -> str:
    pieces = []
    copied = position = 0
    while match := _TOKEN.search(source, position):
        start, end = match.span()
        token = match.group()
        if match.group("number") is not None:
            position = end
            continue
        comment = token in ("//", "/*")
        if token == "//":
            newline = _NEWLINE.search(source, end)
            end = newline.start() if newline else len(source)
        elif token == "/*":
            close = source.find("*/", end)
            end = close + 2 if close >= 0 else len(source)
        elif match.group("delimiter") is not None:
            terminator = ")" + match.group("delimiter") + '"'
            close = source.find(terminator, end)
            end = close + len(terminator) if close >= 0 else len(source)
        else:
            quote = token[-1]
            while end < len(source):
                char = source[end]
                end += 1
                if char == "\\":
                    end = min(end + 1, len(source))
                elif char == quote:
                    break
        if comment or literals:
            pieces.append(source[copied:start])
            pieces.append(re.sub(r"[^\r\n]", " ", source[start:end]))
            copied = end
        position = end
    if not pieces:
        return source
    pieces.append(source[copied:])
    return "".join(pieces)


def mask_comments(source: str) -> str:
    """Blank comments with spaces, preserving literals, offsets and newlines."""
    return _mask(source, False)


def mask_noncode(source: str) -> str:
    """Blank comments and string/character/raw literals, preserving offsets."""
    return _mask(source, True)
