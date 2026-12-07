"""Load Metal directly or from literal Zig const initializers, without running Zig."""
from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

from .msl_source import mask_noncode


_ZIG_TOKEN = re.compile(
    r'(?P<space>\s+)|(?P<comment>//[^\r\n]*)'
    r'|(?P<multiline>\\\\[^\r\n]*)'
    r'|(?P<identifier>@"(?:[^"\\\r\n]|\\[^\r\n])*"|[A-Za-z_][A-Za-z_0-9]*)'
    r'|(?P<string>"(?:[^"\\\r\n]|\\[^\r\n])*")'
    r"|(?P<char>'(?:[^'\\\r\n]|\\[^\r\n])*')"
    r'|(?P<other>.)'
)
_KERNEL = re.compile(r'\b(?:kernel|__kernel)\s+void\b|\[\[\s*kernel\s*\]\]')
_ESCAPES = {'n': b'\n', 'r': b'\r', 't': b'\t', '\\': b'\\', '"': b'"', "'": b"'"}


def _quoted(token: str) -> bytes:
    """Decode Zig escapes as bytes; identifiers need not be valid UTF-8."""
    value = bytearray()
    i = 1
    while i < len(token) - 1:
        char = token[i]
        i += 1
        if char != '\\':
            value.extend(char.encode('utf-8'))
            continue
        escape = token[i]
        i += 1
        if escape in _ESCAPES:
            value.extend(_ESCAPES[escape])
        elif escape == 'x' and re.fullmatch(r'[0-9a-fA-F]{2}', token[i:i + 2]):
            value.append(int(token[i:i + 2], 16))
            i += 2
        elif escape == 'u':
            match = re.match(r'\{([0-9a-fA-F]+)\}', token[i:])
            if not match:
                raise ValueError('invalid Zig Unicode escape')
            digits = match[1].lstrip('0') or '0'
            if len(digits) > 6:
                raise ValueError('invalid Zig Unicode scalar')
            try:
                value.extend(chr(int(digits, 16)).encode('utf-8'))
            except (ValueError, UnicodeError) as exc:
                raise ValueError('invalid Zig Unicode scalar') from exc
            i += len(match[0])
        else:
            raise ValueError('unsupported or invalid Zig string escape: \\' + escape)
    return bytes(value)


def _declaration_start(tokens: list, index: int) -> bool:
    """Distinguish declarations from const qualifiers in pointer/slice types."""
    index -= 1
    if index >= 1 and tokens[index][0] == 'string' and tokens[index - 1][1] == 'extern':
        index -= 2
    while index >= 0 and tokens[index][1] in ('pub', 'export', 'extern', 'threadlocal', 'comptime'):
        index -= 1
    return index < 0 or tokens[index][1] in ('{', '}', ';', ',')


def _until(tokens: list, start: int, terminator: str) -> int | None:
    """Find a top-level delimiter without confusing nested type/attribute expressions."""
    closing = {'(': ')', '[': ']', '{': '}'}
    stack = []
    for index in range(start, len(tokens)):
        text = tokens[index][1]
        if not stack:
            if text == terminator:
                return index
            if text == ';' or text in (')', ']', '}'):
                return None
        if text in closing:
            stack.append(closing[text])
        elif text in (')', ']', '}'):
            if not stack or stack.pop() != text:
                return None
    return None


def _bindings(source: str) -> list:
    tokens = [(m.lastgroup, m[0]) for m in _ZIG_TOKEN.finditer(source, int(source.startswith('\ufeff')))
              if m.lastgroup not in ('space', 'comment')]
    bindings = []
    for i, (_, text) in enumerate(tokens):
        if (text != 'const' or i + 2 >= len(tokens) or tokens[i + 1][0] != 'identifier'
                or not _declaration_start(tokens, i)):
            continue
        name = tokens[i + 1][1]
        name = _quoted(name[1:]) if name.startswith('@"') else name.encode('utf-8')
        # Unsupported declarations still count when a name must be unique.
        # In particular, destructuring and extern declarations need no literal.
        bindings.append((name, []))
        j = i + 2
        if tokens[j][1] == ':':
            j = _until(tokens, j + 1, '=')
        else:
            while j < len(tokens) and tokens[j][1] in ('align', 'addrspace', 'linksection'):
                if j + 1 >= len(tokens) or tokens[j + 1][1] != '(':
                    j = None
                    break
                end = _until(tokens, j + 2, ')')
                if end is None:
                    j = None
                    break
                j = end + 1
        if j is None or j >= len(tokens) or tokens[j][1] != '=':
            continue
        end = _until(tokens, j + 1, ';')
        if end is not None:
            bindings[-1] = (name, tokens[j + 1:end])
        # Keep scanning inside types, attributes and initializers: nested consts
        # participate in selection and duplicate-name ambiguity too.
    return bindings


def _literal(expression: list) -> tuple[str, bool]:
    if expression and all(kind == 'multiline' for kind, _ in expression):
        # The newline separates lines; a final empty \\ line supplies a final newline.
        return '\n'.join(text[2:] for _, text in expression), False
    if len(expression) == 1 and expression[0][0] == 'string':
        return _quoted(expression[0][1]).decode('utf-8'), False
    if (len(expression) in (5, 6)
            and [text for _, text in expression[:3]] == ['@', 'embedFile', '(']
            and expression[3][0] == 'string' and expression[-1][1] == ')'
            and (len(expression) == 5 or expression[4][1] == ',')):
        return os.fsdecode(_quoted(expression[3][1])), True
    raise ValueError('Zig source must be a literal string or @embedFile("path"); expressions are not evaluated')


def _looks_like_metal(expression: list) -> bool:
    try:
        value, embedded = _literal(expression)
    except ValueError:
        return False
    return Path(value).suffix == '.metal' if embedded else bool(_KERNEL.search(mask_noncode(value)))


def load_metal_source(path: Any, *, zig_symbol: str | None = None,
                      files: dict[str, bytes] | None = None) -> str:
    """Return MSL; optionally retain/reuse exact source and embed-file snapshots.

    Zig selection is a const name, unique across the file (not a Zig expression).
    Automatic selection requires one literal containing a kernel declaration or
    one literal @embedFile path ending in .metal. The supplied filename determines
    the source language, even for symlinks. Dependencies resolve relative to the
    canonical Zig target's directory, never the process cwd. No imports or comptime
    code execute.
    """
    path = Path(path)
    is_zig = path.suffix == '.zig'
    path = path.resolve()
    if zig_symbol is not None and (not isinstance(zig_symbol, str) or not zig_symbol):
        raise ValueError('zig_symbol must be a nonempty const name')
    if zig_symbol is not None and not is_zig:
        raise ValueError('zig_symbol requires a .zig source file')

    def snapshot(file: Path) -> str:
        key = str(file)
        if files is None:
            return file.read_bytes().decode('utf-8')
        if key not in files:
            files[key] = file.read_bytes()
        return files[key].decode('utf-8')

    source = snapshot(path)
    if not is_zig:
        return source
    bindings = _bindings(source)
    selected_name = zig_symbol.encode('utf-8') if zig_symbol is not None else None
    matches = [(name, expr) for name, expr in bindings
               if name == selected_name] if selected_name is not None else [
                   (name, expr) for name, expr in bindings if _looks_like_metal(expr)]
    if not matches:
        raise ValueError('no matching Zig Metal source const in %s%s' %
                         (path, ': ' + zig_symbol if zig_symbol is not None else '; specify zig_symbol / --zig-symbol'))
    if len(matches) != 1:
        raise ValueError('ambiguous Zig Metal source consts: %s; specify a unique zig_symbol / --zig-symbol' %
                         ', '.join(name.decode('utf-8', errors='backslashreplace') for name, _ in matches))
    value, embedded = _literal(matches[0][1])
    if embedded:
        if not value or '\0' in value:
            raise ValueError('@embedFile requires a nonempty file path without NUL bytes')
        return snapshot((path.parent / value).resolve())
    return value
