"""Load Metal directly or from literal Zig const initializers, without running Zig."""
from __future__ import annotations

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


def _quoted(token: str) -> str:
    """Decode Zig byte/unicode escapes, not Python or JSON escape semantics."""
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
            match = re.match(r'\{([0-9a-fA-F]{1,6})\}', token[i:])
            if not match:
                raise ValueError('invalid Zig Unicode escape')
            try:
                value.extend(chr(int(match[1], 16)).encode('utf-8'))
            except (ValueError, UnicodeError) as exc:
                raise ValueError('invalid Zig Unicode scalar') from exc
            i += len(match[0])
        else:
            raise ValueError('unsupported or invalid Zig string escape: \\' + escape)
    return value.decode('utf-8')


def _bindings(source: str) -> list:
    tokens = [(m.lastgroup, m[0]) for m in _ZIG_TOKEN.finditer(source)
              if m.lastgroup not in ('space', 'comment')]
    bindings = []
    type_end = 0
    for i, (_, text) in enumerate(tokens):
        if i < type_end or text != 'const' or i + 2 >= len(tokens) or tokens[i + 1][0] != 'identifier':
            continue
        name = tokens[i + 1][1]
        name = _quoted(name[1:]) if name.startswith('@"') else name
        j = i + 2
        if tokens[j][1] == ':':
            j += 1
            while j < len(tokens) and tokens[j][1] not in ('=', ';', '{', '}'):
                j += 1
        if j >= len(tokens) or tokens[j][1] != '=':
            continue
        start = j + 1
        type_end = start
        j = start
        depth = 0
        while j < len(tokens):
            text = tokens[j][1]
            if text == ';' and depth == 0:
                bindings.append((name, tokens[start:j]))
                break
            if text in ('(', '[', '{'):
                depth += 1
            elif text in (')', ']', '}'):
                depth -= 1
                if depth < 0:
                    break
            j += 1
    return bindings


def _literal(expression: list) -> tuple[str, bool]:
    if expression and all(kind == 'multiline' for kind, _ in expression):
        # The newline separates lines; a final empty \\ line supplies a final newline.
        return '\n'.join(text[2:] for _, text in expression), False
    if len(expression) == 1 and expression[0][0] == 'string':
        return _quoted(expression[0][1]), False
    if (len(expression) == 5 and [text for _, text in expression[:3]] == ['@', 'embedFile', '(']
            and expression[3][0] == 'string' and expression[4][1] == ')'):
        return _quoted(expression[3][1]), True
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
    one literal @embedFile path ending in .metal. Dependencies resolve relative
    to the Zig file, never the process cwd. No imports or comptime code execute.
    """
    path = Path(path).resolve()
    if zig_symbol is not None and (not isinstance(zig_symbol, str) or not zig_symbol):
        raise ValueError('zig_symbol must be a nonempty const name')
    if zig_symbol is not None and path.suffix != '.zig':
        raise ValueError('zig_symbol requires a .zig source file')

    def snapshot(file: Path) -> str:
        key = str(file)
        if files is None:
            return file.read_bytes().decode('utf-8')
        if key not in files:
            files[key] = file.read_bytes()
        return files[key].decode('utf-8')

    source = snapshot(path)
    if path.suffix != '.zig':
        return source
    bindings = _bindings(source)
    matches = [(name, expr) for name, expr in bindings
               if name == zig_symbol] if zig_symbol is not None else [
                   (name, expr) for name, expr in bindings if _looks_like_metal(expr)]
    if not matches:
        raise ValueError('no matching Zig Metal source const in %s%s' %
                         (path, ': ' + zig_symbol if zig_symbol is not None else '; specify zig_symbol / --zig-symbol'))
    if len(matches) != 1:
        raise ValueError('ambiguous Zig Metal source consts: %s; specify a unique zig_symbol / --zig-symbol' %
                         ', '.join(name for name, _ in matches))
    value, embedded = _literal(matches[0][1])
    if embedded:
        if not value or '\0' in value:
            raise ValueError('@embedFile requires a nonempty file path without NUL bytes')
        return snapshot((path.parent / value).resolve())
    return value
