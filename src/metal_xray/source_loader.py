"""Load Metal directly, from literal Zig const initializers, or from C++/MLX const string headers."""
from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

from .msl_source import mask_noncode

_CPP_HOST_SUFFIXES = frozenset({'.c', '.m', '.h', '.hh', '.hpp', '.hxx', '.cpp', '.cc', '.cxx', '.mm'})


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


def _mask_preprocessor_lines(source: str) -> str:
    """Blank preprocessor directives (including backslash-continued lines) while preserving line structure."""
    lines = source.splitlines(keepends=True)
    out: list[str] = []
    in_pp = False
    for ln in lines:
        stripped = ln.lstrip(' \t\f\v')
        if in_pp or stripped.startswith('#'):
            core = ln.rstrip('\r\n')
            in_pp = core.endswith('\\')
            eol = ln[len(core):]
            out.append((' ' * len(core)) + eol)
        else:
            out.append(ln)
    return ''.join(out)


def _decode_c_string(token: str) -> str:
    q = token.find('"')
    prefix = token[:q]
    if prefix not in ('', 'u8'):
        raise ValueError('wide C/C++ string literals (%s) are unsupported for Metal source' % prefix)
    raw = token[q + 1:-1]
    out = bytearray()
    i = 0
    simple = {'n': b'\n', 'r': b'\r', 't': b'\t', '\\': b'\\', '"': b'"', "'": b"'", 'a': b'\a', 'b': b'\b', 'f': b'\f', 'v': b'\v', '?': b'?'}
    while i < len(raw):
        ch = raw[i]
        i += 1
        if ch != '\\':
            out.extend(ch.encode('utf-8'))
            continue
        if i >= len(raw):
            raise ValueError('unterminated C++ string escape')
        esc = raw[i]
        i += 1
        if esc == '\n':
            continue
        if esc == '\r':
            if i < len(raw) and raw[i] == '\n':
                i += 1
            continue
        if esc in simple:
            out.extend(simple[esc])
        elif '0' <= esc <= '7':
            oct_digits = esc
            for _ in range(2):
                if i < len(raw) and '0' <= raw[i] <= '7':
                    oct_digits += raw[i]
                    i += 1
                else:
                    break
            val = int(oct_digits, 8)
            if val > 0xFF:
                raise ValueError('octal C++ string escape out of byte range')
            out.append(val)
        elif esc == 'x':
            m = re.match(r'[0-9a-fA-F]+', raw[i:])
            if not m:
                raise ValueError('invalid C++ hex string escape')
            val = int(m[0], 16)
            if val > 0xFF:
                raise ValueError('hex C++ string escape out of byte range')
            out.append(val)
            i += len(m[0])
        elif esc in ('u', 'U'):
            width = 4 if esc == 'u' else 8
            hex_part = raw[i:i + width]
            if len(hex_part) != width or not re.fullmatch(r'[0-9a-fA-F]+', hex_part):
                raise ValueError('invalid C++ universal character escape')
            cp = int(hex_part, 16)
            try:
                out.extend(chr(cp).encode('utf-8'))
            except (ValueError, UnicodeError) as exc:
                raise ValueError('invalid C++ Unicode scalar') from exc
            i += width
        else:
            raise ValueError('unsupported C++ string escape: \\' + esc)
    return out.decode('utf-8')


def _cpp_tokens(source: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = int(source.startswith('\ufeff'))
    n = len(source)
    pp_num_re = re.compile(r'(?:[0-9]|\.[0-9])(?:[a-zA-Z_0-9.]|\'[a-zA-Z_0-9]|(?<=[eEpP])[+-])*')
    raw_re = re.compile(r'(u8|[uUL])?R"([^\s()\\]{0,16})\(')
    str_re = re.compile(r'(u8|[uUL])?"')
    chr_re = re.compile(r"(u8|[uUL])?'")
    ident_re = re.compile(r'[A-Za-z_][A-Za-z_0-9]*')
    at_line_start = True
    while i < n:
        ch = source[i]
        if ch in '\r\n':
            at_line_start = True
            i += 1
            continue
        if ch in ' \t\f\v':
            i += 1
            continue
        if source.startswith('//', i):
            nl = source.find('\n', i + 2)
            i = n if nl < 0 else nl + 1
            at_line_start = True
            continue
        if source.startswith('/*', i):
            close = source.find('*/', i + 2)
            if close < 0:
                raise ValueError('unterminated C++ block comment')
            if '\n' in source[i + 2:close] or '\r' in source[i + 2:close]:
                at_line_start = True
            i = close + 2
            continue
        if ch == '#' and at_line_start:
            while i < n:
                nl = source.find('\n', i)
                if nl < 0:
                    i = n
                    break
                line_end = nl - 1 if nl > i and source[nl - 1] == '\r' else nl
                if line_end > i and source[line_end - 1] == '\\':
                    i = nl + 1
                    continue
                i = nl + 1
                break
            at_line_start = True
            continue
        at_line_start = False
        m_num = pp_num_re.match(source, i)
        if m_num:
            tokens.append(('number', m_num.group(0)))
            i = m_num.end()
            continue
        m_raw = raw_re.match(source, i)
        if m_raw:
            prefix = m_raw.group(1) or ''
            term = ')' + m_raw.group(2) + '"'
            close = source.find(term, m_raw.end())
            if close < 0:
                raise ValueError('unterminated C++ raw string literal')
            if prefix not in ('', 'u8'):
                tokens.append(('wide_string', ''))
            else:
                tokens.append(('raw_string', source[m_raw.end():close]))
            i = close + len(term)
            continue
        m_str = str_re.match(source, i)
        if m_str:
            j = m_str.end()
            while j < n:
                c = source[j]
                j += 1
                if c in '\r\n':
                    raise ValueError('unterminated C++ string literal')
                if c == '\\':
                    if j < n and source[j] == '\r' and j + 1 < n and source[j + 1] == '\n':
                        j += 2
                    else:
                        j = min(j + 1, n)
                elif c == '"':
                    break
            else:
                raise ValueError('unterminated C++ string literal')
            prefix = m_str.group(1) or ''
            if prefix not in ('', 'u8'):
                tokens.append(('wide_string', ''))
            else:
                tokens.append(('string', _decode_c_string(source[i:j])))
            i = j
            continue
        m_chr = chr_re.match(source, i)
        if m_chr:
            j = m_chr.end()
            while j < n:
                c = source[j]
                j += 1
                if c in '\r\n':
                    raise ValueError('unterminated C++ character literal')
                if c == '\\':
                    j = min(j + 1, n)
                elif c == "'":
                    break
            else:
                raise ValueError('unterminated C++ character literal')
            tokens.append(('char', source[i:j]))
            i = j
            continue
        m_id = ident_re.match(source, i)
        if m_id:
            tokens.append(('identifier', m_id.group(0)))
            i = m_id.end()
            continue
        tokens.append(('other', ch))
        i += 1
    return tokens


def _strip_cpp_declarator_trailers(lhs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Strip trailing `[N]` / `[]` array dimensions and `[[...]]` attributes from a declarator."""
    out = list(lhs)
    while len(out) >= 2 and out[-1] == ('other', ']'):
        depth = 0
        idx = len(out) - 1
        while idx >= 0:
            if out[idx] == ('other', ']'):
                depth += 1
            elif out[idx] == ('other', '['):
                depth -= 1
                if depth == 0:
                    break
            idx -= 1
        if idx <= 0:
            break
        out = out[:idx]
    return out


def _is_cpp_scope_brace(stmt_tokens: list[tuple[str, str]]) -> bool:
    """Distinguish namespace/type/extern/function bodies `{` from variable brace-initializers."""
    if not stmt_tokens:
        return True
    if any(k == 'other' and w == '=' for k, w in stmt_tokens):
        return False
    words = [w for k, w in stmt_tokens if k == 'identifier']
    if any(w in ('namespace', 'class', 'struct', 'union', 'enum') for w in words):
        return True
    if words and words[0] == 'extern' and len(stmt_tokens) >= 2 and stmt_tokens[1][0] == 'string':
        return True
    # Function definition: has a top-level `(...)` parameter list before `{` (possibly followed by const/noexcept/->...).
    pdepth = 0
    saw_top_parens = False
    for k, w in stmt_tokens:
        if k == 'other' and w == '(':
            pdepth += 1
        elif k == 'other' and w == ')':
            if pdepth == 1:
                saw_top_parens = True
            pdepth = max(0, pdepth - 1)
    if saw_top_parens:
        return True
    return not ('const' in words or 'constexpr' in words)


def _parse_cpp_const_statement(stmt_tokens: list[tuple[str, str]]) -> tuple[str, list[tuple[str, str]]] | None:
    # Examine only top-level tokens (outside parentheses/brackets/braces) for `const`/`constexpr` and `=`.
    pdepth = bdepth = cdepth = 0
    top_words: set[str] = set()
    eq_idx: int | None = None
    first_top_lbrace: int | None = None
    first_top_lparen: int | None = None
    last_top_rparen: int | None = None
    for idx, (k, w) in enumerate(stmt_tokens):
        if pdepth == 0 and bdepth == 0 and cdepth == 0:
            if k == 'identifier':
                top_words.add(w)
            elif k == 'other' and w == '=' and eq_idx is None:
                eq_idx = idx
            elif k == 'other' and w == '{' and first_top_lbrace is None:
                first_top_lbrace = idx
            elif k == 'other' and w == '(' and first_top_lparen is None:
                first_top_lparen = idx
        if k == 'other':
            if w == '(':
                pdepth += 1
            elif w == ')':
                pdepth = max(0, pdepth - 1)
                if pdepth == 0 and bdepth == 0 and cdepth == 0:
                    last_top_rparen = idx
            elif w == '[':
                bdepth += 1
            elif w == ']':
                bdepth = max(0, bdepth - 1)
            elif w == '{':
                cdepth += 1
            elif w == '}':
                cdepth = max(0, cdepth - 1)

    if not (top_words & {'const', 'constexpr'}):
        return None
    if any(w in ('typedef', 'using') for w in top_words):
        return None

    # Case 1: Copy-initialization `const ... name[...] [[attr]] = expr`
    if eq_idx is not None:
        lhs = _strip_cpp_declarator_trailers(stmt_tokens[:eq_idx])
        rhs = stmt_tokens[eq_idx + 1:]
        if not lhs or lhs[-1][0] != 'identifier':
            return None
        if len(rhs) >= 2 and rhs[0] == ('other', '{') and rhs[-1] == ('other', '}'):
            rhs = rhs[1:-1]
        return lhs[-1][1], rhs

    # Case 2: Direct brace-initialization `constexpr std::string_view name{expr}`
    if first_top_lbrace is not None and stmt_tokens[-1] == ('other', '}'):
        lhs = _strip_cpp_declarator_trailers(stmt_tokens[:first_top_lbrace])
        if lhs and lhs[-1][0] == 'identifier':
            return lhs[-1][1], stmt_tokens[first_top_lbrace + 1:-1]

    # Case 3: Direct paren-initialization `constexpr std::string_view name(expr)` vs function prototype
    if first_top_lparen is not None and last_top_rparen == len(stmt_tokens) - 1:
        lhs = _strip_cpp_declarator_trailers(stmt_tokens[:first_top_lparen])
        inner = stmt_tokens[first_top_lparen + 1:last_top_rparen]
        if lhs and lhs[-1][0] == 'identifier' and inner and all(k in ('raw_string', 'string', 'wide_string') for k, _ in inner):
            return lhs[-1][1], inner
        return None

    # Case 4: Uninitialized `extern const char* const name` (participates in duplicate-name ambiguity)
    if first_top_lparen is None and first_top_lbrace is None:
        lhs = _strip_cpp_declarator_trailers(stmt_tokens)
        if lhs and lhs[-1][0] == 'identifier' and lhs[-1][1] not in ('const', 'constexpr'):
            return lhs[-1][1], []
    return None


def _cpp_bindings(source: str) -> list[tuple[str, list[tuple[str, str]]]]:
    tokens = _cpp_tokens(source)
    bindings: list[tuple[str, list[tuple[str, str]]]] = []
    stmt_start = 0
    paren_depth = 0
    init_brace_depth = 0
    i = 0
    while i < len(tokens):
        kind, text = tokens[i]
        if kind == 'other':
            if text in ('(', '['):
                paren_depth += 1
            elif text in (')', ']'):
                paren_depth = max(0, paren_depth - 1)
            elif text == '{':
                if paren_depth == 0 and init_brace_depth == 0 and _is_cpp_scope_brace(tokens[stmt_start:i]):
                    stmt_start = i + 1
                else:
                    init_brace_depth += 1
            elif text == '}':
                if init_brace_depth > 0:
                    init_brace_depth -= 1
                elif paren_depth == 0:
                    stmt_start = i + 1
            elif text == ';' and paren_depth == 0 and init_brace_depth == 0:
                parsed = _parse_cpp_const_statement(tokens[stmt_start:i])
                if parsed is not None:
                    bindings.append(parsed)
                stmt_start = i + 1
        i += 1
    return bindings


def _cpp_literal(expr: list[tuple[str, str]]) -> str:
    if any(k == 'wide_string' for k, _ in expr):
        raise ValueError('wide C/C++ string literals are unsupported for Metal source')
    if not expr or not all(k in ('raw_string', 'string') for k, _ in expr):
        raise ValueError('C++ Metal source must be a string or raw-string literal; expressions are not evaluated')
    return ''.join(val for _, val in expr)


def _cpp_looks_like_metal(expr: list[tuple[str, str]]) -> bool:
    try:
        val = _cpp_literal(expr)
    except ValueError:
        return False
    return bool(_KERNEL.search(mask_noncode(val)))


def load_metal_source(path: Any, *, zig_symbol: str | None = None,
                      cpp_symbol: str | None = None,
                      files: dict[str, bytes] | None = None) -> str:
    """Return MSL directly, from literal Zig const initializers, or from C++/MLX headers.

    Zig/C++ selection is a const/constexpr name, unique across the file (not an
    expression). Automatic selection requires one literal containing a kernel
    declaration (or one Zig @embedFile ending in .metal); raw Metal .h headers
    with top-level kernel declarations load directly unless cpp_symbol is set.
    """
    path = Path(path)
    suffix = path.suffix
    is_zig = suffix == '.zig'
    is_cpp_host = suffix in _CPP_HOST_SUFFIXES
    path = path.resolve()
    if zig_symbol is not None and cpp_symbol is not None:
        raise ValueError('cannot combine zig_symbol and cpp_symbol')
    if zig_symbol is not None and (not isinstance(zig_symbol, str) or not zig_symbol):
        raise ValueError('zig_symbol must be a nonempty const name')
    if zig_symbol is not None and not is_zig:
        raise ValueError('zig_symbol requires a .zig source file')
    if cpp_symbol is not None and (not isinstance(cpp_symbol, str) or not cpp_symbol):
        raise ValueError('cpp_symbol must be a nonempty const/constexpr name')
    if cpp_symbol is not None and not is_cpp_host:
        raise ValueError('cpp_symbol requires a C/C++/Objective-C++ source or header file')

    def snapshot(file: Path) -> str:
        key = str(file)
        if files is None:
            return file.read_bytes().decode('utf-8')
        if key not in files:
            files[key] = file.read_bytes()
        return files[key].decode('utf-8')

    source = snapshot(path)
    if is_cpp_host:
        has_top_kernel = bool(_KERNEL.search(_mask_preprocessor_lines(mask_noncode(source))))
        cpp_binds = _cpp_bindings(source)
        embedded_metal = [(name, expr) for name, expr in cpp_binds if _cpp_looks_like_metal(expr)]
        if cpp_symbol is None and has_top_kernel:
            if embedded_metal:
                raise ValueError('ambiguous top-level Metal kernel and embedded C++ Metal source constant in %s; specify cpp_symbol / --cpp-symbol' % path)
            return source
        matches_cpp = (
            [(name, expr) for name, expr in cpp_binds if name == cpp_symbol]
            if cpp_symbol is not None
            else embedded_metal
        )
        if not matches_cpp:
            raise ValueError(
                'no matching C++ Metal source constant in %s%s'
                % (path, ': ' + cpp_symbol if cpp_symbol is not None else '; specify cpp_symbol / --cpp-symbol')
            )
        if len(matches_cpp) != 1:
            raise ValueError(
                'ambiguous C++ Metal source constants: %s; specify a unique cpp_symbol / --cpp-symbol'
                % ', '.join(name for name, _ in matches_cpp)
            )
        return _cpp_literal(matches_cpp[0][1])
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
