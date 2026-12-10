"""Strict complete-function proposals; compilation and correctness remain separate gates."""
from dataclasses import dataclass
import re


_RAW = re.compile(r'(?:u8|u|U|L)?R"')
_LITERAL = re.compile(r'''(?:u8|u|U|L)?["']''')
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_NUMBER = re.compile(r"(?:[0-9]|\.[0-9])(?:'[0-9A-Za-z]|[eEpP][+-]|[A-Za-z_0-9.])*")
_OPERATORS = re.compile(r"%:%:|>>=|<<=|<=>|->\*|\.\.\.|##|::|->|\.\*|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|%=|&=|\|=|\^=|<:(?!:(?![:>]))|:>|<%|%>|%:")
_FORBIDDEN = {"#", "##", "%:", "%:%:", "<%", "%>", "<:", ":>", "\\"}
_INTERFACE = {"kernel", "vertex", "fragment", "extern", "namespace", "template", "typedef"}
_CONTROL = {"if", "for", "while", "switch", "catch", "constexpr"}
_QUALIFIERS = {"const", "thread", "device", "noexcept", "volatile"}


@dataclass(frozen=True)
class _Token:
    value: str
    start: int
    end: int
    literal: bool = False


def _literal_end(source, start):
    quote = source[start]
    index = start + 1
    while index < len(source):
        char = source[index]
        if char in "\r\n":
            raise ValueError("newline in string or character literal")
        if char == quote:
            return index + 1
        if char == "\\":
            index += 1
            if index == len(source):
                break
        index += 1
    raise ValueError("unterminated string or character literal")


def _raw_end(source, start):
    match = _RAW.match(source, start)
    opening = source.find("(", match.end())
    delimiter = source[match.end():opening]
    if opening < 0 or len(delimiter) > 16 or any(char.isspace() or char in "()\\" for char in delimiter):
        raise ValueError("invalid raw string delimiter")
    closing = source.find(")" + delimiter + '"', opening + 1)
    if closing < 0:
        raise ValueError("unterminated raw string literal")
    return closing + len(delimiter) + 2


def strip_comments(source: str) -> str:
    """Replace comments with whitespace, preserving offsets, newlines and literals.

    Raw literals, trigraphs and backslash-newline splicing are explicitly rejected:
    their preprocessing rules must not change the lexical meaning of scope edges.
    """
    if not isinstance(source, str) or "\x00" in source:
        raise ValueError("source must be NUL-free text")
    if re.search(r"\\[ \t\v\f]*(?:\r|\n)", source) or "??" in source:
        raise ValueError("line splicing and trigraphs are not permitted")
    return _remove_comments(source)


def _pp_number_end(source, index):
    """Consume a preprocessing number, including C++14 digit separators."""
    while index < len(source):
        char = source[index]
        if char.isalnum() or char in "._":
            index += 1
        elif (char == "'" and index > 0 and (source[index - 1].isalnum() or source[index - 1] in "._")
              and index + 1 < len(source) and (source[index + 1].isalnum() or source[index + 1] == "_")):
            index += 1
        elif char in "+-" and index > 0 and source[index - 1] in "eEpP":
            index += 1
        else:
            break
    return index


def _remove_comments(source, *, trusted=False):
    pieces = []
    index = untouched = 0
    while index < len(source):
        if source.startswith("//", index):
            end = index + 2
            while end < len(source) and source[end] not in "\r\n":
                end += 1
        elif source.startswith("/*", index):
            close = source.find("*/", index + 2)
            if close < 0:
                raise ValueError("unterminated block comment")
            end = close + 2
        else:
            if _RAW.match(source, index):
                if not trusted:
                    raise ValueError("raw string literals are not supported")
                index = _raw_end(source, index)
            elif source[index].isdigit() or (source[index] == "." and index + 1 < len(source)
                                             and source[index + 1].isdigit()):
                index = _pp_number_end(source, index)
            elif source[index] in "\"'":
                index = _literal_end(source, index)
            else:
                index += 1
            continue
        pieces.append(source[untouched:index])
        pieces.append("".join(char if char in "\r\n" else " " for char in source[index:end]))
        index = untouched = end
    if not pieces:
        return source
    pieces.append(source[untouched:])
    return "".join(pieces)


def _tokens(source):
    tokens = []
    index = 0
    while index < len(source):
        char = source[index]
        if char in " \t\v\f\r\n":
            index += 1
            continue
        start = index
        raw = _RAW.match(source, index)
        quoted = _LITERAL.match(source, index)
        literal = bool(raw or quoted)
        if literal:
            index = _raw_end(source, index) if raw else _literal_end(source, quoted.end() - 1)
            suffix = _IDENTIFIER.match(source, index)
            if suffix:
                index = suffix.end()
        else:
            match = _IDENTIFIER.match(source, index) or _NUMBER.match(source, index) or _OPERATORS.match(source, index)
            if match:
                index = match.end()
            else:
                if not char.isascii() or ord(char) < 32 or char == "`":
                    raise ValueError("unsupported source token")
                index += 1
        tokens.append(_Token(source[start:index], start, index, literal))
    return tokens


def _baseline_tokens(source):
    # Trusted macro continuations outside the target are legal. Splice before
    # lexing and retain a map to the frozen source's original character offsets.
    splices = list(re.finditer(r"\\[ \t\v\f]*(?:\r\n|\r|\n)", source))
    offsets = range(len(source))
    if splices:
        pieces, offsets = [], []
        start = 0
        for splice in splices:
            pieces.append(source[start:splice.start()])
            offsets.extend(range(start, splice.start()))
            start = splice.end()
        pieces.append(source[start:])
        offsets.extend(range(start, len(source)))
        source = "".join(pieces)
    clean = _remove_comments(source, trusted=True)
    directives = list(re.finditer(r"(?m)^[ \t]*(?:#|%:)[^\r\n]*(?:\r?\n|$)", clean))
    directive = 0
    result = []
    for token in _tokens(clean):
        while directive < len(directives) and directives[directive].end() <= token.start:
            directive += 1
        if directive < len(directives) and directives[directive].start() <= token.start:
            continue
        result.append(_Token(token.value, offsets[token.start], offsets[token.end - 1] + 1, token.literal))
    return result


def _pairs(tokens):
    stack, pairs = [], {}
    closing = {")": "(", "]": "[", "}": "{"}
    for index, token in enumerate(tokens):
        if token.literal:
            continue
        value = token.value
        if value in ("(", "[", "{"):
            stack.append(index)
        elif value in closing:
            if not stack or tokens[stack[-1]].value != closing[value]:
                raise ValueError("unbalanced function delimiters")
            opener = stack.pop()
            pairs[opener] = index
            pairs[index] = opener
    if stack:
        raise ValueError("incomplete function delimiters")
    return pairs


def _header(tokens):
    if not tokens:
        raise ValueError("missing function signature")
    if any(not token.literal and token.value in _FORBIDDEN for token in tokens):
        raise ValueError("directives and lexical escapes are not permitted")
    if any(not token.literal and token.value in (";", "{", "}") for token in tokens):
        raise ValueError("expected exactly one function signature")
    pairs = _pairs(tokens)
    last = len(tokens) - 1
    # Metal permits trailing [[kernel]] attributes and member qualifiers (const/thread/device).
    while last >= 0:
        if tokens[last].value == "]":
            first = pairs[last]
            if first + 1 >= last or tokens[first + 1].value != "[":
                raise ValueError("unsupported function suffix")
            last = first - 1
        elif not tokens[last].literal and tokens[last].value in _QUALIFIERS:
            last -= 1
        else:
            break
    if last < 0 or tokens[last].value != ")":
        raise ValueError("missing complete function parameter list")
    first = pairs[last]
    if first < 2 or not _IDENTIFIER.fullmatch(tokens[first - 1].value) or tokens[first - 1].value in _CONTROL:
        raise ValueError("scope is not a complete function")


def _single_span(source, span, tokens):
    if not isinstance(span, dict) or set(span) != {"start", "end"}:
        raise ValueError("invalid function body span")
    start, end = span["start"], span["end"]
    if type(start) is not int or type(end) is not int or not 0 < start <= end < len(source):
        raise ValueError("invalid function body span")
    opening = next((i for i, token in enumerate(tokens) if token.start == start - 1 and token.value == "{"), None)
    if opening is None:
        raise ValueError("span must cover the complete function body")
    # Stop at a preceding declaration/block boundary or preprocessor line. The
    # frozen file may contain includes and other functions outside this scope.
    first = opening
    while first and tokens[first - 1].value not in (";", "{", "}"):
        first -= 1
    header = tokens[first:opening]
    _header(header)
    closing = next((i for i in range(opening + 1, len(tokens)) if tokens[i].start == end and tokens[i].value == "}"), None)
    if closing is None:
        raise ValueError("span must cover the complete function body")
    function_tokens = tokens[first:closing + 1]
    pairs = _pairs(function_tokens)
    if pairs[opening - first] != len(function_tokens) - 1:
        raise ValueError("span must cover exactly one complete function body")
    if any(not token.literal and token.value in _FORBIDDEN for token in function_tokens):
        raise ValueError("target function contains preprocessing directives or lexical escapes")
    raw_function = source[tokens[first].start:end + 1]
    if re.search(r"(?m)^[ \t]*(?:#|%:)", _remove_comments(raw_function, trusted=True)):
        raise ValueError("target function contains preprocessing directives or lexical escapes")
    body = function_tokens[opening - first + 1:-1]
    if any(token.value in ("struct", "class", "union") for token in body):
        raise ValueError("local type definitions are not permitted in the function body")
    strip_comments(raw_function)
    return start, end, header, tokens[first].start


def _scope(source, scope):
    if not isinstance(scope, dict) or not isinstance(scope.get("spans"), list) or len(scope["spans"]) != 1:
        raise ValueError("whole-function proposals require exactly one body span")
    budget = scope.get("max_source_bytes")
    if type(budget) is not int or budget <= 0:
        raise ValueError("invalid source byte budget")
    if len(source.encode()) > budget:
        raise ValueError("baseline source exceeds byte budget")
    # The untouched translation unit can contain macros, raw literals, and
    # unrelated functions. Only the chosen function follows proposal restrictions.
    tokens = _baseline_tokens(source)
    return _single_span(source, scope["spans"][0], tokens)


def _scopes(source, scope):
    if not isinstance(scope, dict) or not isinstance(scope.get("spans"), list) or not 1 <= len(scope["spans"]) <= 4:
        raise ValueError("multi-function proposals require between 1 and 4 body spans")
    budget = scope.get("max_source_bytes")
    if type(budget) is not int or budget <= 0:
        raise ValueError("invalid source byte budget")
    if len(source.encode()) > budget:
        raise ValueError("baseline source exceeds byte budget")
    tokens = _baseline_tokens(source)
    parsed = [_single_span(source, span, tokens) for span in scope["spans"]]
    parsed.sort(key=lambda item: (item[3], item[0]))
    seen_headers = set()
    prev_start = -1
    prev_end = -1
    for start, end, header, first in parsed:
        if start <= prev_start or first <= prev_end:
            raise ValueError("function spans must be strictly ascending and disjoint")
        header_key = tuple((token.value, token.literal) for token in header)
        if header_key in seen_headers:
            raise ValueError("multi-function spans must have unique function signatures")
        seen_headers.add(header_key)
        prev_start, prev_end = start, end
    return parsed


def target_function(source: str, scope: dict) -> str:
    """Return the original complete function for one exact allowlisted body span."""
    _, end, _, first = _scope(source, scope)
    return source[first:end + 1]


def target_functions(source: str, scope: dict) -> list[str]:
    """Return the original complete functions for 1..4 exact allowlisted body spans."""
    return [source[first:end + 1] for _, end, _, first in _scopes(source, scope)]

def _extract_function(text):
    opened = None
    function = None
    for line in re.finditer(r"[^\n]*(?:\n|$)", text):
        fence = re.fullmatch(r"[ \t]*(`{3,}|~{3,})([^\r\n]*)\r?\n?", line.group())
        if fence is None:
            continue
        marker, info = fence.group(1), fence.group(2).strip()
        if opened is None:
            if info == "metal" and marker != "```":
                raise ValueError("expected a three-backtick metal fence")
            opened = marker, info, line.end()
        elif not info and marker[0] == opened[0][0] and len(marker) >= len(opened[0]):
            if opened[1] == "metal":
                if marker != "```" or function is not None:
                    raise ValueError("expected exactly one complete metal fenced block")
                function = text[opened[2]:line.start()]
            opened = None
    if opened is not None:
        raise ValueError("unterminated fenced block")
    if function is None or "```" in function:
        raise ValueError("expected exactly one complete metal fenced block")
    return function
def _extract_functions(text):
    opened = None
    blocks = []
    for line in re.finditer(r"[^\n]*(?:\n|$)", text):
        fence = re.fullmatch(r"[ \t]*(`{3,}|~{3,})([^\r\n]*)\r?\n?", line.group())
        if fence is None:
            continue
        marker, info = fence.group(1), fence.group(2).strip()
        if opened is None:
            if info == "metal" and marker != "```":
                raise ValueError("expected a three-backtick metal fence")
            opened = marker, info, line.end()
        elif not info and marker[0] == opened[0][0] and len(marker) >= len(opened[0]):
            if opened[1] == "metal":
                if marker != "```":
                    raise ValueError("expected three-backtick metal fenced blocks")
                block = text[opened[2]:line.start()]
                if "```" in block:
                    raise ValueError("nested backtick fences are not permitted")
                blocks.append(block)
            opened = None
    if opened is not None:
        raise ValueError("unterminated fenced block")
    if not blocks:
        raise ValueError("expected at least one complete metal fenced block")
    return blocks


def _validate_body(tokens, opening, closing, pairs):
    body = tokens[opening + 1:closing]
    if any(token.literal for token in body):
        raise ValueError("body string and character literals are not permitted")
    if any(token.value in _INTERFACE for token in body):
        raise ValueError("entrypoint/interface declarations are not permitted")
    for index, token in enumerate(body):
        if token.value == "using":
            if (index + 2 >= len(body)
                    or body[index + 1].literal or not _IDENTIFIER.fullmatch(body[index + 1].value)
                    or body[index + 1].value in _INTERFACE or body[index + 1].value in _CONTROL
                    or body[index + 2].value != "="):
                raise ValueError("entrypoint/interface declarations are not permitted")
    if any(token.value in ("struct", "class", "union", "enum") for token in body):
        raise ValueError("local type definitions are not permitted in the function body")
    if any(token.value == "[[" for token in body) or any(
            tokens[index].value == "[" and tokens[index + 1].value == "["
            for index in range(opening + 1, closing)):
        raise ValueError("body attributes are not permitted")
    if body and body[-1].value not in (";", "}"):
        raise ValueError("incomplete final statement in function body")
    for index in range(opening + 1, closing):
        if tokens[index].value != "{" or tokens[index - 1].value != ")":
            continue
        parameters = pairs[index - 1]
        name = tokens[parameters - 1].value
        if _IDENTIFIER.fullmatch(name) and name not in _CONTROL:
            raise ValueError("nested function definitions are not permitted")


def apply_function(text: str, source: str, scope: dict) -> str:
    """Apply one fenced Metal function, preserving every byte outside its body.

    Comments are erased before structural checks. The frozen signature is matched
    as preprocessing tokens, including template parameters and Metal attributes.
    Body literals and new interface declarations remain prohibited; arbitrary
    balanced control-flow changes are allowed. This is not a C++ type checker.
    """
    start, end, header, _ = _scope(source, scope)
    if not isinstance(text, str):
        raise ValueError("proposal must be text")
    clean = strip_comments(_extract_function(text))
    tokens = _tokens(clean)
    if any(not token.literal and token.value in _FORBIDDEN for token in tokens):
        raise ValueError("directives and lexical escapes are not permitted")
    opening = next((i for i, token in enumerate(tokens) if token.value == "{" and not token.literal), None)
    if opening is None:
        raise ValueError("missing function body")
    proposed_header = tokens[:opening]
    _header(proposed_header)
    if [(token.value, token.literal) for token in proposed_header] != [(token.value, token.literal) for token in header]:
        raise ValueError("function signature, template and attributes must remain unchanged")
    pairs = _pairs(tokens)
    if pairs[opening] != len(tokens) - 1:
        raise ValueError("expected exactly one complete function")
    _validate_body(tokens, opening, len(tokens) - 1, pairs)
    replacement = clean[tokens[opening].end:tokens[-1].start]
    result = source[:start] + replacement + source[end:]
    if len(result.encode()) > scope["max_source_bytes"]:
        raise ValueError("candidate source exceeds byte budget")
    return result


def apply_functions(text: str, source: str, scope: dict) -> str:
    """Apply 1..4 fenced Metal functions matched by exact tokenized header."""
    if isinstance(scope, dict) and isinstance(scope.get("spans"), list) and len(scope["spans"]) == 1:
        return apply_function(text, source, scope)
    parsed = _scopes(source, scope)
    if not isinstance(text, str):
        raise ValueError("proposal must be text")
    blocks = _extract_functions(text)
    by_header = {tuple((token.value, token.literal) for token in header): (start, end)
                 for start, end, header, _ in parsed}
    proposed = []
    for block in blocks:
        clean = strip_comments(block)
        tokens = _tokens(clean)
        if not tokens:
            raise ValueError("empty metal fenced block")
        if any(not token.literal and token.value in _FORBIDDEN for token in tokens):
            raise ValueError("directives and lexical escapes are not permitted")
        pairs = _pairs(tokens)
        pos = 0
        while pos < len(tokens):
            opening = next((i for i in range(pos, len(tokens))
                            if tokens[i].value == "{" and not tokens[i].literal), None)
            if opening is None:
                raise ValueError("expected complete function definitions with no stray tokens")
            proposed_header = tokens[pos:opening]
            _header(proposed_header)
            closing = pairs[opening]
            _validate_body(tokens, opening, closing, pairs)
            header_key = tuple((token.value, token.literal) for token in proposed_header)
            replacement = clean[tokens[opening].end:tokens[closing].start]
            proposed.append((header_key, replacement))
            pos = closing + 1
    if not 1 <= len(proposed) <= len(parsed):
        raise ValueError("proposed function count exceeds allowlisted spans")
    matched = {}
    for header_key, replacement in proposed:
        if header_key not in by_header:
            raise ValueError("proposed function signature does not match any allowlisted span")
        if header_key in matched:
            raise ValueError("duplicate proposal for the same function span")
        matched[header_key] = (by_header[header_key], replacement)
    result = source
    for (start, end), replacement in sorted(matched.values(), key=lambda item: item[0][0], reverse=True):
        result = result[:start] + replacement + result[end:]
    if len(result.encode()) > scope["max_source_bytes"]:
        raise ValueError("candidate source exceeds byte budget")
    return result


def _body_end(source: str, start: int) -> int:
    depth = 1
    index = start
    while index < len(source):
        if source.startswith("//", index):
            index += 2
            while index < len(source) and source[index] not in "\r\n":
                index += 1
        elif source.startswith("/*", index):
            close = source.find("*/", index + 2)
            if close < 0:
                raise ValueError("unterminated block comment")
            index = close + 2
        elif _RAW.match(source, index):
            raise ValueError("raw string literals are not supported")
        elif source[index].isdigit() or (source[index] == "." and index + 1 < len(source)
                                         and source[index + 1].isdigit()):
            index = _pp_number_end(source, index)
        elif source[index] in "\"'":
            index = _literal_end(source, index)
        elif source[index] == "{":
            depth += 1
            index += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return index
            index += 1
        else:
            index += 1
    raise ValueError("unbalanced braces in candidate function body")


def extract_applied_bodies(base_source: str, base_scope: dict, candidate_source: str) -> tuple[list[str], dict]:
    """Verify exterior bytes verbatim and extract updated body spans for 1..4 functions."""
    parsed = _scopes(base_source, base_scope)
    if not isinstance(candidate_source, str):
        raise ValueError("candidate source must be text")
    if len(candidate_source.encode()) > base_scope["max_source_bytes"]:
        raise ValueError("candidate source exceeds byte budget")
    bodies = []
    new_spans = []
    prev_base_end = 0
    cand_pos = 0
    for start, end, _, _ in parsed:
        gap = base_source[prev_base_end:start]
        if not candidate_source.startswith(gap, cand_pos):
            raise ValueError("exterior bytes outside allowlisted spans were modified")
        cand_pos += len(gap)
        new_start = cand_pos
        new_end = _body_end(candidate_source, new_start)
        body = candidate_source[new_start:new_end]
        clean_body = strip_comments(body)
        _pairs(_tokens(clean_body))
        bodies.append(body)
        new_spans.append({"start": new_start, "end": new_end})
        prev_base_end = end
        cand_pos = new_end
    tail = base_source[prev_base_end:]
    if candidate_source[cand_pos:] != tail:
        raise ValueError("exterior bytes outside allowlisted spans were modified")
    updated_scope = {**base_scope, "spans": new_spans}
    _scopes(candidate_source, updated_scope)
    return bodies, updated_scope
