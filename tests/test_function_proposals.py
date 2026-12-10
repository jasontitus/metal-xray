"""Function-proposal lexical and scope regressions; no compiler or GPU needed."""
import unittest

from metal_xray.function_proposals import (
    apply_function,
    apply_functions,
    extract_applied_bodies,
    strip_comments,
    target_function,
    target_functions,
)


_RMS_HEADER = """template <typename T, int N_READS = RMS_N_READS>
[[kernel]] void rms_single_row(
    const device T* x,
    const device T* w,
    device T* out,
    constant float& eps,
    constant uint& axis_size,
    constant uint& w_stride,
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) """


def _scope(source, function):
    first = source.index(function)
    return {"spans": [{"start": first + function.index("{") + 1,
                       "end": first + function.rindex("}")}],
            "max_source_bytes": 65536}


def _fenced(function):
    return "```metal\n" + function + "\n```"


class StripCommentsTests(unittest.TestCase):
    def test_comments_preserve_offsets_newlines_and_token_separation(self):
        source = "int/**/x; // note\r\nx/* one\n two\r\n*/+=1;"
        expected = "int    x;        \r\nx      \n    \r\n  +=1;"
        self.assertEqual(strip_comments(source), expected)

    def test_literal_contents_and_escapes_are_not_comments(self):
        source = r'''const char* s = "// /* } #include \\\""; char q = '\''; char b = '\\';'''
        self.assertEqual(strip_comments(source), source)
        self.assertEqual(strip_comments(source + "/* end */"), source + "         ")

    def test_line_comments_end_at_cr_or_lf_and_eof(self):
        self.assertEqual(strip_comments("x//a\ry//b\nz//c"), "x   \ry   \nz   ")

    def test_comment_markers_in_block_comment_do_not_nest(self):
        self.assertEqual(strip_comments("a/* // /* */b"), "a           b")

    def test_unterminated_lexical_forms_are_rejected(self):
        for source in ("/*", "x /* missing", '"unfinished', "'x", '"a\nb"', "'a\rb'", '"escape\\'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                strip_comments(source)

    def test_splices_and_trigraphs_are_rejected_even_in_comments(self):
        for source in ("x\\\ny", "// comment\\\ncode", "/* comment\\\r\n*/",
                       "x\\ \n y", "??/\n", "??=include <x>", '"??/"'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                strip_comments(source)

    def test_raw_strings_are_explicitly_rejected_not_misstripped(self):
        for prefix in ("R", "u8R", "uR", "UR", "LR"):
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, "raw string"):
                strip_comments(prefix + '\"tag(\" // } #include <x>\n)tag\"')
        self.assertEqual(strip_comments('/* R"(ignored)" */'), " " * 18)

    def test_nul_and_nontext_are_rejected(self):
        for source in (None, b"//comment", "x\x00y"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                strip_comments(source)


class FunctionProposalTests(unittest.TestCase):
    def setUp(self):
        self.header = "kernel void scale(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) "
        self.function = self.header + "{\n    out[i] = out[i] * 2.0f;\n}"
        self.prefix = "// frozen copyright \u00a9\n#include <metal_stdlib>\nusing namespace metal;\n"
        self.suffix = "\nconstant int frozen = 7;\nkernel void other() { int x = 1; }\n"
        self.source = self.prefix + self.function + self.suffix
        self.scope = _scope(self.source, self.function)

    def apply(self, function):
        return apply_function(_fenced(function), self.source, self.scope)

    def test_target_returns_only_complete_function(self):
        self.assertEqual(target_function(self.source, self.scope), self.function)

    def test_balanced_control_flow_can_replace_original_blocks(self):
        body = "\n    if (i < 32) {\n        for (uint j = 0; j < 2; ++j) { out[i] += out[i]; }\n    } else { out[i] *= 2.0f; }\n"
        self.assertEqual(self.apply(self.header + "{" + body + "}"), self.prefix + self.header + "{" + body + "}" + self.suffix)

    def test_if_constexpr_control_flow_is_not_a_nested_function(self):
        body = ("\n    if constexpr (N_READS == 4) {\n        out[i] = out[i] * 2.0f;\n"
                "    } else if constexpr (N_READS == 2) {\n        out[i] = out[i] + out[i];\n    }\n")
        self.assertEqual(self.apply(self.header + "{" + body + "}"),
                         self.prefix + self.header + "{" + body + "}" + self.suffix)

    def test_if_constexpr_block_cannot_be_allowlisted_as_function(self):
        function = self.header + "{\n    if constexpr (true) { out[i] = 1; }\n}"
        source = self.prefix + function + self.suffix
        start = source.index("if constexpr")
        block = source.index("{", start)
        scope = {"spans": [{"start": block + 1, "end": source.index("}", block)}], "max_source_bytes": 65536}
        with self.assertRaisesRegex(ValueError, "complete function"):
            target_function(source, scope)

    def test_digit_separators_and_global_qualified_template_arguments_lex(self):
        body = "\n    out[i] = static_cast<::float>(1'000.0f) + static_cast<float>(0xFFFF'FFFFu);\n"
        self.assertEqual(self.apply(self.header + "{" + body + "}"),
                         self.prefix + self.header + "{" + body + "}" + self.suffix)

    def test_digit_separators_do_not_start_character_literals(self):
        self.assertEqual(strip_comments("x = 1'000; // c"), "x = 1'000; " + " " * 4)
        self.assertEqual(strip_comments("a = 1'000; /* c */ b = 2'000;"),
                         "a = 1'000; " + " " * 7 + " b = 2'000;")
        self.assertEqual(strip_comments("x = 0xFFFF'FFFFu + 1'000.0f;"),
                         "x = 0xFFFF'FFFFu + 1'000.0f;")

    def test_target_with_directives_or_local_types_is_rejected(self):
        function = self.header + "{\n#if 1\n out[i] = 1;\n#endif\n}"
        source = self.prefix + function + self.suffix
        with self.assertRaisesRegex(ValueError, "directives"):
            target_function(source, _scope(source, function))
        local = self.header + "{\n struct S { float f(int x) const { return x; } };\n out[i] = 1;\n}"
        source = self.prefix + local + self.suffix
        with self.assertRaisesRegex(ValueError, "local type"):
            target_function(source, _scope(source, local))

    def test_local_type_definitions_are_rejected_in_proposals(self):
        body = "\n    struct S { float v; };\n    out[i] = out[i] * 2.0f;\n"
        with self.assertRaisesRegex(ValueError, "local type"):
            self.apply(self.header + "{" + body + "}")

    def test_local_enums_and_body_attributes_are_rejected(self):
        for body in ("enum E { A };", "[[buffer(1)]] device float* p = out; out[i] = 1;"):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.apply(self.header + "{" + body + "}")

    def test_comments_are_removed_before_safety_checks(self):
        comment = "/* #include <x> kernel namespace \\\\ \" } */"
        body = "\n" + comment + "\nout[i] += out[i]; // memory access\n"
        result = self.apply(self.header + "{" + body + "}")
        self.assertEqual(result, self.prefix + self.header + "{" + strip_comments(body) + "}" + self.suffix)
        self.assertNotIn("memory access", result)

    def test_original_signature_trivia_and_exterior_are_untouched(self):
        original = self.function.replace("void scale", "void /* original */ scale")
        source = self.prefix + original + self.suffix
        proposed = self.function.replace("kernel void", "kernel\n/* explanation */ void").replace("out[i] * 2.0f", "out[i] + out[i]")
        result = apply_function(_fenced(proposed), source, _scope(source, original))
        self.assertEqual(result, source.replace("out[i] * 2.0f", "out[i] + out[i]"))

    def test_real_style_rms_template_with_macro_exterior(self):
        macro = '#define instantiate_rms(type) \\\n  template [[host_name("rms" #type)]] \\\n  [[kernel]] void rms_single_row<type, RMS_N_READS>(const device type*);\n'
        function = _RMS_HEADER + "{\n  float thread_x[N_READS];\n  if (lid < axis_size) { out[lid] = x[lid]; }\n}"
        prefix = self.prefix + macro + "constant bool has_w [[function_constant(20)]];\n"
        suffix = "\n" + macro + "instantiate_rms(bfloat16)\n"
        source = prefix + function + suffix
        scope = _scope(source, function)
        proposed = function.replace("out[lid] = x[lid];", "/* identical load */ out[lid] = x[lid];")
        self.assertEqual(target_function(source, scope), function)
        self.assertEqual(apply_function(_fenced(proposed), source, scope), prefix + strip_comments(proposed) + suffix)

    def test_untouched_raw_strings_and_spliced_comments_outside_scope(self):
        prefix = 'const char* debug = R"tag(" // { #define X\n)tag";\n// continued \\\n ignored {\n'
        source = prefix + self.function + self.suffix
        scope = _scope(source, self.function)
        self.assertEqual(target_function(source, scope), self.function)
        self.assertEqual(apply_function(_fenced(self.function), source, scope), source)

    def test_signature_template_and_attribute_changes_are_rejected(self):
        for before, after in (("scale", "renamed"), ("device float*", "device half*"),
                              ("buffer(0)", "buffer(1)"), ("kernel", "vertex"),
                              ("uint i", "const uint i"), ("uint i", "uint index")):
            with self.subTest(after=after), self.assertRaises(ValueError):
                self.apply(self.function.replace(before, after))
        function = _RMS_HEADER + "{ out[lid] = x[lid]; }"
        for before, after in (("N_READS = RMS_N_READS", "N_READS = 4"), ("typename T", "typename U"),
                              ("[[kernel]]", ""), ("N_READS", "READS")):
            with self.subTest(after=after), self.assertRaises(ValueError):
                apply_function(_fenced(function.replace(before, after)), function, _scope(function, function))

    def test_frozen_header_string_literals_remain_tokens(self):
        function = '[[host_name("scale//name")]] ' + self.function
        scope = _scope(function, function)
        self.assertEqual(apply_function(_fenced(function), function, scope), function)
        with self.assertRaises(ValueError):
            apply_function(_fenced(function.replace("scale//name", "scale/*name")), function, scope)
        wide = function.replace('"scale//name"', 'L"scale//name"')
        with self.assertRaises(ValueError):
            apply_function(_fenced(wide.replace('L"', 'L "')), wide, _scope(wide, wide))

    def test_token_merges_are_not_signature_trivia(self):
        for function in (self.function.replace("kernel void", "kernelvoid"),
                         self.function.replace("float*", "flo/**/at*"),
                         self.function.replace("void scale", "void\u00a0scale")):
            with self.subTest(function=function), self.assertRaises(ValueError):
                self.apply(function)

    def test_fences_must_be_single_complete_metal_block(self):
        valid = _fenced(self.function)
        for text in (self.function, valid.replace("metal", "cpp", 1), valid[:-1],
                     valid + "\n" + valid, valid + "\n```json\n{}",
                     "````metal\n" + self.function + "\n````", "```metal " + self.function + "\n```",
                     valid.replace("out[i]", "/* ``` */ out[i]", 1)):
            with self.subTest(text=text), self.assertRaises(ValueError):
                apply_function(text, self.source, self.scope)
        self.assertEqual(apply_function(" \n" + valid + "\n\t", self.source, self.scope), self.source)

    def test_explanations_and_separate_dispatch_json_are_ignored(self):
        valid = _fenced(self.function)
        dispatch = '```json\n{"threads_per_threadgroup": [1, 1, 1], "source": "#include <evil>"}\n```'
        for text in ("Explanation before.\n" + valid, valid + "\nExplanation after.",
                     dispatch + "\nExplanation.\n" + valid + "\n" + dispatch,
                     '````json\n{"source": "```metal"}\n````\n' + valid):
            with self.subTest(text=text):
                self.assertEqual(apply_function(text, self.source, self.scope), self.source)

    def test_metal_fence_hidden_in_another_block_is_not_a_proposal(self):
        text = "````json\n```metal\n" + self.function + "\n```\n````"
        with self.assertRaises(ValueError):
            apply_function(text, self.source, self.scope)

    def test_added_globals_and_multiple_functions_are_rejected(self):
        for function in ("constant int x = 1;\n" + self.function,
                         self.function + "\nkernel void extra() {}", self.function + ";",
                         "namespace hidden { " + self.function + " }",
                         self.function + "\n#include <other>"):
            with self.subTest(function=function), self.assertRaises(ValueError):
                self.apply(function)

    def test_directives_alternative_tokens_and_escapes_are_rejected(self):
        for body in ("#include <other>\n", "%:include <other>\n", "??=include <other>\n",
                     "#define out escaped\n", "%:%:define out escaped\n", "\\u0023define X 1;",
                     "if (i) <% out[i] = 0; %>", "out<:i:> = 0;", "out[i] = 1;\\\n",
                     "// line continues\\\n}", "/* splice\\\r\n*/"):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.apply(self.header + "{" + body + "}")

    def test_body_literals_cannot_hide_structure(self):
        for body in ('const char* s = "} { #include <x>";', "char c = '}';",
                     'const char* s = R"(\" // })";', 'const char* s = "unfinished;',
                     "/* missing close", '"}; kernel void extra() {";'):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.apply(self.header + "{" + body + "}")

    def test_interface_declarations_inside_body_are_rejected(self):
        for body in ("kernel void extra() {}", "extern int x;", "namespace nested {}",
                     "template<typename T> void f() {}", "typedef int index;",
                     "using namespace metal;", "using metal::exp;", "using enum Mode;",
                     "using S = struct { int x; };",
                     "void helper() {}", "float helper(int x) { return x; }"):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.apply(self.header + "{" + body + "}")

    def test_local_using_type_aliases_and_member_qualifiers_are_allowed(self):
        body = " using acc_t = float; using T4 = vec<float, 4>; acc_t v = out[i]; out[i] = v; "
        patched = self.apply(self.header + "{" + body + "}")
        self.assertIn("using acc_t = float;", patched)
        method = "struct Loader {\n  void load_unsafe() const thread {\n    x = 1;\n  }\n};\n"
        open_pos = method.index("{", method.index("load_unsafe"))
        close_pos = method.index("}", open_pos)
        scope = {"spans": [{"start": open_pos + 1, "end": close_pos}], "max_source_bytes": 65536}
        extracted = target_function(method, scope)
        self.assertIn("void load_unsafe() const thread", extracted)
        updated = apply_function(_fenced("void load_unsafe() const thread {\n    x = 2;\n  }"), method, scope)
        self.assertIn("x = 2;", updated)

    def test_unbalanced_and_truncated_functions_are_rejected(self):
        for function in (self.function[:-1], self.function + "}", self.header + ";",
                         self.header + "{ if (i) { out[i] = 1; }", self.header + "{ out[i) = 1; }",
                         self.header + "{ out[i] = (1; }", self.header.replace(") ", " ") + "{}",
                         self.header + "{ out[i] = 2.0f }", self.header + "{ return }"):
            with self.subTest(function=function), self.assertRaises(ValueError):
                self.apply(function)

    def test_scope_must_be_exactly_one_complete_original_body(self):
        span = self.scope["spans"][0]
        invalid = ([], [span, span], [{"start": span["start"] + 1, "end": span["end"]}],
                   [{"start": span["start"], "end": span["end"] - 1}],
                   [{"start": False, "end": span["end"]}], [{"start": 0, "end": len(self.source)}])
        for spans in invalid:
            scope = {**self.scope, "spans": spans}
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                target_function(self.source, scope)
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                apply_function(_fenced(self.function), self.source, scope)

    def test_control_flow_block_cannot_be_allowlisted_as_function(self):
        function = self.header + "{ if (i) { out[i] = 1; } }"
        scope = {"spans": [{"start": function.index("{", function.index("if")) + 1,
                             "end": function.index("}")}], "max_source_bytes": 65536}
        with self.assertRaises(ValueError):
            target_function(function, scope)

    def test_candidate_source_budget_counts_utf8_bytes_and_exterior(self):
        function = self.function.replace("out[i] * 2.0f", "out[i] + out[i] + 0.0f")
        expected = self.prefix + function + self.suffix
        scope = {**self.scope, "max_source_bytes": len(expected.encode())}
        self.assertEqual(apply_function(_fenced(function), self.source, scope), expected)
        scope["max_source_bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "candidate source exceeds"):
            apply_function(_fenced(function), self.source, scope)

    def test_empty_body_is_still_complete(self):
        function = "kernel void empty() {}"
        scope = _scope(function, function)
        self.assertEqual(target_function(function, scope), function)
        self.assertEqual(apply_function(_fenced(function), function, scope), function)


def _multi_scope(source, functions, max_source_bytes=65536):
    spans = []
    cursor = 0
    for fn in functions:
        first = source.index(fn, cursor)
        spans.append({"start": first + fn.index("{") + 1, "end": first + fn.rindex("}")})
        cursor = first + len(fn)
    return {"spans": spans, "max_source_bytes": max_source_bytes}


class MultiSpanProposalTests(unittest.TestCase):
    def setUp(self):
        self.prefix = '// copyright \u00a9\n#define KEEP(x) \\\n  (x)\nconst char* r = R"t(})t";\n'
        self.fn1 = "inline float load_a(const device float* x, uint i) {\n    return x[i];\n}"
        self.gap1 = "\nconstant int mid_a = 1;\n"
        self.fn2 = "inline float load_b(const device float* y, uint i) {\n    return y[i] * 2.0f;\n}"
        self.gap2 = "\nconstant int mid_b = 2;\n"
        self.fn3 = ("kernel void fuse(const device float* x [[buffer(0)]], "
                    "const device float* y [[buffer(1)]], device float* out [[buffer(2)]], "
                    "uint i [[thread_position_in_grid]]) {\n    out[i] = load_a(x, i) + load_b(y, i);\n}")
        self.suffix = "\n// frozen trailer\n"
        self.source = self.prefix + self.fn1 + self.gap1 + self.fn2 + self.gap2 + self.fn3 + self.suffix
        self.scope = _multi_scope(self.source, [self.fn1, self.fn2, self.fn3])

    def test_target_functions_returns_all_spans_and_delegates_single(self):
        self.assertEqual(target_functions(self.source, self.scope), [self.fn1, self.fn2, self.fn3])
        single = _scope(self.source, self.fn3)
        self.assertEqual(target_functions(self.source, single), [self.fn3])
        edited = self.fn3.replace("load_a(x, i) + load_b(y, i)", "load_b(y, i) + load_a(x, i)")
        self.assertEqual(
            apply_functions(_fenced(edited), self.source, single),
            apply_function(_fenced(edited), self.source, single),
        )

    def test_apply_functions_single_block_and_multi_block_and_partial(self):
        new1 = self.fn1.replace("x[i]", "x[i] + 0.0f")
        new2 = self.fn2.replace("y[i] * 2.0f", "y[i] + y[i]")
        new3 = self.fn3.replace("load_a(x, i) + load_b(y, i)", "fma(1.0f, load_a(x, i), load_b(y, i))")
        expected_all = self.prefix + new1 + self.gap1 + new2 + self.gap2 + new3 + self.suffix

        # All 3 functions in one ```metal block (even out of source order)
        one_block = "Explanation.\n```metal\n" + new3 + "\n\n" + new1 + "\n" + new2 + "\n```"
        self.assertEqual(apply_functions(one_block, self.source, self.scope), expected_all)

        # Multiple separate ```metal blocks with unrelated json block between them
        multi_block = (
            _fenced(new1) + "\n```json\n{\"note\": \"ignored\"}\n```\n"
            + _fenced(new2) + "\n" + _fenced(new3)
        )
        self.assertEqual(apply_functions(multi_block, self.source, self.scope), expected_all)

        # Partial update: only fn2 edited, fn1 and fn3 untouched verbatim
        expected_partial = self.prefix + self.fn1 + self.gap1 + new2 + self.gap2 + self.fn3 + self.suffix
        self.assertEqual(apply_functions(_fenced(new2), self.source, self.scope), expected_partial)

    def test_rejects_duplicate_headers_overlapping_spans_and_count_bounds(self):
        dup_src = (
            "struct A {\n  void load_unsafe() const thread {\n    a = 1;\n  }\n};\n"
            "struct B {\n  void load_unsafe() const thread {\n    b = 2;\n  }\n};\n"
        )
        o1 = dup_src.index("{", dup_src.index("load_unsafe"))
        c1 = dup_src.index("}", o1)
        o2 = dup_src.index("{", dup_src.index("load_unsafe", c1))
        c2 = dup_src.index("}", o2)
        dup_scope = {"spans": [{"start": o1 + 1, "end": c1}, {"start": o2 + 1, "end": c2}], "max_source_bytes": 65536}
        with self.assertRaisesRegex(ValueError, "unique"):
            target_functions(dup_src, dup_scope)
        with self.assertRaisesRegex(ValueError, "unique"):
            apply_functions(_fenced("void load_unsafe() const thread { a = 2; }"), dup_src, dup_scope)

        # Overlapping / duplicate spans
        s0 = self.scope["spans"][0]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            target_functions(self.source, {"spans": [s0, s0], "max_source_bytes": 65536})

        # 0 spans or >4 spans
        with self.assertRaises(ValueError):
            target_functions(self.source, {"spans": [], "max_source_bytes": 65536})
        five_fns = [f"inline int f{k}(int x) {{ return x + {k}; }}" for k in range(5)]
        five_src = "\n".join(five_fns)
        with self.assertRaises(ValueError):
            target_functions(five_src, _multi_scope(five_src, five_fns))

    def test_rejects_unknown_headers_duplicates_and_stray_tokens(self):
        new1 = self.fn1.replace("x[i]", "x[i] + 1.0f")
        unknown = "inline float other(const device float* x, uint i) { return x[i]; }"
        for bad in (
            _fenced(unknown),
            _fenced(new1 + "\n" + new1),
            _fenced(new1) + "\n" + _fenced(new1),
            _fenced(new1 + ";\n" + self.fn2),
            _fenced(new1 + "\nconstant int z = 1;\n" + self.fn2),
            _fenced(new1 + "\nint trailing"),
            "````metal\n" + new1 + "\n````",
            "```metal\n" + new1,
            _fenced(new1.replace("x[i]", "/* ``` */ x[i]")),
            "```metal\n\n```",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                apply_functions(bad, self.source, self.scope)

    def test_extract_applied_bodies_round_trip_and_tamper_rejection(self):
        new1 = self.fn1.replace("return x[i];", "float v = x[i];\n    if (i > 0) { v += x[i]; }\n    return v;")
        new2 = self.fn2.replace("return y[i] * 2.0f;", "return y[i];")
        candidate = apply_functions(_fenced(new1 + "\n" + new2), self.source, self.scope)
        bodies, updated_scope = extract_applied_bodies(self.source, self.scope, candidate)
        self.assertEqual(len(bodies), 3)
        self.assertIn("if (i > 0) { v += x[i]; }", bodies[0])
        self.assertEqual(bodies[1].strip(), "return y[i];")
        self.assertEqual(bodies[2], self.source[self.scope["spans"][2]["start"]:self.scope["spans"][2]["end"]])
        self.assertEqual(target_functions(candidate, updated_scope), [new1, new2, self.fn3])

        # Second round of apply_functions works seamlessly using updated_scope
        new3 = self.fn3.replace("load_a(x, i) + load_b(y, i)", "load_b(y, i) + load_a(x, i)")
        round2 = apply_functions(_fenced(new3), candidate, updated_scope)
        bodies2, updated_scope2 = extract_applied_bodies(candidate, updated_scope, round2)
        self.assertEqual(target_functions(round2, updated_scope2), [new1, new2, new3])
        self.assertIn("load_b(y, i) + load_a(x, i)", bodies2[2])

        # Rejects any exterior modification (prefix, middle gap, suffix) and unbalanced braces
        for tampered in (
            candidate.replace("mid_a = 1;", "mid_a = 9;"),
            candidate.replace("frozen trailer", "tampered trailer"),
            " " + candidate,
            candidate.replace("return y[i];", "if (i) { return y[i];"),
            candidate.replace("return y[i];", "return y[i]; }"),
        ):
            with self.subTest(tampered=tampered[:80]), self.assertRaises(ValueError):
                extract_applied_bodies(self.source, self.scope, tampered)
