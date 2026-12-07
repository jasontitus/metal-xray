"""Zig extraction preserves Metal bytes and fails closed on ambiguous inputs."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from metal_xray.cli import main
from metal_xray.source_loader import load_metal_source


class ZigSourceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / 'app.zig'

    def load(self, source, **kwargs):
        self.path.write_bytes(source.encode('utf-8'))
        return load_metal_source(self.path, **kwargs)

    def test_multiline_preserves_content_and_zig_newline_semantics(self):
        metal = '#include <metal_stdlib>\n// literal \\n and "quotes"\nkernel void copy() {}'
        for ending in ('', '\n'):
            for newline in ('\n', '\r\n'):
                expected = metal + ending
                source = 'pub const shader: [:0]const u8 =\n' + ''.join(
                    '    \\\\' + line + '\n' for line in expected.split('\n')) + ';\n'
                with self.subTest(ending=ending, newline=newline):
                    self.assertEqual(self.load(source.replace('\n', newline)), expected)

    def test_quoted_strings_decode_zig_bytes_and_unicode(self):
        source = r'''const @"metal-source" = "kernel void copy() {}\n// \xC3\xA9 \u{1f680} \"quoted\" \\ \t\r\'";'''
        expected = 'kernel void copy() {}\n// é 🚀 "quoted" \\ \t\r\''
        self.assertEqual(self.load(source, zig_symbol='metal-source'), expected)
        self.assertEqual(load_metal_source(self.path), expected)

    def test_comments_and_host_literals_do_not_create_source_bindings(self):
        source = r'''
// const fake = @embedFile("missing.metal");
const message = "const fake = \"kernel void fake() {}\";";
const comment_only =
    \\/*
    \\kernel void fake() {}
    \\*/
;
const shader =
    \\kernel
    \\void copy() {}
;
'''
        self.assertEqual(self.load(source), 'kernel\nvoid copy() {}')

    def test_mutable_pointer_qualifiers_are_not_const_declarations(self):
        declarations = [
            'var shader: []const u8 = "kernel void wrong() {}";',
            'var shader: [*:0]const u8 = "kernel void wrong() {}";',
            'var shader: *const [21:0]u8 = "kernel void wrong() {}";',
            'var shader: []align(16) const u8 = "kernel void wrong() {}";',
        ]
        for declaration in declarations:
            for wrapper in ('{}', 'fn host() void {{ {} }}'):
                source = wrapper.format(declaration)
                with self.subTest(source=source):
                    with self.assertRaisesRegex(ValueError, 'no matching'):
                        self.load(source)
                    for name in ('shader', 'u8'):
                        with self.assertRaisesRegex(ValueError, 'no matching'):
                            self.load(source, zig_symbol=name)
                    self.assertEqual(self.load(source + '\nconst real = "kernel void real() {}";'),
                                     'kernel void real() {}')

    def test_declaration_attributes_and_balanced_types(self):
        metal = 'kernel void copy() {}'
        headers = [
            'const shader align(16)',
            'pub const shader: []const u8 align(@alignOf(u128))',
            'const shader addrspace(.generic)',
            'const shader linksection("shader=section")',
            'const shader align(16) addrspace(.generic) linksection("shader")',
            'const shader: @TypeOf("kernel void copy() {}") align(16)',
            'const shader: @TypeOf(blk: { const n = 0; _ = n; '
            'break :blk "kernel void copy() {}"; })',
            'const shader align(blk: { const n = 16; break :blk n; })',
        ]
        for header in headers:
            with self.subTest(header=header):
                source = header + ' = "' + metal + '";'
                self.assertEqual(self.load(source), metal)
                self.assertEqual(load_metal_source(self.path, zig_symbol='shader'), metal)

    def test_attributes_do_not_hide_nested_duplicate_names(self):
        for attribute in ('align(16)', 'addrspace(.generic)', 'linksection("shader")'):
            source = ('const A = struct { const shader = "kernel void a() {}"; };\n'
                      'const B = struct { const shader ' + attribute + ' = "kernel void b() {}"; };')
            for selector in (None, 'shader'):
                with self.subTest(attribute=attribute, selector=selector):
                    with self.assertRaisesRegex(ValueError, 'ambiguous'):
                        self.load(source, zig_symbol=selector)

    def test_nested_consts_in_types_and_attributes_remain_visible(self):
        for header in (
            'const outer: @TypeOf(blk: { const shader = "kernel void a() {}"; '
            'break :blk shader; })',
            'const outer align(blk: { const shader = "kernel void a() {}"; '
            '_ = shader; break :blk 16; })',
        ):
            source = header + ' = "kernel void b() {}";'
            with self.subTest(header=header):
                self.assertEqual(self.load(source, zig_symbol='shader'), 'kernel void a() {}')
                with self.assertRaisesRegex(ValueError, 'ambiguous'):
                    load_metal_source(self.path)

    def test_nested_scopes_and_container_fields_allow_const_declarations(self):
        for source in (
            'const Host = struct { field: u8, pub const shader: []const u8 = '
            '"kernel void copy() {}"; };',
            'fn host() void { var bytes: []const u8 = "host"; _ = bytes; '
            '{ const shader: []const u8 = "kernel void copy() {}"; _ = shader; } }',
            'fn host() void {} const shader = "kernel void copy() {}";',
        ):
            with self.subTest(source=source):
                self.assertEqual(self.load(source), 'kernel void copy() {}')
                self.assertEqual(load_metal_source(self.path, zig_symbol='shader'), 'kernel void copy() {}')

    def test_unicode_escapes_allow_unlimited_leading_zeros(self):
        source = (r'const @"\u{000000000073}hader" = "kernel void copy() {}\n// '
                  r'\u{000000000041} \u{000000001f680} \u{0000000010ffff} \u{000000000}";')
        expected = 'kernel void copy() {}\n// A 🚀 \U0010ffff \0'
        self.assertEqual(self.load(source), expected)
        self.assertEqual(load_metal_source(self.path, zig_symbol='shader'), expected)

    def test_byte_identifiers_do_not_require_utf8_or_alias_unicode_names(self):
        source = (r'const @"\xff" = 0; const @"ÿ" = "kernel void copy() {}";')
        self.assertEqual(self.load(source), 'kernel void copy() {}')
        self.assertEqual(load_metal_source(self.path, zig_symbol='ÿ'), 'kernel void copy() {}')
        source = (r'const @"\xff" = "kernel void bytes() {}"; '
                  r'const @"ÿ" = "kernel void unicode() {}";')
        self.assertEqual(self.load(source, zig_symbol='ÿ'), 'kernel void unicode() {}')
        with self.assertRaisesRegex(ValueError, r'ambiguous.*\\xff.*ÿ'):
            load_metal_source(self.path)

    def test_embed_file_accepts_only_one_literal_argument_with_optional_comma(self):
        metal = 'kernel void copy() {}'
        (self.root / 'copy.metal').write_text(metal)
        for expression in (
            '@embedFile("copy.metal",)',
            '@embedFile(\n// path\n"copy.metal" // separator\n,\n// end\n)',
        ):
            with self.subTest(expression=expression):
                self.assertEqual(self.load('const shader = ' + expression + ';'), metal)
                self.assertEqual(load_metal_source(self.path, zig_symbol='shader'), metal)

    def test_symlink_format_uses_supplied_suffix_and_canonical_snapshots(self):
        target_dir = self.root / 'target'
        target_dir.mkdir()
        target = target_dir / 'extensionless'
        source = 'const shader = @embedFile("copy.metal",);'
        metal = b'kernel void target() {}\r\n'
        target.write_text(source)
        (target_dir / 'copy.metal').write_bytes(metal)
        (self.root / 'copy.metal').write_text('kernel void wrong_directory() {}')
        self.path.symlink_to(target)
        snapshots = {}
        for selector in (None, 'shader'):
            with self.subTest(selector=selector):
                self.assertEqual(load_metal_source(self.path, zig_symbol=selector, files=snapshots),
                                 metal.decode())
        self.assertEqual(snapshots, {
            str(target.resolve()): source.encode(),
            str((target_dir / 'copy.metal').resolve()): metal,
        })
        target.write_text('changed')
        (target_dir / 'copy.metal').write_text('changed')
        self.assertEqual(load_metal_source(self.path, files=snapshots), metal.decode())

    def test_metal_symlink_to_zig_filename_remains_literal(self):
        source = b'kernel void literal() {}\r\n'
        self.path.write_bytes(source)
        link = self.root / 'literal.metal'
        link.symlink_to(self.path)
        snapshots = {}
        self.assertEqual(load_metal_source(link, files=snapshots), source.decode())
        self.assertEqual(snapshots, {str(self.path.resolve()): source})
        with self.assertRaisesRegex(ValueError, 'requires a .zig'):
            load_metal_source(link, zig_symbol='shader')

    def test_relative_embed_paths_and_snapshot_reuse(self):
        (self.root / 'kernels').mkdir()
        embedded = self.root / 'kernels' / 'copy.metal'
        original = b'kernel void copy() {}\r\n'
        embedded.write_bytes(original)
        snapshots = {}
        source = 'const shader = @embedFile("kernels/copy.metal");'
        self.assertEqual(self.load(source, files=snapshots), original.decode())
        self.assertEqual(snapshots[str(self.path.resolve())], source.encode())
        self.assertEqual(snapshots[str(embedded.resolve())], original)
        embedded.write_text('changed')
        self.path.write_text('changed')
        self.assertEqual(load_metal_source(self.path, files=snapshots), original.decode())

    def test_selection_ambiguity_missing_and_duplicate_const_names(self):
        source = 'const a = "kernel void a() {}"; const b = "kernel void b() {}";'
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            self.load(source)
        self.assertEqual(load_metal_source(self.path, zig_symbol='b'), 'kernel void b() {}')
        with self.assertRaisesRegex(ValueError, 'no matching'):
            load_metal_source(self.path, zig_symbol='absent')
        duplicate = 'const A = struct { const shader = "kernel void a() {}"; };\n' + \
                    'const B = struct { const shader = "kernel void b() {}"; };'
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            self.load(duplicate, zig_symbol='shader')

    def test_explicit_selection_supports_headerless_and_nonmetal_embed_extension(self):
        self.assertEqual(self.load('const body = "out[tid] = in[tid];";', zig_symbol='body'),
                         'out[tid] = in[tid];')
        (self.root / 'body.txt').write_text('out[tid] = in[tid];')
        self.assertEqual(self.load('const body = @embedFile("body.txt");', zig_symbol='body'),
                         'out[tid] = in[tid];')

    def test_expressions_and_invalid_escapes_are_not_partially_extracted(self):
        expressions = ['"kernel void copy() {}" ++ suffix', 'makeShader()',
                       '@embedFile(path)', '@embedFile("copy.metal") ++ suffix',
                       '@embedFile("copy.metal", "extra")', '@embedFile("copy.metal",,)',
                       '@embedFile("copy" ++ ".metal",)', '@embedFile(path,)',
                       r'"bad\q"', r'"bad\u{d800}"', r'"bad\u{110000}"', r'"bad\xFF"',
                       r'"bad\u{00000000dfff}"', r'"bad\u{00000000110000}"',
                       r'"bad\u{123456789abcdef}"', r'"bad\u{}"', r'"bad\u{xyz}"']
        for expression in expressions:
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                self.load('const shader = ' + expression + ';', zig_symbol='shader')
        with self.assertRaises(FileNotFoundError):
            self.load('const shader = @embedFile("missing.metal");')
        with self.assertRaisesRegex(ValueError, 'no matching'):
            self.load('const shader = makeShader();')

    def test_direct_metal_is_unchanged_and_rejects_zig_selector(self):
        path = self.root / 'copy.metal'
        source = b'kernel void copy() {}\r\n'
        path.write_bytes(source)
        self.assertEqual(load_metal_source(path), source.decode())
        with self.assertRaisesRegex(ValueError, '.zig'):
            load_metal_source(path, zig_symbol='shader')

    def test_cli_extraction_errors_are_structured_before_execution(self):
        self.path.write_text('const a = "kernel void a() {}"; const b = "kernel void b() {}";')
        commands = [
            ['analyze', str(self.path), '--offline'],
            ['dossier', '--kernel', str(self.path), '--phase', 'turn2'],
            ['diff-test', '--baseline', str(self.path), '--candidate', str(self.path),
             '--function', 'a', '--output-elements', '1', '--buffer-elements', '{}'],
        ]
        for command in commands:
            with self.subTest(command=command):
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = main(command)
                self.assertEqual(code, 2)
                self.assertIn('ambiguous', json.loads(err.getvalue())['error'])
                self.assertEqual(out.getvalue(), '')


if __name__ == '__main__':
    unittest.main()
