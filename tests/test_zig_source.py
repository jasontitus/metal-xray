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
                       r'"bad\q"', r'"bad\u{d800}"', r'"bad\u{110000}"', r'"bad\xFF"']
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
