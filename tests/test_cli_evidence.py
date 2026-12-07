"""User-visible CLI failures must not claim usable optimization evidence."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from metal_xray.cli import main


class EvidenceCommandTests(unittest.TestCase):
    def invoke(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_unknown_chip_does_not_analyze_another_device(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "copy.metal"
            source.write_text("kernel void copy() {}\n")
            code, _, error = self.invoke([
                "analyze", str(source), "--chip", "not-a-real-chip", "--offline",
            ])
        self.assertEqual(code, 2)
        self.assertFalse(json.loads(error)["ok"])
        self.assertIn("not-a-real-chip", error)

    def test_source_dossier_requires_a_source(self):
        code, _, error = self.invoke(["dossier", "--phase", "turn2"])
        self.assertEqual(code, 2)
        self.assertIn("--kernel", json.loads(error)["error"])

    def test_empty_chip_selection_is_a_structured_error(self):
        code, _, error = self.invoke([
            "dossier", "--phase", "turn1", "--chips", " , ",
        ])
        self.assertEqual(code, 2)
        self.assertIn("chip", json.loads(error)["error"])

    def test_nonobject_counter_request_cannot_reach_runner(self):
        code, _, error = self.invoke(["counters", "[]"])
        self.assertEqual(code, 2)
        self.assertIn("JSON object", json.loads(error)["error"])

    def test_nonobject_abba_request_is_a_structured_failure(self):
        code, output, error = self.invoke(["abba", "[]"])
        self.assertEqual(code, 2)
        result = json.loads(error or output)
        self.assertFalse(result["ok"])
        self.assertIn("object", result["error"])

    def test_experiment_rejects_unsupported_manifest_version(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps({"version": 999}))
            code, output, error = self.invoke([
                "experiment", str(manifest),
                "--output", str(Path(directory) / "bundle"),
            ])
        self.assertEqual(code, 2)
        result = json.loads(error or output)
        self.assertIsNone(result.get("accepted_candidate"))
        self.assertFalse(result.get("ok", False))


if __name__ == "__main__":
    unittest.main()
