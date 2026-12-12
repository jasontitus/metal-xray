"""Machine-specific hosts are configured, never hard-coded."""
from __future__ import annotations

import os
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from cpu_xray.cpu_profiles import HOST_ALIASES
from metal_xray import hosts
from metal_xray.chip_profiles import CHIP_PROFILES, HOST_TO_CHIP, resolve_chip_profile


class HostConfigurationTests(unittest.TestCase):
    def test_defaults_without_configuration(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            for name in (hosts.WORKER_HOSTS_ENV, hosts.REMOTE_COMPILER_HOSTS_ENV, hosts.HOST_CHIPS_ENV):
                os.environ.pop(name, None)
            self.assertEqual(hosts.worker_hosts(), ("local",))
            self.assertEqual(hosts.remote_compiler_hosts(), ())
            self.assertEqual(hosts.host_chip_map(), {})

    def test_configured_hosts_keep_order_and_drop_blanks_and_duplicates(self) -> None:
        with patch.dict(os.environ, {hosts.WORKER_HOSTS_ENV: " a.local, ,b.local,a.local,local "}):
            self.assertEqual(hosts.worker_hosts(), ("a.local", "b.local", "local"))

    def test_host_chip_map_resolves_configured_hosts(self) -> None:
        with patch.dict(os.environ, {hosts.HOST_CHIPS_ENV: "Box.Local=m4_pro_14c, bad, other=nope"}):
            self.assertIs(resolve_chip_profile("box.local"), CHIP_PROFILES["m4_pro_14c"])
            with self.assertRaisesRegex(ValueError, "unknown chip"):
                resolve_chip_profile("other")
        with patch.dict(os.environ, {hosts.HOST_CHIPS_ENV: ""}):
            with self.assertRaises(ValueError):
                resolve_chip_profile("box.local")
            self.assertIs(resolve_chip_profile("apple9"), CHIP_PROFILES["m4_pro_14c"])

    def test_source_has_no_private_network_addresses_or_personal_hosts(self) -> None:
        self.assertTrue(all(".local" not in k for k in (*HOST_TO_CHIP, *HOST_ALIASES)))
        root = Path(__file__).resolve().parents[1] / "src"
        forbidden = re.compile(
            r"(?:\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|169\.254|"
            r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d{1,3}\.\d{1,3}\b|"
            r"\b(?!threading\.local\b)[A-Za-z0-9_-]+\.local\b|"
            r"/(?:Users|home)/[A-Za-z0-9_.-]+)"
        )
        offenders = [str(path) for path in root.rglob("*") if path.is_file()
                     and path.suffix in {".py", ".c", ".mm", ".h", ".cpp", ".zig", ".metal", ".sh"}
                     and forbidden.search(path.read_text(encoding="utf-8", errors="replace"))]
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
