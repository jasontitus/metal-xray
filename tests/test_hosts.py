"""Machine-specific hosts are configured, never hard-coded."""
from __future__ import annotations

import os
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from metal_xray import hosts
from metal_xray.chip_profiles import CHIP_PROFILES, resolve_chip_profile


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

    def test_source_has_no_private_network_addresses(self) -> None:
        root = Path(__file__).resolve().parents[1] / "src"
        private = re.compile(r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
        offenders = [str(path) for path in root.rglob("*") if path.is_file()
                     and path.suffix in {".py", ".mm", ".h", ".cpp", ".zig", ".metal", ".sh"}
                     and private.search(path.read_text(encoding="utf-8", errors="replace"))]
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
