"""Machine-specific hosts come from the environment, never from the source.

- ``METAL_XRAY_WORKER_HOSTS``: ordered, comma-separated GPU worker hosts for
  ``diff-test`` / ``worker-status`` (``local`` means this machine). Default: ``local``.
- ``METAL_XRAY_REMOTE_COMPILER_HOSTS``: comma-separated SSH hosts that may run
  ``xcrun metal`` when it is unavailable locally. Default: none (local only).
  ``METAL_XRAY_COMPILER_HOST`` still pins a single compiler host.
- ``METAL_XRAY_HOST_CHIPS``: ``host=chip_profile`` pairs, comma-separated, so a
  host name resolves to a chip profile (e.g. ``m4-mini.local=m4_pro_14c``).
"""
from __future__ import annotations

import os

WORKER_HOSTS_ENV = "METAL_XRAY_WORKER_HOSTS"
REMOTE_COMPILER_HOSTS_ENV = "METAL_XRAY_REMOTE_COMPILER_HOSTS"
HOST_CHIPS_ENV = "METAL_XRAY_HOST_CHIPS"


def configured_hosts(env_name: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Comma-separated hosts from ``env_name``, in order and without duplicates."""
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return tuple(default)
    hosts: list[str] = []
    for item in raw.split(","):
        host = item.strip()
        if host and host not in hosts:
            hosts.append(host)
    return tuple(hosts)


def worker_hosts() -> tuple[str, ...]:
    return configured_hosts(WORKER_HOSTS_ENV, ("local",))


def remote_compiler_hosts() -> tuple[str, ...]:
    return configured_hosts(REMOTE_COMPILER_HOSTS_ENV)


def host_chip_map() -> dict[str, str]:
    """``METAL_XRAY_HOST_CHIPS`` as ``{lower-case host: chip profile id}``."""
    mapping: dict[str, str] = {}
    for item in (os.environ.get(HOST_CHIPS_ENV) or "").split(","):
        host, sep, chip = item.partition("=")
        if sep and host.strip() and chip.strip():
            mapping[host.strip().lower()] = chip.strip().lower()
    return mapping
