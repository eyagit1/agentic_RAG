"""Offline test setup: repo root on sys.path, and no connection may leave this machine."""

import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_real_connect = socket.socket.connect


def _local_only(self, address):
    host = address[0] if isinstance(address, tuple) else ""
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise OSError(f"network blocked in offline tests: {host}")
    return _real_connect(self, address)


socket.socket.connect = _local_only
