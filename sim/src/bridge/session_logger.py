"""Session-aware telemetry logging for replay-ready outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bridge.contracts import DroneStatePacket


class TelemetryJsonlWriter:
    """Write streamed packets to JSONL for replay and debugging."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8")

    def write_packet(self, packet: DroneStatePacket) -> None:
        self._handle.write(packet.to_json())
        self._handle.write("\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def write_session_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
