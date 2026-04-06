"""Shared bridge-side contracts and configuration helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4


DRONE_STATE_SCHEMA_VERSION = "drone_state.v1"
SIM_TO_UNREAL_COORDINATE_MODE = "sim_zup_rhs_y_left_to_ue_zup_lhs_y_right_v1"
DEFAULT_UNREAL_UDP_HOST = "127.0.0.1"
DEFAULT_UNREAL_UDP_PORT = 9900
DEFAULT_STREAM_RATE_HZ = 30.0
DEFAULT_STALE_TIMEOUT_S = 0.25


def _detect_default_session_root() -> Path:
    explicit_root = os.environ.get("DRONE_TWIN_SESSION_ROOT")
    if explicit_root:
        return Path(explicit_root)

    current_file = Path(__file__).resolve()
    candidates = [
        current_file.parents[3] / "shared" / "sessions",
        current_file.parents[2] / "shared" / "sessions",
        Path("/workspace/shared/sessions"),
    ]
    for candidate in candidates:
        if candidate.exists() or candidate.parent.exists():
            return candidate
    return candidates[0]


DEFAULT_SESSION_ROOT = _detect_default_session_root()


@dataclass(frozen=True)
class PoseState:
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float


@dataclass(frozen=True)
class TwistState:
    vx: float
    vy: float
    vz: float
    p: float
    q: float
    r: float


@dataclass(frozen=True)
class HealthState:
    lambda_1: float
    lambda_2: float
    lambda_3: float
    lambda_4: float


@dataclass(frozen=True)
class BiasState:
    d_phi: float
    d_theta: float


@dataclass(frozen=True)
class DroneStatePacket:
    schema_version: str
    session_id: str
    t_sim: float
    frame: int
    pose: PoseState
    twist: TwistState
    health: HealthState | None = None
    bias: BiasState | None = None

    def to_dict(self) -> dict[str, Any]:
        packet = asdict(self)
        if self.health is None:
            packet.pop("health", None)
        if self.bias is None:
            packet.pop("bias", None)
        return packet

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), sort_keys=True)


@dataclass(frozen=True)
class BridgeConfig:
    enabled: bool = False
    host: str = DEFAULT_UNREAL_UDP_HOST
    port: int = DEFAULT_UNREAL_UDP_PORT
    stream_rate_hz: float = DEFAULT_STREAM_RATE_HZ
    coordinate_mode: str = SIM_TO_UNREAL_COORDINATE_MODE
    session_id: str | None = None
    session_root: Path = DEFAULT_SESSION_ROOT
    record_telemetry: bool = True
    pace_realtime: bool = True
    stale_timeout_s: float = DEFAULT_STALE_TIMEOUT_S

    @classmethod
    def from_json_file(cls, path: str | Path) -> "BridgeConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        normalized = dict(data)
        if "session_root" in normalized:
            normalized["session_root"] = Path(normalized["session_root"])
        return cls(**normalized)

    def resolve_session_id(self, fallback_label: str = "live") -> str:
        if self.session_id:
            return self.session_id
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        suffix = uuid4().hex[:6]
        safe_label = fallback_label.replace(" ", "_")
        return f"{timestamp}_{safe_label}_{suffix}"


@dataclass(frozen=True)
class SessionPaths:
    session_id: str
    root: Path
    telemetry_dir: Path
    captures_dir: Path
    metadata_dir: Path

    @classmethod
    def create(cls, session_root: Path, session_id: str) -> "SessionPaths":
        root = session_root / session_id
        paths = cls(
            session_id=session_id,
            root=root,
            telemetry_dir=root / "telemetry",
            captures_dir=root / "captures",
            metadata_dir=root / "metadata",
        )
        paths.ensure_exists()
        return paths

    def ensure_exists(self) -> None:
        self.telemetry_dir.mkdir(parents=True, exist_ok=True)
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
