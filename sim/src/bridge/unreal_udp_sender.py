"""UDP transport for one-way state streaming to Unreal."""

from __future__ import annotations

import socket

from bridge.contracts import BridgeConfig, DroneStatePacket


class UnrealUdpSender:
    """Send canonical state packets to Unreal at a decimated stream rate."""

    def __init__(self, config: BridgeConfig) -> None:
        if config.stream_rate_hz <= 0.0:
            raise ValueError("stream_rate_hz must be positive")
        self.config = config
        self._target = (config.host, config.port)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setblocking(False)
        self._stream_period_s = 1.0 / config.stream_rate_hz
        self._next_send_t_sim: float | None = None

    def should_send(self, t_sim: float) -> bool:
        if self._next_send_t_sim is None:
            self._next_send_t_sim = t_sim
        return t_sim >= (self._next_send_t_sim - 1e-12)

    def send_if_due(self, packet: DroneStatePacket) -> bool:
        if not self.should_send(packet.t_sim):
            return False
        payload = packet.to_json().encode("utf-8")
        try:
            self._socket.sendto(payload, self._target)
        except BlockingIOError:
            return False
        if self._next_send_t_sim is None:
            self._next_send_t_sim = packet.t_sim
        self._next_send_t_sim += self._stream_period_s
        return True

    def close(self) -> None:
        self._socket.close()
