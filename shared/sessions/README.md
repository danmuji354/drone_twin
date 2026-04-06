# Shared Sessions

This directory is reserved for durable per-session outputs shared across
simulation, replay, and future dataset tooling.

Expected long-term layout:

- `shared/sessions/<session_id>/telemetry/`
- `shared/sessions/<session_id>/captures/`
- `shared/sessions/<session_id>/metadata/`

Current implementation foundations:

- `session_id` is generated or accepted by config
- outgoing state packets include `session_id`
- the live bridge can create the session directory structure
- metadata and streamed telemetry can be written without redesigning the packet
  format later

Future additions can safely extend each session with:

- camera RGB/depth/mask captures
- replay manifests
- seed manifests
- scenario definitions
- fault schedules
- label exports
