"""Minimal PX4 SITL integration foothold for the drone twin project."""

from px4.contracts import Controller6DoFState, PositionYawTarget, Px4Raw6DoFState, VelocityYawReference
from px4.command_interface import Px4CommandInterface
from px4.connection import Px4ConnectionConfig, connect_system, load_px4_connection_config, wait_for_connection
from px4.output_adapter import Px4VelocityNedYawCommand, adapt_velocity_reference_to_px4
from px4.state_adapter import adapt_px4_state_to_controller
from px4.state_interface import BasicPx4State, read_basic_state, read_px4_6dof_state, wait_for_local_position_estimate

__all__ = [
    "BasicPx4State",
    "Controller6DoFState",
    "PositionYawTarget",
    "Px4CommandInterface",
    "Px4ConnectionConfig",
    "Px4Raw6DoFState",
    "Px4VelocityNedYawCommand",
    "VelocityYawReference",
    "adapt_px4_state_to_controller",
    "adapt_velocity_reference_to_px4",
    "connect_system",
    "load_px4_connection_config",
    "read_basic_state",
    "read_px4_6dof_state",
    "wait_for_connection",
    "wait_for_local_position_estimate",
]
