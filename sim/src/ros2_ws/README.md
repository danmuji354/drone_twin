# ROS 2 Workspace

This directory is the ROS 2 workspace root used inside the container.

- Source tree for packages: `src/ros2_ws/src`
- Expected ROS 2 workflow inside the container:
  - `cd /workspace/src/ros2_ws`
  - `source /opt/ros/humble/setup.bash`
  - `colcon build`
  - `source install/setup.bash`

The workspace is kept inside the bind-mounted `src` tree so ROS packages, launch files, and simulation assets remain editable from the host while the runtime environment stays fully containerized.
