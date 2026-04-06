FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Etc/UTC \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    ROS_DISTRO=humble \
    ROS_ROOT=/opt/ros/humble

SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    gnupg2 \
    locales \
    lsb-release \
    software-properties-common \
    tzdata \
    && locale-gen en_US.UTF-8 \
    && update-locale LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo "${UBUNTU_CODENAME}") main" \
    > /etc/apt/sources.list.d/ros2.list

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    ant \
    bash-completion \
    build-essential \
    cmake \
    gcc \
    g++ \
    genromfs \
    geographiclib-tools \
    git \
    libeigen3-dev \
    libgeographic-dev \
    libgstreamer-plugins-base1.0-dev \
    libgstreamer1.0-dev \
    libprotobuf-dev \
    libssl-dev \
    libxml2-dev \
    ninja-build \
    openjdk-17-jdk-headless \
    pkg-config \
    protobuf-compiler \
    python3 \
    python3-argcomplete \
    python3-colcon-common-extensions \
    python3-dev \
    python3-empy \
    python3-jinja2 \
    python3-jsonschema \
    python3-kconfiglib \
    python3-lark \
    python3-pip \
    python3-rosdep \
    python3-serial \
    python3-setuptools \
    python3-toml \
    python3-vcstool \
    python3-wheel \
    python3-yaml \
    python-is-python3 \
    ros-dev-tools \
    ros-humble-ros-base \
    ros-humble-rmw-cyclonedds-cpp \
    ros-humble-xacro \
    unzip \
    wget \
    zip \
    && sim_packages=() \
    && if apt-cache show gazebo11 >/dev/null 2>&1; then \
        sim_packages+=(gazebo11 libgazebo11-dev); \
      fi \
    && if apt-cache show ros-humble-gazebo-ros-pkgs >/dev/null 2>&1; then \
        sim_packages+=(ros-humble-gazebo-plugins ros-humble-gazebo-ros-pkgs); \
      elif apt-cache show ros-humble-ros-gz >/dev/null 2>&1; then \
        sim_packages+=(ros-humble-ros-gz ros-humble-ros-gz-bridge ros-humble-ros-gz-sim); \
      fi \
    && if [ ${#sim_packages[@]} -gt 0 ]; then \
        apt-get install -y --no-install-recommends "${sim_packages[@]}"; \
      fi \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt

RUN python3 -m pip install --no-cache-dir --upgrade pip \
    && python3 -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

WORKDIR /workspace
COPY . /workspace

RUN mkdir -p /workspace/data/logs /workspace/data/configs /workspace/src/ros2_ws/src

CMD ["/bin/bash"]
