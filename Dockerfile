################################  Docker build stageÂ 1
FROM ros:noetic-robot-focal AS ros1

# install ros packages
RUN mkdir -p /tmp && chmod 1777 /tmp && \
    apt-get update && \
    apt-get install -y --no-install-recommends libyaml-cpp0.6 ros-noetic-desktop-full=1.5.0-1* wget \
        ros-noetic-common-tutorials ros-noetic-visualization-tutorials ros-noetic-urdf-tutorial && \
    apt-get install -y --no-install-recommends --reinstall \
        libboost-program-options1.71.0 libboost-chrono1.71.0 && \
    rm -rf /var/lib/apt/lists/*

#prep to copy 20.04 libraries required on 22.04 for ros1_bridge
RUN wget http://ports.ubuntu.com/pool/universe/p/poco/libpocofoundation62_1.9.2-3ubuntu3_arm64.deb && \
    apt-get install -y ./libpocofoundation62_1.9.2-3ubuntu3_arm64.deb && \
    rm ./libpocofoundation62_1.9.2-3ubuntu3_arm64.deb && \
    rm -rf /var/lib/apt/lists/*

RUN cd /usr/lib/aarch64-linux-gnu && \
    tar --create --file=/tmp/libraries.tar \
        libboost* \
        libicudata.so.66* \
        libicuio.so.66* \
        libicuuc.so.66* \
        libtinyxml2.so.6* \
        libyaml-cpp.so.0.6* \
        libicutest.so.66* \
        libbz2.so.1.0* \
        libicui18n.so.66* \
        libicutu.so.66* \
        liblog4cxx.* \
        libyaml-0.so.2* \
        libconsole_bridge.so.0.4* \
        libsqlite3.so.0* \
        libPoco*

################################  Docker build stageÂ 2
FROM ultralytics/ultralytics:latest-jetson-jetpack6

# â€” copy ROSÂ 1 tree and libs required to build ros1_bridge â€”
COPY --from=ros1 /opt/ros/noetic /opt/ros/noetic
RUN mkdir -p /tmp && chmod 1777 /tmp
COPY --from=ros1 /tmp/libraries.tar /tmp/libraries.tar
COPY --from=ros1 /usr/include/boost /usr/include/boost

# Extract libraries for ros1_bridge compilation
RUN tar -xf /tmp/libraries.tar -C /usr/lib/aarch64-linux-gnu && \
    rm /tmp/libraries.tar

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8

# ROS Noetic and ros1_bridge require python3.8 bits on 22.04
RUN apt-get update && \
    apt-get install -y software-properties-common curl && \
    add-apt-repository -y ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y python3.8 libpython3.8 libpython3.8-minimal && \
    apt-get upgrade -y --no-install-recommends && \
    rm -rf /var/lib/apt/lists/*

#Learned that ros1_bridge/README.md docs are old and current Humble/22.04 apt/debs are just as good and faster/smaller to install than 'from source'.
#WORKDIR /opt/ros/humble
#RUN mkdir src
#RUN curl -sSL https://raw.githubusercontent.com/ros2/ros2/humble/ros2.repos -o ros2.repos && \
#    vcs import src < ros2.repos
#RUN apt-get update && apt-get upgrade -y

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git gnupg lsb-release \
    python3-pip wget python3-flake8 python3-flake8-blind-except \
    python3-flake8-builtins python3-flake8-class-newline \
    python3-flake8-comprehensions python3-flake8-deprecated \
    python3-flake8-docstrings python3-flake8-import-order \
    python3-flake8-quotes python3-pip python3-pytest \
    python3-pytest-cov python3-pytest-repeat tmux nano && \
    rm -rf /var/lib/apt/lists/*

# More required pip packages
RUN python3 -m pip install -U \
      setuptools==70.0.0 empy==3.3.4 \
      colcon-common-extensions vcstool rosdep osrf_pycommon lark defusedxml jetson-stats
      
      
RUN apt-get update -y && \
    apt-get install -f && \
    apt-get install python3-catkin-pkg python3-rospkg \
    python-empy libgtest-dev python3-netifaces python3-rosdistro -y && \
    apt-get update -y && \
    apt update && apt install python3-dateutil python3-pycryptodome \
    build-essential python3-gnupg -y
#RUN rosdep install --from-paths src --ignore-src -y -r \
#      --rosdistro humble \
#      --skip-keys "python3-catkin-pkg-modules fastcdr rti-connext-dds-6.0.1 urdfdom_headers ignition-math6 ignition-cmake2"
#RUN colcon build --symlink-install --packages-skip ros1_bridge

#We copy ros-noetic-desktop-full=/opt/ros/noetic so will skip ros-core-dev as it removes too many ros2 packages.
#RUN apt-get install -y ros-core-dev && rm -rf /var/lib/apt/lists/*
    #apt-get remove -y python3-catkin-pkg-modules && \

ENV ROS1_INSTALL_PATH=/opt/ros/noetic

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV LD_LIBRARY_PATH=/opt/ros/noetic/lib:$LD_LIBRARY_PATH

################################ Completed ros1_bridge install. Now do final stuff for docker image.
WORKDIR /

ENV ROS1_DISTRO=noetic \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    ROS_MASTER_URI=http://100.71.75.107:11311 \
    ROS_IP=100.108.118.87

COPY ros_entrypoint.sh /ros_entrypoint.sh
RUN chmod +x /ros_entrypoint.sh
ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["bash"]
