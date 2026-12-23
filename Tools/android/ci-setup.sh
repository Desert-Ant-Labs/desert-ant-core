#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  free-disk)
    sudo rm -rf /usr/share/dotnet /opt/ghc /usr/local/.ghcup \
                /opt/hostedtoolcache/CodeQL /usr/local/lib/node_modules \
                /opt/hostedtoolcache/go /opt/hostedtoolcache/PyPy /opt/hostedtoolcache/Ruby \
                /usr/local/share/powershell /usr/local/share/chromium /usr/local/share/boost \
                /opt/microsoft /opt/google /opt/az /usr/share/az_* /usr/local/julia* \
                /usr/share/swift /usr/share/miniconda /usr/local/share/vcpkg \
                /usr/lib/google-cloud-sdk /opt/pipx || true
    sudo docker image prune --all --force || true
    df -h /
    ;;
  java)
    # sdkmanager reads JAVA_HOME before PATH, and recent command-line tools require Java 17+.
    version=$(sed -n 's/^toolchainVersion=//p' gradle/gradle-daemon-jvm.properties)
    if command -v mise > /dev/null; then
        mise install -q "java@temurin-$version"
        java_home=$(mise where "java@temurin-$version")
    else
        hosted_java_home="JAVA_HOME_${version}_X64"
        java_home=${!hosted_java_home:?"Set $hosted_java_home or install mise"}
    fi
    echo "JAVA_HOME=$java_home" >> "$GITHUB_ENV"
    echo "$java_home/bin" >> "$GITHUB_PATH"
    ;;
  maven-mirror)
    init_dir=${GRADLE_USER_HOME:-$HOME/.gradle}/init.d
    mkdir -p "$init_dir"
    cp Tools/android/maven-mirror.init.gradle.kts "$init_dir/"
    ;;
  kvm)
    echo 'KERNEL=="kvm", GROUP="kvm", MODE="0666", OPTIONS+="static_node=kvm"' | sudo tee /etc/udev/rules.d/99-kvm4all.rules
    sudo udevadm control --reload-rules
    sudo udevadm trigger --name-match=kvm
    ;;
  *)
    echo "Usage: $0 {free-disk|java|maven-mirror|kvm}" >&2
    exit 2
    ;;
esac
