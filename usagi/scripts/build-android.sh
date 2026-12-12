#!/usr/bin/env bash
# Build libusagi.so (Vulkan 1.1+ / AAudio) for Android ABIs and package APK.
#
# Prerequisites on your host machine:
#   1. Rust toolchains:
#        rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android
#   2. cargo-ndk:
#        cargo install cargo-ndk
#   3. Android NDK (API 26+) with ANDROID_NDK_HOME set, plus Android SDK + Gradle.
#
# Usage:
#   ./scripts/build-android.sh                 # builds arm64-v8a + armeabi-v7a + x86_64 debug APK
#   ./scripts/build-android.sh release         # builds release APK
#   ./scripts/build-android.sh debug examples/snake  # bundles custom game project into APK assets

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-debug}"
GAME_PATH="${2:-}"
JNI_DIR="$ROOT_DIR/android/app/src/main/jniLibs"
ASSETS_DIR="$ROOT_DIR/android/app/src/main/assets"

if [ -z "${ANDROID_NDK_HOME:-}" ] && [ -n "${ANDROID_HOME:-}" ]; then
    LATEST_NDK="$(ls -1d "$ANDROID_HOME"/ndk/* 2>/dev/null | sort -V | tail -n 1 || true)"
    if [ -n "$LATEST_NDK" ]; then
        export ANDROID_NDK_HOME="$LATEST_NDK"
    fi
fi

if [ -z "${ANDROID_NDK_HOME:-}" ]; then
    echo "error: ANDROID_NDK_HOME is not set (install Android NDK r26+ via sdkmanager or Android Studio)" >&2
    exit 1
fi

if ! command -v cargo-ndk >/dev/null 2>&1; then
    echo "error: cargo-ndk is not installed (run: cargo install cargo-ndk)" >&2
    exit 1
fi

# Optionally pack a game into assets/game.usagi using host usagi binary
if [ -n "$GAME_PATH" ]; then
    echo "[usagi-android] Bundling game from $GAME_PATH -> $ASSETS_DIR/game.usagi"
    mkdir -p "$ASSETS_DIR"
    rm -f "$ASSETS_DIR/main.lua"
    cargo run --manifest-path "$ROOT_DIR/Cargo.toml" -- export "$GAME_PATH" --target bundle -o "$ASSETS_DIR/game.usagi"
fi

CARGO_FLAGS=()
GRADLE_TASK="assembleDebug"
if [ "$MODE" = "release" ]; then
    CARGO_FLAGS+=(--release)
    GRADLE_TASK="assembleRelease"
fi

echo "[usagi-android] Compiling libusagi.so (Vulkan + AAudio) with cargo-ndk (platform 26)..."
mkdir -p "$JNI_DIR"
(
    cd "$ROOT_DIR"
    cargo ndk \
        -t arm64-v8a \
        -t armeabi-v7a \
        -t x86_64 \
        --platform 26 \
        -o "$JNI_DIR" \
        build --lib "${CARGO_FLAGS[@]}"
)

echo "[usagi-android] Native libraries built:"
find "$JNI_DIR" -name 'libusagi.so' -exec ls -lh {} +

if command -v gradle >/dev/null 2>&1; then
    echo "[usagi-android] Building APK via gradle $GRADLE_TASK..."
    (cd "$ROOT_DIR/android" && gradle "$GRADLE_TASK")
elif [ -x "$ROOT_DIR/android/gradlew" ]; then
    echo "[usagi-android] Building APK via ./gradlew $GRADLE_TASK..."
    (cd "$ROOT_DIR/android" && ./gradlew "$GRADLE_TASK")
else
    echo "[usagi-android] libusagi.so is ready in android/app/src/main/jniLibs/."
    echo "[usagi-android] Open $ROOT_DIR/android in Android Studio (or run gradle $GRADLE_TASK) to build the APK."
fi
