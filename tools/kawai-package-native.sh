#!/usr/bin/env bash
set -euo pipefail

# kawai-package-native.sh — Package the bazel-built LiteRT-LM native libraries
# for distribution as a kawai native release asset (published by
# .github/workflows/kawai-native-release.yml in this always-public fork).
#
# Usage:
#   tools/kawai-package-native.sh <platform> [out-dir]
#
# Platforms:
#   macos-arm64      native-macos-arm64.tar.gz
#   linux-x86_64     native-linux-x86_64.tar.gz
#   windows-x86_64   native-windows-x86_64.zip
#   android-arm64    native-android-arm64.tar.gz
#
# Inputs are the bazel outputs already built in vendor/LiteRT-LM:
#   //c:litert-lm            → c/liblitert-lm.{dylib,so,dll} + litert-lm.lib
#   //omni/c:litert-omni     → omni/c/liblitert-omni.{dylib,so,dll}
# plus the companion libraries in prebuilt/<platform>/.
#
# The layout mirrors what kawai extracts into cognee-litert-lm/native/:
#   desktop archives carry files at the archive root;
#   android carries an aarch64-linux-android/ directory.
#
# Set BAZEL_BIN to the directory reported by `bazel info bazel-bin` when the
# workspace bazel-bin symlink is not usable (Windows --output_base builds).

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENDOR_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PREBUILT_ROOT="$VENDOR_DIR/prebuilt"
BZ_BIN="${BAZEL_BIN:-$VENDOR_DIR/bazel-bin}"

PLATFORM="${1:-}"
OUT_DIR="${2:-$REPO_DIR/dist}"

case "$PLATFORM" in
  macos-arm64|linux-x86_64|windows-x86_64|android-arm64) ;;
  *)
    echo "usage: $0 <macos-arm64|linux-x86_64|windows-x86_64|android-arm64> [out-dir]" >&2
    exit 2
    ;;
esac

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

require_file() {
  [ -s "$1" ] || fail "missing or empty: $1"
}

require_dir() {
  [ -d "$1" ] || fail "missing directory: $1"
}

# Canonicalize to an absolute path: the tar commands below run from inside
# $STAGE, so a relative $asset ("dist/native-....tar.gz") cannot be found.
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/litert-native.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

require_file "$VENDOR_DIR/WORKSPACE"

case "$PLATFORM" in
  macos-arm64)
    require_file "$BZ_BIN/c/liblitert-lm.dylib"
    require_file "$BZ_BIN/omni/c/liblitert-omni.dylib"
    require_dir "$PREBUILT_ROOT/macos_arm64"

    cp "$BZ_BIN/c/liblitert-lm.dylib" "$STAGE/"
    cp "$BZ_BIN/omni/c/liblitert-omni.dylib" "$STAGE/"
    install_name_tool -id @rpath/liblitert-lm.dylib "$STAGE/liblitert-lm.dylib"
    install_name_tool -id @rpath/liblitert-omni.dylib "$STAGE/liblitert-omni.dylib"

    shopt -s nullglob
    companions=("$PREBUILT_ROOT/macos_arm64"/*.dylib)
    shopt -u nullglob
    [ ${#companions[@]} -gt 0 ] || fail "no companion .dylib files in $PREBUILT_ROOT/macos_arm64"
    for src in "${companions[@]}"; do
      cp "$src" "$STAGE/"
    done

    # Strip bazel-output rpaths (they do not exist outside the build tree)
    # and add the app-bundle rpath. Done for every dylib in the set.
    for lib in "$STAGE"/*.dylib; do
      while IFS= read -r rpath; do
        [ -n "$rpath" ] || continue
        install_name_tool -delete_rpath "$rpath" "$lib" 2>/dev/null || true
      done < <(otool -l "$lib" \
        | sed -n 's/^ *path \(.*\) (offset [0-9]*)$/\1/p' \
        | grep '_solib' || true)
      install_name_tool -add_rpath '@loader_path/../Frameworks' "$lib" 2>/dev/null || true
    done

    # Every dynamic dependency must resolve beside the library in the archive.
    for lib in "$STAGE/liblitert-lm.dylib" "$STAGE/liblitert-omni.dylib"; do
      while IFS= read -r dep; do
        case "$dep" in
          @rpath/*)
            name="${dep#@rpath/}"
            [ -s "$STAGE/$name" ] || fail "$(basename "$lib") depends on $dep, which is not in the archive"
            ;;
          @loader_path/*)
            name="${dep#@loader_path/}"
            [ -s "$STAGE/$name" ] || fail "$(basename "$lib") depends on $dep, which is not in the archive"
            ;;
        esac
      done < <(otool -L "$lib" | tail -n +2 | awk '{print $1}')
    done

    codesign -f -s - "$STAGE"/*.dylib

    asset="$OUT_DIR/native-macos-arm64.tar.gz"
    rm -f "$asset"
    (cd "$STAGE" && COPYFILE_DISABLE=1 tar -czf "$asset" -- *.dylib)
    [ -s "$asset" ] || fail "failed to create $asset"
    echo "packaged $asset"
    ;;

  linux-x86_64)
    require_file "$BZ_BIN/c/liblitert-lm.so"
    require_file "$BZ_BIN/omni/c/liblitert-omni.so"
    require_dir "$PREBUILT_ROOT/linux_x86_64"

    cp "$BZ_BIN/c/liblitert-lm.so" "$STAGE/"
    cp "$BZ_BIN/omni/c/liblitert-omni.so" "$STAGE/"

    shopt -s nullglob
    companions=("$PREBUILT_ROOT/linux_x86_64"/*.so)
    shopt -u nullglob
    [ ${#companions[@]} -gt 0 ] || fail "no companion .so files in $PREBUILT_ROOT/linux_x86_64"
    for src in "${companions[@]}"; do
      cp "$src" "$STAGE/"
    done

    asset="$OUT_DIR/native-linux-x86_64.tar.gz"
    rm -f "$asset"
    (cd "$STAGE" && tar -czf "$asset" -- *.so)
    [ -s "$asset" ] || fail "failed to create $asset"
    echo "packaged $asset"
    ;;

  windows-x86_64)
    require_file "$BZ_BIN/c/litert-lm.dll"
    require_file "$BZ_BIN/omni/c/litert-omni.dll"
    require_dir "$PREBUILT_ROOT/windows_x86_64"

    cp "$BZ_BIN/c/litert-lm.dll" "$STAGE/"
    if [ -f "$BZ_BIN/c/litert-lm.if.lib" ]; then
      cp "$BZ_BIN/c/litert-lm.if.lib" "$STAGE/litert-lm.lib"
    else
      require_file "$BZ_BIN/c/litert-lm.lib"
      cp "$BZ_BIN/c/litert-lm.lib" "$STAGE/litert-lm.lib"
    fi
    cp "$BZ_BIN/omni/c/litert-omni.dll" "$STAGE/"

    shopt -s nullglob
    companions=("$PREBUILT_ROOT/windows_x86_64"/*.dll)
    shopt -u nullglob
    [ ${#companions[@]} -gt 0 ] || fail "no companion .dll files in $PREBUILT_ROOT/windows_x86_64"
    for src in "${companions[@]}"; do
      cp "$src" "$STAGE/"
    done

    asset="$OUT_DIR/native-windows-x86_64.zip"
    rm -f "$asset"
    if command -v cygpath >/dev/null 2>&1; then
      stage_win="$(cygpath -w "$STAGE")"
      asset_win="$(cygpath -w "$asset")"
    else
      stage_win="$STAGE"
      asset_win="$asset"
    fi
    powershell.exe -NoProfile -Command "Compress-Archive -Path '${stage_win}\\*' -DestinationPath '${asset_win}' -Force"
    [ -s "$asset" ] || fail "failed to create $asset"
    echo "packaged $asset"
    ;;

  android-arm64)
    require_file "$BZ_BIN/c/liblitert-lm.so"
    require_file "$BZ_BIN/omni/c/liblitert-omni.so"
    require_dir "$PREBUILT_ROOT/android_arm64"

    lib_dir="$STAGE/aarch64-linux-android"
    mkdir -p "$lib_dir"
    cp "$BZ_BIN/c/liblitert-lm.so" "$lib_dir/"
    cp "$BZ_BIN/omni/c/liblitert-omni.so" "$lib_dir/"

    shopt -s nullglob
    companions=("$PREBUILT_ROOT/android_arm64"/*.so)
    shopt -u nullglob
    [ ${#companions[@]} -gt 0 ] || fail "no companion .so files in $PREBUILT_ROOT/android_arm64"
    for src in "${companions[@]}"; do
      cp "$src" "$lib_dir/"
    done

    # bionic resolves DT_VERNEED names against DT_SONAME; a library without
    # the expected soname installs but crashes on System.loadLibrary.
    if command -v readelf >/dev/null 2>&1; then
      check_soname() {
        local path="$1" expected="$2" actual
        actual="$(readelf -d "$path" | sed -n 's/.*(SONAME).*\[\(.*\)\].*/\1/p')"
        [ "$actual" = "$expected" ] \
          || fail "$(basename "$path") has SONAME '$actual', expected '$expected'"
      }
      check_soname "$lib_dir/liblitert-lm.so" "liblitert-lm.so"
      check_soname "$lib_dir/liblitert-omni.so" "liblitert-omni.so"
    fi

    asset="$OUT_DIR/native-android-arm64.tar.gz"
    rm -f "$asset"
    (cd "$STAGE" && tar -czf "$asset" aarch64-linux-android)
    [ -s "$asset" ] || fail "failed to create $asset"
    echo "packaged $asset"
    ;;
esac
