#!/usr/bin/env bash
set -euo pipefail

LLVM_KEY_VERSION=v2
SYSROOTS_KEY_VERSION=v2

kind="${KEY_KIND:-host}"
target="${KEY_TARGET:-}"
runner_os="${KEY_RUNNER_OS:-${RUNNER_OS:-}}"
runner_arch="${KEY_RUNNER_ARCH:-${RUNNER_ARCH:-}}"
quiet="${KEY_QUIET:-0}"

case "$runner_os" in
  Linux) host_goos=linux ;;
  macOS) host_goos=darwin ;;
  *) echo "::error::unsupported RUNNER_OS '$runner_os'" >&2; exit 1 ;;
esac

case "$runner_arch" in
  X64)   host_goarch=amd64 ;;
  ARM64) host_goarch=arm64 ;;
  *) echo "::error::unsupported RUNNER_ARCH '$runner_arch'" >&2; exit 1 ;;
esac

llvm_sha=$(git ls-tree HEAD thirdparty/llvm-project | awk '{print $3}')

# cfg <make args...>: sets cfg_hash to the hash of the configure
# command make would run, and logs that command unless KEY_QUIET=1.
cfg() {
  local out
  out=$(make -s HOST_GOOS="$host_goos" HOST_GOARCH="$host_goarch" "$@") || {
    echo "::error::make -s $* failed" >&2
    exit 1
  }
  # macOS builds bake the minimum OS version into every object file.
  if [ "$runner_os" = macOS ]; then
    out="${out} MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET:-}"
  fi
  if [ "$quiet" != "1" ]; then
    echo "::group::${kind} configuration" >&2
    echo "$out" >&2
    echo "::endgroup::" >&2
  fi
  cfg_hash=$(printf '%s' "$out" | shasum -a 256 | cut -c1-16)
}

# Linux builds with the distro clang and lld; macOS with Xcode's clang
# and linker; Windows cross builds with llvm-mingw (set by cross.mk).
case "$runner_os" in
  Linux) host_args="CC=clang CXX=clang++ LD=lld" ;;
  *)     host_args="CC=clang CXX=clang++" ;;
esac

# Linux cross-builds of Darwin targets use osxcross + MacOSX15.5-open-sdk at
# /opt/osxcross (see .github/actions/setup-osxcross). Passing the pinned
# osxcross layout here keeps cache keys identical whether computed in the
# ubuntu-24.04 plan job (before osxcross is installed) or on ubuntu-24.04-arm.
osxcross_cfg_args="OSXCROSS_ROOT=/opt/osxcross OSXCROSS_TARGET=darwin24.5 OSXCROSS_SDK=/opt/osxcross/SDK/MacOSX15.5.sdk"

case "$kind" in
  host)
    make_args="$host_args"
    # shellcheck disable=SC2086
    cfg $make_args print-llvm-config
    key="llvm-${LLVM_KEY_VERSION}-${runner_os}-${runner_arch}-${llvm_sha:0:12}-${cfg_hash}"
    path=build/llvm/install ;;
  cross-llvm)
    [ -n "$target" ] || { echo "::error::cross-llvm needs a target" >&2; exit 1; }
    case "$target" in
      darwin-*)
        make_args="OSXCROSS_ROOT=/opt/osxcross"
        # shellcheck disable=SC2086
        cfg TARGET="$target" $osxcross_cfg_args print-llvm-config ;;
      *)
        make_args=""
        cfg TARGET="$target" print-llvm-config ;;
    esac
    key="llvm-cross-${LLVM_KEY_VERSION}-${target}-${llvm_sha:0:12}-${cfg_hash}"
    path="build/cross/${target}/llvm-install" ;;
  toolchain)
    [ -n "$target" ] || { echo "::error::toolchain needs a target" >&2; exit 1; }
    case "$runner_os:$target" in
      *:windows-*)
        make_args=""
        cfg TARGET="$target" print-toolchain-config ;;
      Linux:darwin-*)
        make_args="OSXCROSS_ROOT=/opt/osxcross"
        # shellcheck disable=SC2086
        cfg TARGET="$target" $osxcross_cfg_args print-toolchain-config ;;
      *)
        make_args="$host_args"
        # shellcheck disable=SC2086
        cfg TARGET="$target" $make_args print-toolchain-config ;;
    esac
    key="toolchain-${LLVM_KEY_VERSION}-${runner_os}-${target}-${llvm_sha:0:12}-${cfg_hash}"
    path="build/toolchain/${target}/install" ;;
  sysroots)
    # Bare-metal target sysroots are host-OS agnostic: build once on x64 Linux
    # and reuse the same cache entry across Linux, Windows, and macOS releases.
    make_args="CC=clang CXX=clang++ LD=lld"
    # Tree/commit IDs cover the sources; sysroot.mk the build flags.
    inputs=$( { git ls-tree HEAD thirdparty/picolibc thirdparty/lwip thirdparty/mbedtls \
                  thirdparty/llvm-project thirdparty/lwip-build thirdparty/mbedtls-build; \
                cat sysroot.mk; } | shasum -a 256 | cut -c1-16)
    key="sysroots-${SYSROOTS_KEY_VERSION}-Linux-X64-${inputs}"
    path=sysroots ;;
  *)
    echo "::error::unknown kind '$kind'" >&2; exit 1 ;;
esac

if [ -n "${GITHUB_OUTPUT:-}" ] && [ "${KEY_WRITE_GITHUB_OUTPUT:-0}" = "1" ]; then
  {
    echo "key=${key}"
    echo "path=${path}"
    echo "make-args=${make_args}"
  } >> "$GITHUB_OUTPUT"
  echo "${kind} cache: ${key} -> ${path}"
else
  printf '%s\n' "$key"
fi
