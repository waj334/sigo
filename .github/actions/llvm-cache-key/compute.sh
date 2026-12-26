#!/usr/bin/env bash
set -euo pipefail

LLVM_KEY_VERSION=v2
SYSROOTS_KEY_VERSION=v1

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

case "$kind" in
  host)
    make_args="$host_args"
    # shellcheck disable=SC2086
    cfg $make_args print-llvm-config
    key="llvm-${LLVM_KEY_VERSION}-${runner_os}-${runner_arch}-${llvm_sha:0:12}-${cfg_hash}"
    path=build/llvm/install ;;
  cross-llvm)
    [ -n "$target" ] || { echo "::error::cross-llvm needs a target" >&2; exit 1; }
    make_args=""
    cfg TARGET="$target" print-llvm-config
    key="llvm-cross-${LLVM_KEY_VERSION}-${target}-${llvm_sha:0:12}-${cfg_hash}"
    path="build/cross/${target}/llvm-install" ;;
  toolchain)
    [ -n "$target" ] || { echo "::error::toolchain needs a target" >&2; exit 1; }
    case "$target" in
      windows-*) make_args="" ;;
      *)         make_args="$host_args" ;;
    esac
    # shellcheck disable=SC2086
    cfg TARGET="$target" $make_args print-toolchain-config
    key="toolchain-${LLVM_KEY_VERSION}-${runner_os}-${target}-${llvm_sha:0:12}-${cfg_hash}"
    path="build/toolchain/${target}/install" ;;
  sysroots)
    # macOS sysroots use SYSROOT_CC from setup-build-host.
    case "$runner_os" in
      Linux) make_args="$host_args" ;;
      *)     make_args="" ;;
    esac
    # Tree/commit IDs cover the sources; sysroot.mk the build flags.
    inputs=$( { git ls-tree HEAD thirdparty/picolibc thirdparty/lwip thirdparty/mbedtls \
                  thirdparty/llvm-project thirdparty/lwip-build thirdparty/mbedtls-build; \
                cat sysroot.mk; } | shasum -a 256 | cut -c1-16)
    key="sysroots-${SYSROOTS_KEY_VERSION}-${runner_os}-${runner_arch}-${inputs}"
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
