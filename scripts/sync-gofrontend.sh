#!/usr/bin/env bash
set -euo pipefail

# Mirror Go's frontend packages (token, scanner, ast, parser, printer, format,
# constant, types) and their two tiny internal dependencies (internal/goversion,
# internal/types/errors) from a single Go toolchain GOROOT into internal/go/ so
# lexer, parser, AST, formatter, constants, and typechecker always stay
# version-locked.
#
# Usage:
#   ./scripts/sync-gofrontend.sh [GOROOT]

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_GOROOT="${1:-$(go env GOROOT)}"
GO_VERSION="$(go env GOVERSION)"
DEST_ROOT="${REPO_ROOT}/internal/go"
MOD_PREFIX="pkg.si-go.dev/sigo/internal/go"
PATCH_DIR="${REPO_ROOT}/scripts/patches"

if [[ ! -d "${SRC_GOROOT}/src/go/types" ]]; then
  echo "error: invalid GOROOT: ${SRC_GOROOT}" >&2
  exit 1
fi

# Preserve any SiGo-owned standalone files (e.g. cinterop.go, *_test.go) across syncs.
TMP_KEEP="$(mktemp -d)"
trap 'rm -rf "${TMP_KEEP}"' EXIT

preserve_sigo_files() {
  local rel
  if [[ -d "${DEST_ROOT}" ]]; then
    while IFS= read -r -d '' f; do
      rel="${f#${DEST_ROOT}/}"
      mkdir -p "${TMP_KEEP}/$(dirname "${rel}")"
      cp -p "${f}" "${TMP_KEEP}/${rel}"
    done < <(find "${DEST_ROOT}" -type f \( -name 'cinterop*.go' -o -name '*_sigo*.go' \) -print0)
  fi
}

restore_sigo_files() {
  if [[ -d "${TMP_KEEP}" ]]; then
    while IFS= read -r -d '' f; do
      local rel="${f#${TMP_KEEP}/}"
      mkdir -p "${DEST_ROOT}/$(dirname "${rel}")"
      cp -p "${f}" "${DEST_ROOT}/${rel}"
    done < <(find "${TMP_KEEP}" -type f -print0)
  fi
}

copy_pkg() {
  local src_dir="$1"
  local dst_dir="$2"
  mkdir -p "${dst_dir}"
  for f in "${src_dir}"/*.go; do
    [[ -e "${f}" ]] || continue
    local base
    base="$(basename "${f}")"
    # Skip upstream tests and //go:build ignore generator scripts.
    if [[ "${base}" == *_test.go ]]; then
      continue
    fi
    if head -n 5 "${f}" | grep -qE '^//go:build ignore$'; then
      continue
    fi
    cp "${f}" "${dst_dir}/${base}"
  done
}

preserve_sigo_files
rm -rf "${DEST_ROOT}"
mkdir -p "${DEST_ROOT}"

for pkg in token scanner ast parser printer format constant types; do
  copy_pkg "${SRC_GOROOT}/src/go/${pkg}" "${DEST_ROOT}/${pkg}"
done
copy_pkg "${SRC_GOROOT}/src/internal/goversion" "${DEST_ROOT}/internal/goversion"
copy_pkg "${SRC_GOROOT}/src/internal/types/errors" "${DEST_ROOT}/internal/types/errors"

# Rewrite inter-package imports inside internal/go/ so the mirrored frontend is
# completely self-contained and never mixes host stdlib go/* types with internal/go/*.
python3 - "${DEST_ROOT}" "${MOD_PREFIX}" <<'PY'
import pathlib, re, sys

dest_root = pathlib.Path(sys.argv[1])
mod_prefix = sys.argv[2]

replacements = {
    '"go/token"': f'"{mod_prefix}/token"',
    '"go/scanner"': f'"{mod_prefix}/scanner"',
    '"go/ast"': f'"{mod_prefix}/ast"',
    '"go/parser"': f'"{mod_prefix}/parser"',
    '"go/printer"': f'"{mod_prefix}/printer"',
    '"go/format"': f'"{mod_prefix}/format"',
    '"go/constant"': f'"{mod_prefix}/constant"',
    '"go/types"': f'"{mod_prefix}/types"',
    '"internal/goversion"': f'"{mod_prefix}/internal/goversion"',
    '"internal/types/errors"': f'"{mod_prefix}/internal/types/errors"',
}

# Only rewrite quoted import paths on import lines (not inside doc comments or strings).
import_line_re = re.compile(r'^(\s*(?:import\s+)?(?:[._A-Za-z0-9]+\s+)?)("[^"]+")(.*)$')

for go_file in sorted(dest_root.rglob("*.go")):
    lines = go_file.read_text(encoding="utf-8").splitlines(keepends=True)
    in_import_block = False
    changed = False
    out = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("import ("):
            in_import_block = True
            out.append(line)
            continue
        if in_import_block and stripped == ")":
            in_import_block = False
            out.append(line)
            continue
        if in_import_block or stripped.startswith("import "):
            m = import_line_re.match(line)
            if m and m.group(2) in replacements:
                line = f"{m.group(1)}{replacements[m.group(2)]}{m.group(3)}\n"
                changed = True
        out.append(line)
    if changed:
        go_file.write_text("".join(out), encoding="utf-8")
PY

printf '%s\n' "${GO_VERSION}" > "${DEST_ROOT}/GO_VERSION"
restore_sigo_files

# Re-apply versioned SiGo patches if present.
if [[ -d "${PATCH_DIR}" ]]; then
  for p in "${PATCH_DIR}"/go-*.patch; do
    [[ -e "${p}" ]] || continue
    echo "Applying patch $(basename "${p}")..."
    git -C "${REPO_ROOT}" apply "${p}" || git -C "${REPO_ROOT}" apply --3way "${p}"
  done
fi

(cd "${REPO_ROOT}" && go run ./internal/sigofmt/cmd/sigoc-fmt -w "${DEST_ROOT}")

echo "Synced internal/go frontend from ${SRC_GOROOT} (${GO_VERSION})."
echo "Verifying build and tests of ./internal/go/..."
(cd "${REPO_ROOT}" && go test ./internal/go/...)
echo "OK"
