#!/usr/bin/env bash
# Build examples with a ThreadSanitizer sigoc and report data races and
# memory errors in GoIR (the SSA builder's C API calls and the GoIR passes,
# which sigoc runs multithreaded).
#
# Build the sigoc first: make sigo-tsan CC=clang CXX=clang++ (a clang with
# the TSan runtime; LLVM_PREBUILT=1 etc. as for `make sigo`).
#
# LLVM and MLIR are not instrumented, so TSan misses the atomics they
# synchronize with. goir/tsan.supp suppresses the known false reports, and
# this script drops reports on memory private to one pass instance (MLIR
# hands an instance between pool threads through an atomic flag), which also
# hides races inside a pass that shares its own memory across threads. What
# is left still needs reading.
#
# Usage: goir/tsan.sh [-n RUNS] EXAMPLE_DIR...
#   -n  builds per example (default 3): races depend on scheduling.
#
# Environment:
#   SIGOC    TSan sigoc (default build/tsan/sigoc)
#   OUT_DIR  where reports go (default build/tsan/reports)
#
# Reports are written one per file to OUT_DIR/<example>.<run>.<n>.txt.
# Exits 1 if any build failed or left a report.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
SIGOC=${SIGOC:-$root/build/tsan/sigoc}
OUT_DIR=${OUT_DIR:-$root/build/tsan/reports}

runs=3
while getopts "n:h" opt; do
	case $opt in
	n) runs=$OPTARG ;;
	*) sed -n '2,/^set -e/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2 ;;
	esac
done
shift $((OPTIND - 1))
[ $# -gt 0 ] || { echo "usage: $0 [-n RUNS] EXAMPLE_DIR..." >&2; exit 2; }
[ -x "$SIGOC" ] || { echo "no TSan sigoc at $SIGOC; run: make sigo-tsan CC=clang CXX=clang++" >&2; exit 2; }

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"
export TSAN_OPTIONS="suppressions=$root/goir/tsan.supp halt_on_error=0 second_deadlock_stack=1 ${TSAN_OPTIONS:-}"

failed=0
for dir in "$@"; do
	[ -f "$dir/target.yaml" ] || { echo "$dir: no target.yaml" >&2; failed=1; continue; }
	abs=$(cd "$dir" && pwd)
	name=$(echo "${abs#"$root"/examples/}" | tr / _)
	for i in $(seq 1 "$runs"); do
		log="$OUT_DIR/$name.$i.log"
		status=0
		(cd "$dir" && env -u CC -u LD GOWORK=off "$SIGOC" build --no-tui -o "$OUT_DIR/$name.elf") >"$log" 2>&1 || status=$?

		# Split the reports out, dropping those on memory private to one
		# pass instance.
		kept=$("$root/goir/tsan-filter.pl" "$OUT_DIR/$name.$i" "$log")

		if [ "$status" -ne 0 ] || [ "$kept" -gt 0 ]; then
			echo "FAIL  $name run $i: exit $status, $kept reports"
			[ "$status" -eq 0 ] || tail -n 5 "$log" | sed 's/^/      /'
			failed=1
		else
			echo "ok    $name run $i"
			rm -f "$log"
		fi
	done
done

# The distinct reports: kind and the first GoIR frame of each.
if ls "$OUT_DIR"/*.txt >/dev/null 2>&1; then
	echo
	echo "Distinct reports (count, kind, first GoIR frame):"
	for f in "$OUT_DIR"/*.txt; do
		kind=$(sed -n 's/^WARNING: ThreadSanitizer: \([a-z-]*\).*/\1/p' "$f" | head -n 1)
		frame=$(grep -m1 -oE '/goir/(lib|include)/[^ ]+:[0-9]+' "$f" || echo "(no GoIR frame)")
		echo "$kind ${frame#*/goir/}"
	done | sort | uniq -c | sort -rn
fi
exit $failed
