#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python regenerate_handoff_report.py

LATEST_JSON="$(ls -1t results/handoff_report/handoff_report_*.json | head -n 1)"
LATEST_MD="${LATEST_JSON%.json}.md"
LATEST_CSV="${LATEST_JSON/handoff_report_/handoff_overview_}"
LATEST_CSV="${LATEST_CSV%.json}.csv"

echo "Report generated successfully:"
echo "  JSON: ${LATEST_JSON}"
echo "  MD:   ${LATEST_MD}"
echo "  CSV:  ${LATEST_CSV}"
