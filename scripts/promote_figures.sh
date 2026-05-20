#!/usr/bin/env bash
# Copy the latest run's PDF (and PNG) for every paper figure into the
# paper repo's figures/ directory.
#
# Usage:
#   bash scripts/promote_figures.sh [PAPER_FIGURES_DIR]
#
# Default destination: ../Papers/Atlas2x2/figures
#
# For each (Hydra config → paper figure-name) mapping below, the script
# finds the newest run under results/, copies both the .pdf and .png
# into PAPER_FIGURES_DIR with the paper-final filename, and prints a
# manifest line.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO_ROOT"

PAPER_FIGURES="${1:-../Papers/Atlas2x2/figures}"
mkdir -p "$PAPER_FIGURES"

# (run-name prefix in results/) → (paper-final filename, without extension)
declare -a MAPPING=(
    "figure2_concept_scatter:F2_concept_scatter"
    "figure3_concept_fraction_profile:F3_concept_fraction_profile"
    "figure4_temporal_dynamics_atomicity:F4_atomicity_dynamics"
    "figure5_cross_language_sharing:F5_cross_language_sharing"
    "figure6_cluster_test:F6_cluster_test"
    "figure7_dissociation:F7_dissociation"
    "figureA1_circuit_size_python_qwen:A1_circuit_size_python_qwen"
    "figureA1_circuit_size_rust_qwen:A1_circuit_size_rust_qwen"
    "figureA1_circuit_size_python_deepseek:A1_circuit_size_python_deepseek"
    "figureA1_circuit_size_rust_deepseek:A1_circuit_size_rust_deepseek"
    "figureA2_python_dendrogram_qwen:A2_python_dendrogram_qwen"
    "figureA3_python_dendrogram_deepseek:A3_python_dendrogram_deepseek"
    "figureA4_probe_accuracy_by_layer:A4_probe_accuracy"
    "figureA4_jaccard_cosine:A4_jaccard_cosine"
)

# Figure 2 has two panels with non-default filenames (01a, 01b).
declare -a F2_PANELS=(
    "01a_concept_scatter_python:F2a_concept_scatter_python"
    "01b_concept_scatter_rust:F2b_concept_scatter_rust"
)

manifest="$PAPER_FIGURES/MANIFEST.txt"
{
    echo "# Promoted from $REPO_ROOT to $PAPER_FIGURES"
    echo "# Generated: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo
} > "$manifest"

n_promoted=0
n_missing=0
for entry in "${MAPPING[@]}"; do
    src_name="${entry%%:*}"
    dst_name="${entry##*:}"
    latest=$(ls -td "results/atlas2x2_${src_name}_"* 2>/dev/null | head -1 || true)
    if [[ -z "$latest" ]]; then
        echo "missing: $src_name (no results/ run found)"
        n_missing=$((n_missing+1))
        continue
    fi

    promoted=0
    if [[ "$src_name" == "figure2_concept_scatter" ]]; then
        for panel in "${F2_PANELS[@]}"; do
            psrc="${panel%%:*}"
            pdst="${panel##*:}"
            for ext in pdf png; do
                if [[ -f "$latest/${psrc}.${ext}" ]]; then
                    cp "$latest/${psrc}.${ext}" "$PAPER_FIGURES/${pdst}.${ext}"
                    promoted=1
                fi
            done
        done
        echo "promoted: figure2_concept_scatter (2 panels)"
        echo "F2a/F2b ← $latest" >> "$manifest"
    else
        for ext in pdf png; do
            if [[ -f "$latest/${src_name}.${ext}" ]]; then
                cp "$latest/${src_name}.${ext}" "$PAPER_FIGURES/${dst_name}.${ext}"
                promoted=1
            fi
        done
        if [[ $promoted -eq 1 ]]; then
            echo "promoted: $src_name → $dst_name"
            echo "$dst_name ← $latest" >> "$manifest"
        else
            echo "warning: no .pdf or .png found in $latest"
        fi
    fi

    if [[ $promoted -eq 1 ]]; then
        n_promoted=$((n_promoted+1))
    fi
done

echo
echo "Promoted $n_promoted figures to $PAPER_FIGURES"
if [[ $n_missing -gt 0 ]]; then
    echo "Skipped $n_missing missing — rerun the relevant experiments/*.py first."
fi
echo "Manifest: $manifest"
