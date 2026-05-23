# Atlas2x2

Code and analysis for the paper *What, Where, and How: Disentangling the Roles of Task, Language, and Model in Code Model Representations* (anonymous submission).

A cross-model, cross-language mechanistic-interpretability study: we extract neural circuits for **58 testable Python + 57 testable Rust** concepts in **Qwen2.5-Coder-7B** (28 layers) and **DeepSeek-Coder-V1-6.7B** (32 layers) — the minimum 2×2 design that lets us ask whether *what* earns dedicated circuitry, *where* it lives, and *how* it is processed is a property of the task, the language, or the model. The answer separates along three axes: **what** is task-determined and transfers across models; **where** and **how** are model-determined; **how strongly** a construct is represented is language-determined.

- **Data:** withheld for double-blind review; the full dataset will be made publicly available on acceptance.
- **Companion paper (single-model precursor):** cited in the bibliography of the submitted paper.
- **License:** Apache-2.0

## Quickstart

```bash
uv sync --extra dev                     # or: python -m venv .venv && pip install -e .[dev]
export ATLAS_DATA_ROOT=$(pwd)/data      # bundled Tier-1 artifacts ship inside this archive
```

Verify the paper's locked numbers against the bundled Tier-1 artifacts:

```bash
pytest tests/test_paper_numbers.py -v   # 39 tests; all locked paper claims pass
```

Tier-1 artifacts (cross-cell aggregates + per-cell concept-fraction sweep + prompts) are bundled in `./data/`. The heavier Tier-2/Tier-3 artifacts (raw masks, neuron lists, raw activations, probe weights) are withheld during review; once released, the auto-fetch path in `atlas/io/hf.py` will pull them from the public dataset link cited in the paper. Tests that depend on those artifacts are gated to skip cleanly when the file isn't present.

Regenerate any paper figure from its config (those that only need Tier-1 artifacts):

```bash
python experiments/fig2_concept_scatter.py        --config-name paper/figure2_concept_scatter
python experiments/fig3_concept_fraction_profile.py --config-name paper/figure3_concept_fraction
python experiments/fig4_temporal_dynamics.py      --config-name paper/figure4_temporal_dynamics
python experiments/fig5_cross_language_sharing.py --config-name paper/figure5_cross_language_sharing
python experiments/fig6_cluster_test.py           --config-name paper/figure6_cluster_test
python experiments/fig7_dissociation.py           --config-name paper/figure7_dissociation
```

Each figure script writes a fresh timestamped output dir under `results/`, with PDF + PNG + a `run_info.json` recording the exact inputs and derived statistics.

## Repository structure

The codebase is organised in three layers that mirror the paper's pipeline.

```
circuits/        # Layer 1 — artifact generation (GPU; frozen for v0.1.0)
    extraction/      forward-pass extraction of MLP outputs at last token
    binarisation/    ε-threshold; per-concept masks per (lang, model, ε)
    decomposition/   concept-only / shared / token-only against checker masks

atlas/           # Layer 2 — analysis library (CPU, fast, importable)
    io/              loaders for masks / aggregates / probe / dissociation /
                     flow-type / cross-language-sharing artifacts
    analysis/        Spearman, Jaccard, Ward linkage, permutation tests,
                     flow-type classifier, early-bias, cross-language sharing
    plotting/        paper / paper-wide / poster / slides style;
                     dendrogram, temporal-dynamics, group-coherence helpers
    paths.py         DATA_ROOT resolution

experiments/     # Layer 3 — one script per paper figure
    fig2_concept_scatter.py            (Figure 1)
    fig3_concept_fraction_profile.py   (Figure 2)
    fig4_temporal_dynamics.py          (Figure 3)
    fig5_cross_language_sharing.py     (Figure 4)
    fig6_cluster_test.py               (Figure 5 — dendrogram + perm test)
    fig7_dissociation.py               (Figure 7)
    figA1_circuit_size_by_flow_type.py (Figure 8 — 4-panel appendix)
    figA2_python_dendrogram.py         (Figures 9 + 10 — P×QW and P×DS)
    figA4_probe_accuracy.py            (Figure 11 left)
    figA4_jaccard_cosine.py            (Figure 11 right)

configs/         # Hydra configs — one per figure variant
tests/           # pytest; test_paper_numbers.py locks every paper claim
scripts/         # ops: promote figures to paper repo
```

## Reproducing the paper

Every numerical claim is locked in `tests/test_paper_numbers.py`. With the bundled Tier-1 data at `$ATLAS_DATA_ROOT`:

```bash
pytest tests/test_paper_numbers.py -v   # 39 tests, all should pass on Tier-1
```

Locked claims include:

| Section | Claim |
|---|---|
| §3 | 58 testable Python + 57 testable Rust concepts |
| §4.2 | Cross-model concept-fraction correlation: ρ = 0.638 (Py), 0.673 (Ru), p < 10⁻⁷ |
| §4.4 / §6.1 | Six atomicity concepts (Assert, Break, Continue, Import, ImportFrom, Pass) classified `two_phase` in Python × Qwen; flow-type agreement 88.6% (Py) / 85.1% (Ru) |
| §5.1 | Rust/Python strength ratio: 2.91× (Qwen), 2.07× (DeepSeek) |
| §5.3 | Cross-language sharing ratio: 1.94× (DS/QW); 7/7 pass DS, 6/7 pass QW |
| §6.2 | Type-trait cluster cohesion: Jaccard 0.535, null 0.112, p < 0.001 |
| §7.1 | Double dissociation: 4 pass (Import, Try, While, Assert); Break fails |
| §7.2 | Probe accuracy band 97.6–99.7%, Jaccard–cosine peak r = 0.645 at L20 |

## Citation

Withheld for double-blind review.
