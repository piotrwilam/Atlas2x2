"""Paper Figure 6: Rust semantic clustering — Qwen × L14.

Two-panel figure for the §6.2 four-cluster claim:
  Panel A (top)    — Ward dendrogram on (1 − Jaccard) distance over
                     the non-empty concept-only sets at L14.
  Panel B (bottom) — Per-group within-group Jaccard cohesion vs the
                     permutation null (10,000 draws, seed = 42), with
                     significance annotations.

Run:
    python experiments/fig6_cluster_test.py --config-name paper/figure6_cluster_test
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from atlas.analysis import (
    pairwise_jaccard_matrix,
    permutation_within_group_p_value,
    ward_linkage_from_jaccard,
)
from atlas.io import load_neuron_lists
from atlas.plotting import apply_style, plot_dendrogram, plot_group_coherence


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    apply_style(cfg.style)

    # Load with empties (universe for the permutation null) and without
    # (for the dendrogram, which can't render zero-set leaves).
    masks_all = load_neuron_lists(
        model=cfg.model, lang=cfg.lang,
        eps=cfg.extraction.eps, cons=cfg.extraction.cons,
        layer=cfg.layer, partition="concept_only",
        data_root=Path(cfg.data_root),
    )
    masks_nonempty = {n: s for n, s in masks_all.items() if s}

    # Panel A — dendrogram on non-empty masks.
    names, j_matrix = pairwise_jaccard_matrix(masks_nonempty)
    linkage = ward_linkage_from_jaccard(j_matrix)

    # Panel B — per-group permutation against the full universe.
    groups = {k: list(v) for k, v in cfg.groups.items()}
    perm_results = []
    for group_name, members in groups.items():
        missing = [m for m in members if m not in masks_all]
        assert not missing, (
            f"group {group_name!r} has members absent at "
            f"{cfg.lang}_{cfg.model} L{cfg.layer}: {missing}"
        )
        stats = permutation_within_group_p_value(
            members, masks_all, n_perm=cfg.n_perm, seed=cfg.seed,
        )
        perm_results.append({
            "group": group_name,
            "n": len(members),
            "observed_J": round(stats["observed"], 4),
            "null_mean": round(stats["null_mean"], 4),
            "null_p95": round(stats["null_p95"], 4),
            "p_value": round(stats["p_value"], 4),
            "pass_at_0.05": "yes" if stats["p_value"] < 0.05 else "no",
        })
        print(
            f"{group_name:<24} n={len(members)}  J={stats['observed']:.4f}  "
            f"null_mean={stats['null_mean']:.4f}  p={stats['p_value']:.4f}"
        )

    # Combined two-panel figure: dendrogram on top, group-coherence below.
    fig = plt.figure(figsize=tuple(cfg.figsize))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1])
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1])

    plot_dendrogram(
        linkage,
        labels=names,
        title=f"Hierarchical clustering — {cfg.lang}_{cfg.model} L{cfg.layer}",
        color_threshold=cfg.color_threshold,
        ax=ax_top,
    )

    plot_results = [
        {
            "name": r["group"].split("_", 1)[1].replace("_", " "),
            "observed": r["observed_J"],
            "null_mean": r["null_mean"],
            "null_p95": r["null_p95"],
            "p_value": r["p_value"],
        }
        for r in perm_results
    ]
    plot_group_coherence(
        plot_results,
        title=f"Within-group Jaccard cohesion — {cfg.lang}_{cfg.model} L{cfg.layer}",
        ax=ax_bot,
    )

    fig.tight_layout()
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    out_png = out_dir / f"{cfg.figure.name}.png"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Saved figure: {out_png}")

    # Also save the two panels as separate files so the paper can lay them out
    # individually. The top panel (dendrogram) is rendered at the original
    # wide native size and reduced ~0.46x to text-width in the paper — it
    # uses the "paper-wide" style so the visible fonts come out near 10pt.
    # The bottom panel is rendered at column-width 1:1 with normal fonts.
    from atlas.plotting import apply_style as _apply

    _apply("paper-wide")
    fig_top = plt.figure(figsize=(cfg.figsize[0], cfg.figsize[1] / 2))
    ax_top_only = fig_top.add_subplot(1, 1, 1)
    plot_dendrogram(
        linkage,
        labels=names,
        title=f"Hierarchical clustering — {cfg.lang}_{cfg.model} L{cfg.layer}",
        color_threshold=cfg.color_threshold,
        ax=ax_top_only,
    )
    fig_top.tight_layout()
    out_top = out_dir / f"{cfg.figure.name}_top.png"
    fig_top.savefig(out_top, bbox_inches="tight")
    fig_top.savefig(out_top.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Saved top panel: {out_top}")

    _apply("paper")
    fig_bot = plt.figure(figsize=(3.16, 2.4))
    ax_bot_only = fig_bot.add_subplot(1, 1, 1)
    plot_group_coherence(
        plot_results,
        title=f"Within-group Jaccard cohesion — {cfg.lang}_{cfg.model} L{cfg.layer}",
        ax=ax_bot_only,
    )
    fig_bot.tight_layout()
    out_bot = out_dir / f"{cfg.figure.name}_bottom.png"
    fig_bot.savefig(out_bot, bbox_inches="tight")
    fig_bot.savefig(out_bot.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Saved bottom panel: {out_bot}")

    # Provenance.
    csv_path = out_dir / f"{cfg.figure.name}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(perm_results[0].keys()))
        writer.writeheader()
        writer.writerows(perm_results)
    with open(out_dir / "resolved_config.yaml", "w") as f:
        f.write(OmegaConf.to_yaml(cfg, resolve=True))
    with open(out_dir / "run_info.json", "w") as f:
        json.dump(
            {
                "figure_path": str(out_png),
                "csv_path": str(csv_path),
                "n_dendrogram_leaves": len(names),
                "n_permutation_universe": len(masks_all),
                "groups": perm_results,
            },
            f, indent=2,
        )


if __name__ == "__main__":
    main()
