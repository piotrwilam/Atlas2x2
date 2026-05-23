"""Paper Figure 7: §7.1 causal double-dissociation.

For each tested concept on Qwen × Python, find the peak-effect layer
(most negative concept-only dissociation) and plot the concept-only vs
random-null dissociation as paired bars. The four cleanly-passing
concepts (Import, Try, While, Assert) sit well below zero on the
concept-only bar while their random-null bar is near zero; Break's
random bar is *more* negative than its concept-only bar (fail); and
the small-n concepts (Lambda, len, If) show no measurable effect.

Run:
    python experiments/fig7_dissociation.py --config-name paper/figure7_dissociation
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from atlas.analysis import compute_dissociation_score
from atlas.io import load_dissociation_results
from atlas.plotting import apply_style


def _peak_layer_dissociation(per_layer, condition="co_eps05"):
    """Find the layer with the most negative (concept-only obj − chk)
    Δ-log-prob and return (peak_layer, score-dict). Returns (None, None)
    if the concept has no rows under `condition`."""
    best_layer, best_co = None, None
    for L, conds in per_layer.items():
        if condition not in conds:
            continue
        co = conds[condition]
        diss = co["mean_delta_obj"] - co["mean_delta_chk"]
        if best_co is None or diss < best_co:
            best_co, best_layer = diss, L
    return best_layer, best_co


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    apply_style(cfg.style)

    raw = load_dissociation_results(
        model=cfg.model, lang=cfg.lang, data_root=Path(cfg.data_root),
    )

    # Match config concept names to prefixed CSV keys (ast__/builtin__).
    def resolve(name: str) -> str | None:
        for prefix in ("ast__", "builtin__"):
            key = f"{prefix}{name}"
            if key in raw:
                return key
        return None

    rows: list[dict] = []
    for concept_name in cfg.tested_concepts:
        key = resolve(concept_name)
        if key is None:
            continue
        per_layer = raw[key]
        L, _ = _peak_layer_dissociation(per_layer)
        if L is None:
            continue
        conds = per_layer[L]
        if "random" not in conds:
            continue
        score = compute_dissociation_score(
            delta_concept_under_co=conds["co_eps05"]["mean_delta_obj"],
            delta_checker_under_co=conds["co_eps05"]["mean_delta_chk"],
            delta_concept_under_null=conds["random"]["mean_delta_obj"],
            delta_checker_under_null=conds["random"]["mean_delta_chk"],
        )
        rows.append({
            "concept": concept_name,
            "peak_layer": L,
            "n_ablated": int(conds["co_eps05"]["n_ablated"]),
            "concept_only_dissociation": round(score["concept_only_dissociation"], 4),
            "random_null_dissociation": round(score["random_null_dissociation"], 4),
            "margin": round(score["margin"], 4),
            "passes_strict": score["passes"],
            "above_min_n": int(conds["co_eps05"]["n_ablated"]) >= cfg.min_n_ablated,
        })

    rows.sort(key=lambda r: (not (r["passes_strict"] and r["above_min_n"]), r["concept_only_dissociation"]))

    fig, ax = plt.subplots(figsize=tuple(cfg.figsize))
    names = [r["concept"] for r in rows]
    co_diss = np.array([r["concept_only_dissociation"] for r in rows])
    null_diss = np.array([r["random_null_dissociation"] for r in rows])
    y = np.arange(len(names))
    width = 0.4

    # Colour passing rows (strict + above min_n) red, failing/no-effect gray.
    bar_colors = ["#d62728" if (r["passes_strict"] and r["above_min_n"]) else "#7f7f7f"
                  for r in rows]
    ax.barh(y - width/2, co_diss, height=width, color=bar_colors, alpha=0.9,
            label="concept-only ablation")
    ax.barh(y + width/2, null_diss, height=width, color="#1f77b4", alpha=0.55,
            label="random null")
    ax.axvline(0, color="black", linewidth=0.7)

    # Annotate each row with n_ablated + peak layer, placed just to the
    # right of the x=0 vertical line. Vertical offset lifts the label
    # ~1mm into the gap between the two bars so it doesn't overlap them.
    for i, r in enumerate(rows):
        label = f"n={r['n_ablated']}, L{r['peak_layer']}"
        ax.text(0.003, i - 0.22, label,
                ha="left", va="center", fontsize=7, color="#444")

    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel(r"$\Delta \log P$(object) − $\Delta \log P$(checker)")
    ax.set_title(f"{cfg.lang}_{cfg.model}: double dissociation")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28),
              ncol=2, frameon=False, fontsize=8)
    ax.invert_yaxis()
    fig.tight_layout()

    out_dir = Path(HydraConfig.get().runtime.output_dir)
    out_png = out_dir / f"{cfg.figure.name}.png"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Saved figure: {out_png}")
    for r in rows:
        mark = "PASS" if (r["passes_strict"] and r["above_min_n"]) else (
            "fail" if r["passes_strict"] is False else "no-effect (small n)"
        )
        print(f"  {r['concept']:<14} L{r['peak_layer']:<2} n={r['n_ablated']:<4}  "
              f"co={r['concept_only_dissociation']:+.4f}  null={r['random_null_dissociation']:+.4f}  "
              f"margin={r['margin']:+.4f}  {mark}")

    with open(out_dir / "resolved_config.yaml", "w") as f:
        f.write(OmegaConf.to_yaml(cfg, resolve=True))
    with open(out_dir / "run_info.json", "w") as f:
        json.dump({"figure_path": str(out_png), "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
