"""Dendrogram rendering.

Plots a scipy hierarchical-clustering linkage as a coloured dendrogram.
Used for paper Figure 6 (Rust concept clustering, Qwen × L14) and the
appendix dendrograms A.2 (Python × Qwen) and A.3 (Python × DeepSeek).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import dendrogram as _dendrogram


def plot_dendrogram(
    linkage: np.ndarray,
    labels: list[str],
    *,
    title: str = "",
    color_threshold: float | None = None,
    figsize: tuple[float, float] = (12, 4),
    ax: Axes | None = None,
) -> Figure:
    """Render a hierarchical-clustering dendrogram.

    Parameters
    ----------
    linkage          (n-1, 4) linkage matrix from scipy.cluster.hierarchy.linkage.
    labels           list of leaf labels, length = number of leaves.
    title            axes title (top of the plot). Use "" to omit.
    color_threshold  distance below which branches share a colour. None lets
                     scipy pick the default; the default (0.7 * max distance)
                     gives the four-colour cut for the paper's Rust/Qwen plot.
    figsize          (width, height) inches. Used only when `ax` is None.
    ax               pre-existing axes to plot into. If None, a new Figure +
                     Axes is created.

    Returns
    -------
    The matplotlib Figure (either freshly created or the one owning `ax`).
    """
    assert linkage.ndim == 2 and linkage.shape[1] == 4, (
        f"linkage must be (n-1, 4), got shape {linkage.shape}"
    )
    assert linkage.shape[0] == len(labels) - 1, (
        f"linkage has {linkage.shape[0]} rows but labels has {len(labels)} entries "
        f"(expected {linkage.shape[0] + 1})"
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        owns_fig = True
    else:
        fig = ax.figure
        owns_fig = False

    # Dendrograms are rendered at a wide native size (~14") and reduced
    # to text-width (~6.5") in the paper, a ~0.48x scale. Native 17pt
    # leaves land at ~8.2pt visible — just under the 11pt body and above
    # the 8pt readability minimum.
    _dendrogram(
        linkage,
        labels=labels,
        color_threshold=color_threshold,
        ax=ax,
        leaf_rotation=90,
        leaf_font_size=17,
    )
    if title:
        ax.set_title(title)
    ax.set_xlabel("")
    ax.grid(False)
    if owns_fig:
        fig.tight_layout()
    return fig
