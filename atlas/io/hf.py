"""On-demand fetching of dataset files from the dataset host.

The 21 frozen artifacts that back the paper live at a public dataset host.
The link is **withheld for double-blind review**; the full dataset will be
made publicly available on acceptance, and this module will then auto-fetch
missing files into `DATA_ROOT`.

During review, the Tier-1 artifacts (cross-cell aggregates + per-cell
concept-fraction sweep + prompts, ~4 MB) are bundled alongside this code
under `./data/`. Point `$ATLAS_DATA_ROOT` at that directory and the locked
paper-number tests pass without any network access.

Loaders in `atlas/io/` call `resolve(filename)` to get an absolute path;
if the file isn't already in `DATA_ROOT`, `resolve()` raises a clear
"withheld for review" error during the anonymity period.
"""

from __future__ import annotations

import os
from pathlib import Path

from atlas.paths import DATA_ROOT

# Dataset host + repo id withheld for double-blind review.
HF_REPO_ID = "[withheld for review]"
HF_REPO_TYPE = "dataset"


def resolve(filename: str, data_root: Path | None = None) -> Path:
    """Return an absolute path to `filename`.

    If `data_root` is supplied (test fixtures, custom mirrors), the file
    must already exist there. Otherwise falls back to `DATA_ROOT`; during
    the review period, missing files raise `FileNotFoundError` with a
    clear message rather than attempting a network fetch.
    """
    if data_root is not None:
        path = Path(data_root) / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Expected {filename} under custom data_root={data_root}, not found."
            )
        return path

    local = DATA_ROOT / filename
    if local.exists():
        return local

    raise FileNotFoundError(
        f"{filename} not present at {DATA_ROOT}. "
        f"Tier-1 artifacts ship bundled under ./data/; point $ATLAS_DATA_ROOT at that "
        f"directory. Heavier (Tier-2/Tier-3) artifacts are withheld for double-blind "
        f"review and will be released on acceptance."
    )
