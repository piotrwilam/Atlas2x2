"""On-demand fetching of dataset files from the HuggingFace Hub.

The 21 frozen artifacts that back the paper live at
`piotrwilam/Atlas2x2` on the Hub. Loaders in `atlas/io/` call
`resolve(filename)` to get an absolute path; if the file isn't
already in `DATA_ROOT`, it is downloaded once and stored there.

Test overrides — passing an explicit `data_root` to a loader — skip
the HF fallback so unit tests stay deterministic and offline.

Set `ATLAS_HF_OFFLINE=1` to disable the fallback for the default
`DATA_ROOT` path as well (useful for CI without network).
"""

from __future__ import annotations

import os
from pathlib import Path

from atlas.paths import DATA_ROOT

HF_REPO_ID = "piotrwilam/Atlas2x2"
HF_REPO_TYPE = "dataset"


def resolve(filename: str, data_root: Path | None = None) -> Path:
    """Return an absolute path to `filename`, auto-fetching from HF if missing.

    If `data_root` is supplied (test fixtures, custom mirrors), the file
    must already exist there — no HF fallback. If `data_root` is None,
    falls back to `DATA_ROOT`; if the file is missing, downloads it from
    `piotrwilam/Atlas2x2` into `DATA_ROOT`. Raises `FileNotFoundError`
    with a clear message if both the local lookup and the HF fetch fail.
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

    if os.environ.get("ATLAS_HF_OFFLINE"):
        raise FileNotFoundError(
            f"{local} not found and ATLAS_HF_OFFLINE=1. "
            f"Either unset ATLAS_HF_OFFLINE or place the file at this path."
        )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError(
            f"{local} not found and huggingface_hub isn't installed, so "
            f"auto-fetch from {HF_REPO_ID} is unavailable. "
            f"Install with `pip install huggingface_hub` or `uv sync`."
        ) from e

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"[atlas.io.hf] fetching {filename} from {HF_REPO_ID} → {DATA_ROOT}")
    fetched = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        filename=filename,
        local_dir=str(DATA_ROOT),
    )
    return Path(fetched)
