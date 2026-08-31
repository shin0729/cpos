"""Write auditable item-level records from final minimal-pair evaluation.

Each row preserves both sentences, their normalized losses and token counts,
the binary preference, and the surface-vocabulary stratum. One CSV is written
per trained model directory.
"""

import csv
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

ITEM_COLUMNS = [
    "benchmark",
    "lang",
    "category",
    "paradigm",
    "item_idx",
    "oov_tag",
    "correct",
    "loss_good",
    "loss_bad",
    "n_tokens_good",
    "n_tokens_bad",
    # These raw attractor fields are populated only by MultiBLiMP.
    "has_attractors",
    "only_has_congruent_attractors",
    "only_has_incongruent_attractors",
    "sentence_good",
    "sentence_bad",
]


def write_item_results_csv(
    out_path: str,
    records: list,
    extra_cols: Optional[dict] = None,
) -> None:
    """Overwrite ``out_path`` with a stable-schema item-level results table.

    Args:
        out_path: Destination CSV path.
        records: Item dictionaries containing a subset of ``ITEM_COLUMNS``.
        extra_cols: Run metadata prepended to every row.
    """
    if not records:
        logger.info("No item-level eval records to write; skipping CSV.")
        return

    extra_cols = extra_cols or {}
    fieldnames = list(extra_cols.keys()) + ITEM_COLUMNS

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            row = dict(extra_cols)
            row.update(rec)
            writer.writerow(row)

    logger.info(f"Saved {len(records)} item-level eval rows to {out_path}")
