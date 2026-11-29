"""Project the catalog onto the small logical vocabulary available to planners."""

import json

from .catalog import SemanticCatalog


def public_context(catalog: SemanticCatalog) -> str:
    raw = catalog.raw
    return json.dumps(
        {
            "metrics": {
                metric: metric.replace("_", " ")
                for metric in [*raw["base_metrics"], *raw["derived_metrics"]]
            },
            "dimensions": {
                dim: {
                    "label": dim.replace("_", " "),
                    "allowed_values": cfg.get("allowed_values", []),
                }
                for dim, cfg in raw["dimensions"].items()
            },
            "earliest_date": raw["policies"]["earliest_date"],
            "latest_date": raw["policies"]["latest_date"],
        },
        sort_keys=True,
    )
