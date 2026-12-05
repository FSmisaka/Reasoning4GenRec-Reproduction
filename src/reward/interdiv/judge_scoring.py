"""Convert CoT type pairs into similarity scores."""

FALLBACK_SCORE = 2

# Rows and columns follow the label order for each dimension.
_TABLES = {
    "position": (
        ("Unavailable", "Latest only", "Earlier only", "Both"),
        (
            (4, 4, 4, 4),
            (4, 4, 0, 2),
            (4, 0, 4, 2),
            (4, 2, 2, 4),
        ),
    ),
    "relation": (
        ("None", "Commonality", "Contrast", "Temporal", "Functional"),
        (
            (4, 4, 4, 4, 4),
            (4, 4, 1, 2, 0),
            (4, 1, 4, 2, 0),
            (4, 2, 2, 4, 0),
            (4, 0, 0, 0, 4),
        ),
    ),
    "profile": (
        ("None", "Single", "Parallel", "Joint"),
        (
            (4, 4, 4, 4),
            (4, 4, 1, 1),
            (4, 1, 4, 2),
            (4, 1, 2, 4),
        ),
    ),
}
SCORE_KEYS = tuple(_TABLES)
TYPE_LABELS = {dimension: labels for dimension, (labels, _) in _TABLES.items()}


def score_type_pair(dimension: str, a_type: str, b_type: str) -> int:
    """Look up pair similarity, using 2 for an unknown dimension or label."""
    try:
        labels, scores = _TABLES[dimension]
        return scores[labels.index(a_type)][labels.index(b_type)]
    except (KeyError, TypeError, ValueError):
        return FALLBACK_SCORE
