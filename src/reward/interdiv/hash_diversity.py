"""OneReason-style cross-query diversity from hashed CoT word counts."""

import hashlib
import re

import numpy as np


_HASH_DIM = 1024
_THINK_END = "</think>"
_TAG = re.compile(r"<[^>]+>")
_WORD = re.compile(r"[A-Za-z0-9']+")


def _encode_responses(responses):
    embeddings = np.zeros((len(responses), _HASH_DIM), dtype=np.float32)
    buckets = {}
    for row, response in zip(embeddings, responses, strict=True):
        text = (response or "").rsplit(_THINK_END, 1)[0]
        for word in _WORD.findall(_TAG.sub(" ", text).lower()):
            bucket = buckets.get(word)
            if bucket is None:
                digest = hashlib.md5(word.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:8], "little") % _HASH_DIM
                buckets[word] = bucket
            row[bucket] += 1
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return embeddings / norms


def compute_hash_diversity(responses, groups):
    """Return per-rollout 1 - mean cosine and the number of cross-query rows."""
    embeddings = _encode_responses(responses)
    scores = np.ones(len(responses), dtype=np.float64)
    counts = np.zeros(len(responses), dtype=np.int64)
    if len(groups) < 2:
        return scores, counts

    # Dotting with the mean vector is equivalent to averaging the row-wise
    # cosine similarities. Subtract the current group's sum to exclude it.
    batch_sum = embeddings.sum(axis=0, dtype=np.float64)
    for rows in groups:
        group = embeddings[rows]
        count = len(responses) - len(rows)
        other_mean = (batch_sum - group.sum(axis=0, dtype=np.float64)) / count
        scores[rows] = np.clip(1.0 - group @ other_mean, 0.0, 1.0)
        counts[rows] = count
    return scores, counts
