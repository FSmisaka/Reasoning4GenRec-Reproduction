"""Run the reward probe on a reproducible one-tenth sample of test queries."""

import random

from src.eval.sidreasoner_reward_probe import main as run_reward_probe

SAMPLE_SEED = 0


def sample_one_tenth(batches, meta):
    total = meta["n_queries"]
    batch_size = meta["batch_size"]
    if total < 1 or batch_size < 1:
        raise ValueError("rollout 缓存的 query 数和批大小必须为正数。")

    sample_size = max(1, total // 10)
    positions = set(random.Random(SAMPLE_SEED).sample(range(total), sample_size))
    selected = []
    offset = 0
    for batch in batches:
        queries = batch["queries"]
        selected.extend(query for i, query in enumerate(queries, offset) if i in positions)
        offset += len(queries)
    if offset != total:
        raise ValueError("缓存里的 query 数与元数据不符。")

    sampled_batches = (
        {"queries": selected[start:start + batch_size]}
        for start in range(0, sample_size, batch_size)
    )
    return sampled_batches, {"seed": SAMPLE_SEED, "n_queries": sample_size}


def main(argv=None, cfg=None):
    return run_reward_probe(argv, cfg, select_batches=sample_one_tenth)


if __name__ == "__main__":
    main()
