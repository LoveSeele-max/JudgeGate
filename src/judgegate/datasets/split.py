"""Deterministic grouping for Subjects2k Dev and Frozen Test."""

from collections import defaultdict

from judgegate.schemas import EvalSample


def split_samples(
    samples: list[EvalSample], frozen_count: int, baseline: dict[str, EvalSample]
) -> dict[str, str]:
    if not 0 < frozen_count < len(samples):
        raise ValueError("Frozen Test must be smaller than the full sample")

    by_id = {sample.sample_id: sample for sample in samples}
    for sample_id, previous in baseline.items():
        current = by_id.get(sample_id)
        if (
            current is None or previous.split != "dev" or current.pair_id != previous.pair_id
            or current.reference.sha256 != previous.reference.sha256
            or current.test.sha256 != previous.test.sha256
        ):
            raise ValueError(f"Dev baseline sample is absent or has changed: {sample_id}")

    parents = list(range(len(samples)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for index, sample in enumerate(samples):
        for key in (
            ("pair", sample.pair_id),
            ("image", sample.reference.sha256),
            ("image", sample.test.sha256),
        ):
            previous = seen.setdefault(key, index)
            parents[root(index)] = root(previous)

    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[root(index)].append(sample.sample_id)

    # Prefer later groups so the earlier source rows remain available for development.
    # Subset sums keep each connected group intact while honoring the exact target.
    candidates = [group for group in reversed(list(groups.values())) if baseline.keys().isdisjoint(group)]
    available = {0: ()}
    for group in candidates:
        for size, chosen in list(available.items()):
            new_size = size + len(group)
            if new_size <= frozen_count:
                available.setdefault(new_size, (*chosen, *group))
        if frozen_count in available:
            break
    if frozen_count not in available:
        raise ValueError("cannot allocate the requested Frozen Test count without separating linked images")

    frozen = set(available[frozen_count])
    return {sample_id: "frozen_test" if sample_id in frozen else "dev" for sample_id in by_id}
