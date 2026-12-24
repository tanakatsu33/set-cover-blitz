"""Exact minimum set cover with bit masks and bounded iterative deepening."""

import os
from pathlib import Path
import sys


def minimum_cover(universe_size, masks):
    full = (1 << universe_size) - 1
    unique = set(masks)
    unique.discard(0)
    union = 0
    for mask in unique:
        union |= mask
    if union != full:
        return -1
    if full in unique:
        return 1

    # Larger masks come first, so all possible dominators precede a mask.
    subsets = []
    for mask in sorted(unique, key=int.bit_count, reverse=True):
        if not any(mask & other == mask for other in subsets):
            subsets.append(mask)

    remaining = full
    upper = 0
    while remaining:
        best = max(subsets, key=lambda mask: (mask & remaining).bit_count())
        remaining &= ~best
        upper += 1

    candidates = [[] for _ in range(universe_size)]
    conflicts = [0] * universe_size
    for mask in subsets:
        bits = mask
        while bits:
            bit = bits & -bits
            element = bit.bit_length() - 1
            candidates[element].append(mask)
            conflicts[element] |= mask
            bits ^= bit

    sizes = [mask.bit_count() for mask in subsets]
    largest_size = sizes[0]
    # A set smaller than the required gain can never pass a capacity test.
    eligible = [subsets] + [
        [mask for mask, size in zip(subsets, sizes) if size >= gain]
        for gain in range(1, largest_size + 1)
    ]

    def lower_bound(remaining, limit=0):
        count = remaining.bit_count()
        if limit:
            # For pruning, only the predicate LB > limit is needed. Once
            # any gain reaches this threshold, the capacity bound passes.
            required_gain = (count + limit - 1) // limit
            for mask in eligible[required_gain]:
                if (mask & remaining).bit_count() >= required_gain:
                    break
            else:
                return limit + 1
            capacity = 0
        else:
            largest_gain = max((mask & remaining).bit_count() for mask in subsets)
            capacity = (count + largest_gain - 1) // largest_gain
        packing = 0
        available = remaining
        while available:
            bit = available & -available
            packing += 1
            if limit and packing > limit:
                return packing
            available &= ~conflicts[bit.bit_length() - 1]
        return max(capacity, packing)

    # Candidate counts are static: every subset containing an uncovered
    # element remains useful. A single ordering therefore serves every node.
    element_order = sorted(range(universe_size), key=lambda e: len(candidates[e]))
    ordered_candidates = [(1 << e, candidates[e]) for e in element_order]
    failed = set()

    def can(remaining, budget):
        if not remaining:
            return True
        if not budget:
            return False
        for bit, options in ordered_candidates:
            if remaining & bit:
                choices = options
                break
        # An exact terminal check avoids calculating bounds at leaf nodes.
        if budget == 1:
            for mask in choices:
                if remaining & mask == remaining:
                    return True
            return False
        if remaining.bit_count() > budget * largest_size:
            return False
        state = (remaining, budget)
        if state in failed:
            return False
        if budget == 2:
            # One set must cover the branching element; the other must
            # contain its entire remainder. This tests all possible pairs.
            for mask in choices:
                rest = remaining & ~mask
                if not rest:
                    return True
                if rest.bit_count() > largest_size:
                    continue
                for bit, options in ordered_candidates:
                    if rest & bit:
                        break
                for other in options:
                    if rest & other == rest:
                        return True
            if len(failed) >= 32768:
                failed.clear()
            failed.add(state)
            return False
        if lower_bound(remaining, budget) > budget:
            if len(failed) >= 32768:
                failed.clear()
            failed.add(state)
            return False
        # Lists inherit descending size order from subsets. Every choice
        # covers the branching element, so none can have zero gain.
        for mask in choices:
            if can(remaining & ~mask, budget - 1):
                return True
        # Eviction changes only speed, never the result of the search.
        if len(failed) >= 32768:
            failed.clear()
        failed.add(state)
        return False

    for budget in range(lower_bound(full), upper):
        if can(full, budget):
            return budget
    return upper


def solve(data):
    values = iter(map(int, data.split()))
    answers = []
    for _ in range(next(values)):
        universe_size = next(values)
        subset_count = next(values)
        masks = []
        for _ in range(subset_count):
            mask = 0
            for _ in range(next(values)):
                mask |= 1 << next(values)
            masks.append(mask)
        answers.append(str(minimum_cover(universe_size, masks)))
    return "\n".join(answers) + "\n"


def main():
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    if not input_dir.exists():
        sys.stdout.write(solve(sys.stdin.buffer.read()))
        return
    input_file, = (path for path in input_dir.iterdir() if path.is_file())
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / (input_file.stem + ".out")
    output_file.write_text(solve(input_file.read_bytes()), encoding="ascii")


if __name__ == "__main__":
    main()
