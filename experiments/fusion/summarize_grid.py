"""Local-only replacement for the old remote worker status synchronizer."""
import time

import fusion_summary as grid
from base import emit


def main():
    sizes = {}
    for stage in grid.V:
        sizes[stage] = {}
        for split, expected in (("dev", 12), ("eva", 180)):
            names = grid.keys_for(split)
            size = len(grid.load(stage, split, names))
            if size != expected:
                raise RuntimeError(f"Missing {stage}/{split} results ({size}/{expected})")
            sizes[stage][split] = size
    emit(grid.D / "live.json", dict(sizes=sizes, time=int(time.time()), done=True, jobs={}, progress={}))
    status = grid.summary()
    print("Development-selected:", status["chosen_eval"])
    print("Retrospective top:", status["winner"])


if __name__ == "__main__":
    main()
