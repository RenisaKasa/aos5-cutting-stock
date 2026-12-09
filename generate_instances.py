"""
Generate the official AOS5 Part B benchmark instances.

Creates 12 reproducible JSON files in instances/: three instances for each
of n = 10, 20, 40, and 80 item types. Replicate seeds are assigned in order
across all sizes, starting at 42.
"""

import json
import os

import numpy as np


OUTPUT_FOLDER = "instances"
W = 1000
SIZES = [10, 20, 40, 80]
REPLICATES_PER_SIZE = 3
FIRST_SEED = 42


def make_instance(n, seed):
    """Create one reproducible instance using widths [100, 500] and demands [1, 50]."""
    generator = np.random.RandomState(seed)
    widths = generator.randint(100, 501, size=n).tolist()
    demands = generator.randint(1, 51, size=n).tolist()
    return {"W": W, "w": widths, "d": demands}


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    instance_index = 0

    for n in SIZES:
        for replicate in range(1, REPLICATES_PER_SIZE + 1):
            seed = FIRST_SEED + instance_index
            instance = make_instance(n, seed)
            file_name = "n%d_seed%d.json" % (n, replicate)
            path = os.path.join(OUTPUT_FOLDER, file_name)

            with open(path, "w") as file:
                json.dump(instance, file, indent=2)
                file.write("\n")

            print("Created %s (seed %d)" % (path, seed))
            instance_index += 1


if __name__ == "__main__":
    main()
