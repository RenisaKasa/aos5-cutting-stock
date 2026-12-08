"""
make_test_instances.py

Creates TEMPORARY test instances so you can try run_cg_benchmark.py
before Partner A delivers the official instances.

Same rules as the brief: W = 1000, widths between 100 and 500,
demands between 1 and 50, n = 10, 20, 40, 80 item types, 3 instances each.

The files go into test_instances/ (NOT instances/), so they never get
mixed up with the official benchmark files. Do not use these results
in the report.

Usage:
    python make_test_instances.py
"""

import json
import os
import random


OUTPUT_FOLDER = "test_instances"
W = 1000
SIZES = [10, 20, 40, 80]
SEEDS = [1, 2, 3]


def make_instance(n, seed):
    """Random instance with n item types. The seed makes it reproducible."""
    generator = random.Random(n * 100 + seed)
    w = []
    d = []
    for i in range(n):
        w.append(generator.randint(100, 500))
        d.append(generator.randint(1, 50))
    return {"W": W, "w": w, "d": d}


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    for n in SIZES:
        for seed in SEEDS:
            instance = make_instance(n, seed)
            file_name = "n%d_seed%d.json" % (n, seed)
            path = os.path.join(OUTPUT_FOLDER, file_name)
            with open(path, "w") as file:
                json.dump(instance, file)
            print("Created " + path)


if __name__ == "__main__":
    main()