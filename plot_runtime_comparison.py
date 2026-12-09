"""Plot mean and min/max runtime for CG and Kantorovich."""

import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS_FOLDER = "results"
CG_FILE = os.path.join(RESULTS_FOLDER, "cg_results.csv")
KANTOROVICH_FILE = os.path.join(RESULTS_FOLDER, "kantorovich_results.csv")
FIGURES_FOLDER = "figures"
OUTPUT_FILE = os.path.join(FIGURES_FOLDER, "figure2_runtime_comparison.png")
TIME_LIMIT_SEC = 600


def read_runtimes(path, runtime_field):
    runtimes = defaultdict(list)
    with open(path, "r", newline="") as source:
        for row in csv.DictReader(source):
            runtimes[int(row["n"])].append(float(row[runtime_field]))
    return runtimes


def add_series(axis, sizes, values, label, marker):
    means = []
    lower_errors = []
    upper_errors = []

    for size in sizes:
        observations = values[size]
        mean = sum(observations) / len(observations)
        means.append(mean)
        lower_errors.append(mean - min(observations))
        upper_errors.append(max(observations) - mean)

    axis.errorbar(
        sizes,
        means,
        yerr=[lower_errors, upper_errors],
        marker=marker,
        capsize=4,
        linewidth=2,
        label=label + " (mean; min/max)",
    )


def main():
    for path in (CG_FILE, KANTOROVICH_FILE):
        if not os.path.isfile(path):
            raise FileNotFoundError("Missing benchmark results: " + path)

    cg = read_runtimes(CG_FILE, "total_time_sec")
    kantorovich = read_runtimes(KANTOROVICH_FILE, "runtime_sec")
    sizes = sorted(cg)
    if sizes != sorted(kantorovich):
        raise ValueError("CG and Kantorovich results have different n values")
    if any(len(cg[size]) != len(kantorovich[size]) for size in sizes):
        raise ValueError("CG and Kantorovich results have different run counts")

    figure, axis = plt.subplots(figsize=(8, 5))
    add_series(axis, sizes, cg, "Column generation", "o")
    add_series(axis, sizes, kantorovich, "Kantorovich", "s")
    axis.axhline(TIME_LIMIT_SEC, color="red", linestyle="--",
                 label="600-second time limit")
    axis.set_yscale("log")
    axis.set_xlabel("Number of item types (n)")
    axis.set_ylabel("Runtime (seconds, log scale)")
    axis.set_title("Cutting-stock runtime comparison")
    axis.set_xticks(sizes)
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.tight_layout()

    os.makedirs(FIGURES_FOLDER, exist_ok=True)
    figure.savefig(OUTPUT_FILE, dpi=200)
    plt.close(figure)
    print("Saved " + OUTPUT_FILE)


if __name__ == "__main__":
    main()
