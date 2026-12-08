"""
plot_convergence.py

Figure 1: convergence of column generation on one instance.
Plots, for every iteration:
  - the LP value of the restricted master (upper bound on the LP optimum)
  - the Farley lower bound  lp_value / best knapsack value
The two lines meet when column generation stops at the LP optimum.

It reads the per-iteration log written by run_cg_benchmark.py:
    results/cg_iterations/<instance name>.csv

Usage:
    python plot_convergence.py                (uses n20_seed1)
    python plot_convergence.py n40_seed2      (any other instance)

Output:
    figures/figure1_convergence_<instance name>.png
"""

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")  # save to file only, no window
import matplotlib.pyplot as plt


ITERATIONS_FOLDER = os.path.join("results", "cg_iterations")
FIGURES_FOLDER = "figures"


def read_iteration_log(instance_name):
    """Read the iteration CSV and return three lists:
    iterations, LP values and Farley lower bounds."""
    path = os.path.join(ITERATIONS_FOLDER, instance_name + ".csv")
    iterations = []
    lp_values = []
    farley_bounds = []
    with open(path, "r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            iterations.append(int(row["iteration"]))
            lp_values.append(float(row["lp_value"]))
            farley_bounds.append(float(row["farley_lower_bound"]))
    return iterations, lp_values, farley_bounds


def main():
    if len(sys.argv) > 1:
        instance_name = sys.argv[1]
    else:
        instance_name = "n20_seed1"

    log_path = os.path.join(ITERATIONS_FOLDER, instance_name + ".csv")
    if not os.path.isfile(log_path):
        print("Log not found: " + log_path)
        print("Run run_cg_benchmark.py first.")
        return

    iterations, lp_values, farley_bounds = read_iteration_log(instance_name)
    final_lp = lp_values[len(lp_values) - 1]

    plt.figure(figsize=(8, 5))
    plt.plot(iterations, lp_values, marker="o", markersize=3,
             label="Restricted master LP value")
    plt.plot(iterations, farley_bounds, marker="s", markersize=3,
             label="Farley lower bound")
    plt.axhline(final_lp, color="gray", linestyle="--", linewidth=1,
                label="LP optimum = %.2f" % final_lp)

    plt.xlabel("Iteration")
    plt.ylabel("Number of rolls")
    plt.title("Column generation convergence (%s, %d iterations)"
              % (instance_name, len(iterations)))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    os.makedirs(FIGURES_FOLDER, exist_ok=True)
    output_path = os.path.join(FIGURES_FOLDER,
                               "figure1_convergence_" + instance_name + ".png")
    plt.savefig(output_path, dpi=200)
    plt.close()

    print("Iterations: %d" % len(iterations))
    print("First LP value: %.2f, final LP value: %.2f" % (lp_values[0], final_lp))
    print("Saved " + output_path)


if __name__ == "__main__":
    main()