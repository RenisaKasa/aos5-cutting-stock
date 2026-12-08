"""
run_cg_benchmark.py

Runs column generation + the integer master on every instance file in a
folder and saves the results as CSV files, for the comparison with the
Kantorovich compact model (AOS5, Part B).

Usage:
    python run_cg_benchmark.py                  (uses the folder "instances")
    python run_cg_benchmark.py test_instances   (uses another folder)

Outputs:
    results/cg_results.csv
        one row per instance (LP bound, patterns, integer solution, gaps, time)
    results/cg_iterations/<instance name>.csv
        one row per column generation iteration (used for Figure 1)
"""

import csv
import math
import os
import sys

from column_generation import load_instance, solve_cutting_stock


RESULTS_FOLDER = "results"
ITERATIONS_FOLDER = os.path.join(RESULTS_FOLDER, "cg_iterations")


def find_instance_files(folder):
    """Return the paths of all .json files in the folder, smallest n first."""
    files_with_size = []
    for file_name in os.listdir(folder):
        if file_name.endswith(".json"):
            path = os.path.join(folder, file_name)
            W, w, d = load_instance(path)
            files_with_size.append((len(w), file_name, path))

    # Sort by number of item types, then by file name
    files_with_size.sort()

    paths = []
    for entry in files_with_size:
        paths.append(entry[2])
    return paths


def save_iteration_log(instance_name, log):
    """Save the per-iteration log of one instance to its own CSV file."""
    path = os.path.join(ITERATIONS_FOLDER, instance_name + ".csv")
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["iteration", "lp_value", "min_reduced_cost",
                         "farley_lower_bound", "num_patterns", "elapsed_sec"])
        for record in log:
            writer.writerow([record["iteration"],
                             round(record["lp_value"], 4),
                             round(record["min_reduced_cost"], 6),
                             round(record["farley_lower_bound"], 4),
                             record["num_patterns"],
                             round(record["elapsed_sec"], 4)])


def main():
    # Which folder to read instances from
    if len(sys.argv) > 1:
        instance_folder = sys.argv[1]
    else:
        instance_folder = "instances"

    if not os.path.isdir(instance_folder):
        print("Folder not found: " + instance_folder)
        return

    instance_files = find_instance_files(instance_folder)
    if len(instance_files) == 0:
        print("No .json files found in " + instance_folder)
        return

    os.makedirs(ITERATIONS_FOLDER, exist_ok=True)

    header = ["instance", "n", "W", "total_demand",
              "lp_value", "lp_ceiling", "iterations", "num_patterns",
              "ip_rolls", "rounded_rolls",
              "gap_ip_to_lp_pct", "gap_ip_to_ceil_lp_pct",
              "gap_rounding_to_ceil_lp_pct",
              "cg_time_sec", "ip_time_sec", "total_time_sec"]
    rows = []

    print("Found %d instances in %s" % (len(instance_files), instance_folder))
    print()
    print("%-14s %4s %10s %6s %8s %8s %8s %9s"
          % ("instance", "n", "LP", "iters", "patterns", "IP", "rounded", "time (s)"))
    print("-" * 75)

    for path in instance_files:
        instance_name = os.path.splitext(os.path.basename(path))[0]
        W, w, d = load_instance(path)

        summary = solve_cutting_stock(W, w, d, verbose=False)

        total_demand = 0
        for demand in d:
            total_demand = total_demand + demand

        lp_value = summary["lp_value"]
        ip_rolls = summary["ip_rolls"]
        # Gap to the LP bound itself, as asked in the brief
        gap_ip_to_lp = (ip_rolls - lp_value) / lp_value

        row = [instance_name, len(w), W, total_demand,
               round(lp_value, 4), summary["lp_ceiling"],
               summary["iterations"], summary["num_patterns"],
               ip_rolls, summary["rounded_rolls"],
               round(100 * gap_ip_to_lp, 4),
               round(100 * summary["gap_ip"], 4),
               round(100 * summary["gap_rounding"], 4),
               round(summary["cg_time_sec"], 4),
               round(summary["ip_time_sec"], 4),
               round(summary["total_time_sec"], 4)]
        rows.append(row)

        save_iteration_log(instance_name, summary["log"])

        print("%-14s %4d %10.2f %6d %8d %8d %8d %9.3f"
              % (instance_name, len(w), lp_value, summary["iterations"],
                 summary["num_patterns"], ip_rolls, summary["rounded_rolls"],
                 summary["total_time_sec"]))

    results_path = os.path.join(RESULTS_FOLDER, "cg_results.csv")
    with open(results_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)

    print()
    print("Saved " + results_path)
    print("Saved iteration logs in " + ITERATIONS_FOLDER)


if __name__ == "__main__":
    main()