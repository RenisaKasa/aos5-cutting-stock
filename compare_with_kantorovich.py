"""
compare_with_kantorovich.py

Joins the column generation results with Partner A's Kantorovich results,
instance by instance, and answers the brief's questions:
  - Did the compact model ever find a better integer solution than CG?
  - Which LP bound is stronger?
  - What is the largest n each method solves within the time limit?

Inputs (both made on the same computer):
    results/cg_results.csv            from run_cg_benchmark.py
    results/kantorovich_results.csv   from Partner A

The Kantorovich file must have at least these columns
(agree on the exact names with Partner A):
    instance        same names as cg_results.csv, e.g. n20_seed1
    lp_relaxation   LP relaxation value of the compact model
    best_solution   best integer solution found (number of rolls)
    best_bound      best lower bound when the run stopped
    gap_pct         MIP gap in percent when the run stopped
    runtime_sec     run time (600 if it hit the time limit)

Usage:
    python compare_with_kantorovich.py

Output:
    results/comparison.csv
"""

import csv
import os
from collections import defaultdict


RESULTS_FOLDER = "results"
CG_FILE = os.path.join(RESULTS_FOLDER, "cg_results.csv")
KANTOROVICH_FILE = os.path.join(RESULTS_FOLDER, "kantorovich_results.csv")
OUTPUT_FILE = os.path.join(RESULTS_FOLDER, "comparison.csv")

TIME_LIMIT_SEC = 600
GAP_TOLERANCE_PCT = 1e-6


def optional_float(value):
    """Parse an optional CSV number, treating an empty cell as unavailable."""
    if value is None or value == "":
        return None
    return float(value)


def csv_bool(value):
    return str(value).strip().lower() in ("1", "true", "yes")


def format_optional(value, precision=2):
    if value is None:
        return "-"
    return ("%%.%df" % precision) % value


def read_csv_by_instance(path):
    """Read a CSV file into a dictionary: instance name -> row."""
    rows = {}
    with open(path, "r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows[row["instance"]] = row
    return rows


def main():
    for path in [CG_FILE, KANTOROVICH_FILE]:
        if not os.path.isfile(path):
            print("Missing " + path)
            return

    cg_rows = read_csv_by_instance(CG_FILE)
    kant_rows = read_csv_by_instance(KANTOROVICH_FILE)

    # Instances that are in both files, smallest n first
    common = []
    for name in cg_rows:
        if name in kant_rows:
            common.append((int(cg_rows[name]["n"]), name))
        else:
            print("Warning: " + name + " has no Kantorovich result")
    common.sort()

    header = ["instance", "n",
              "kant_lp", "cg_lp", "cg_ip",
              "kant_best", "kant_bound", "kant_gap_pct",
              "kant_time_sec", "cg_time_sec",
              "better_integer_solution"]
    output_rows = []

    kant_proven_by_n = defaultdict(list)
    cg_proven_by_n = defaultdict(list)
    cg_proven_optimal = 0
    kantorovich_better = []

    print("%-12s %3s | %8s %8s | %6s %9s %9s %7s | %9s %8s | %s"
          % ("instance", "n", "Kant LP", "CG LP", "CG IP", "Kant best",
             "Kant bnd", "gap %", "Kant time", "CG time", "better"))
    print("-" * 110)

    for entry in common:
        n = entry[0]
        name = entry[1]
        cg = cg_rows[name]
        kant = kant_rows[name]

        cg_lp = float(cg["lp_value"])
        cg_ip = int(cg["ip_rolls"])
        cg_time = float(cg["total_time_sec"])
        kant_lp = optional_float(kant.get("lp_relaxation"))
        kant_bound = optional_float(kant.get("best_bound"))
        kant_gap = optional_float(kant.get("gap_pct"))
        kant_time = float(kant["runtime_sec"])

        # Kantorovich may have no integer solution at all if it timed out early
        if kant.get("best_solution", "") == "":
            kant_best = None
        else:
            kant_best = int(round(float(kant["best_solution"])))

        if kant_best is None:
            better = "CG (Kant found none)"
        elif kant_best < cg_ip:
            better = "Kantorovich"
            kantorovich_better.append(name)
        elif kant_best > cg_ip:
            better = "CG"
        else:
            better = "equal"

        # "Solved" = proven optimal within the time limit
        # The CG integer solution is proven optimal when it reaches ceil(LP)
        cg_is_proven = (
            cg_ip == int(cg["lp_ceiling"]) and cg_time < TIME_LIMIT_SEC
        )
        cg_proven_by_n[n].append(cg_is_proven)
        if cg_is_proven:
            cg_proven_optimal = cg_proven_optimal + 1

        if "status" in kant:
            kant_is_proven = (
                kant["status"] == "optimal"
                and not csv_bool(kant.get("timed_out", ""))
            )
        else:
            kant_is_proven = (
                kant_gap is not None
                and kant_gap <= GAP_TOLERANCE_PCT
                and kant_time < TIME_LIMIT_SEC
            )
        kant_proven_by_n[n].append(kant_is_proven)

        if kant_best is None:
            kant_best_text = "-"
        else:
            kant_best_text = str(kant_best)

        print("%-12s %3d | %8s %8.2f | %6d %9s %9s %7s | %9.2f %8.2f | %s"
              % (name, n, format_optional(kant_lp), cg_lp, cg_ip,
                 kant_best_text, format_optional(kant_bound),
                 format_optional(kant_gap), kant_time, cg_time, better))

        output_rows.append([name, n, kant_lp, cg_lp, cg_ip,
                            kant_best_text,
                            "" if kant_bound is None else kant_bound,
                            "" if kant_gap is None else kant_gap,
                            kant_time, cg_time, better])

    largest_n_kant = max(
        (n for n, results in kant_proven_by_n.items() if all(results)),
        default=0,
    )
    largest_n_cg = max(
        (n for n, results in cg_proven_by_n.items() if all(results)),
        default=0,
    )

    with open(OUTPUT_FILE, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for row in output_rows:
            writer.writerow(row)

    print()
    print("Largest n finished within %d s:" % TIME_LIMIT_SEC)
    print("  Kantorovich (proven optimal, gap 0):        %d" % largest_n_kant)
    print("  Column generation (LP optimum + integer):   %d" % largest_n_cg)
    print()
    print("CG integer solutions proven optimal (IP = ceil(LP)): %d of %d instances"
          % (cg_proven_optimal, len(common)))
    print()
    if len(kantorovich_better) == 0:
        print("Kantorovich never found a better integer solution than CG.")
    else:
        print("Kantorovich found a better integer solution on: "
              + ", ".join(kantorovich_better))
        print("(CG's integer master only uses the generated patterns, so it can")
        print(" miss a pattern needed for the true integer optimum.)")
    print()
    print("Saved " + OUTPUT_FILE)


if __name__ == "__main__":
    main()