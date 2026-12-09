"""Run the Kantorovich model on the official Part B instances."""

import csv
import os

from column_generation import load_instance
from kantorovich import solve_kantorovich


INSTANCE_FOLDER = "instances"
RESULTS_FOLDER = "results"
OUTPUT_FILE = os.path.join(RESULTS_FOLDER, "kantorovich_results.csv")
TIME_LIMIT_SEC = 600

FIELDS = [
    "instance",
    "n",
    "W",
    "K",
    "variable_count",
    "constraint_count",
    "lp_relaxation",
    "best_solution",
    "best_bound",
    "gap_pct",
    "lp_runtime_sec",
    "mip_runtime_sec",
    "runtime_sec",
    "timed_out",
    "status",
    "status_code",
    "time_limit_sec",
]


def main():
    if not os.path.isdir(INSTANCE_FOLDER):
        raise FileNotFoundError("Instance folder not found: " + INSTANCE_FOLDER)

    instance_files = sorted(
        file_name for file_name in os.listdir(INSTANCE_FOLDER)
        if file_name.endswith(".json")
    )
    if not instance_files:
        raise RuntimeError("No JSON instances found in " + INSTANCE_FOLDER)

    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    with open(OUTPUT_FILE, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        output.flush()

        print("Found %d instances in %s" %
              (len(instance_files), INSTANCE_FOLDER), flush=True)

        for file_name in instance_files:
            path = os.path.join(INSTANCE_FOLDER, file_name)
            W, w, d = load_instance(path)
            result = solve_kantorovich(W, w, d, time_limit=TIME_LIMIT_SEC)
            runtime = result["lp_runtime_sec"] + result["runtime_sec"]

            row = {
                "instance": os.path.splitext(file_name)[0],
                "n": len(w),
                "W": W,
                "K": result["K"],
                "variable_count": result["variable_count"],
                "constraint_count": result["constraint_count"],
                "lp_relaxation": result["lp_relaxation"],
                "best_solution": result["best_solution"],
                "best_bound": result["best_bound"],
                "gap_pct": result["gap_pct"],
                "lp_runtime_sec": result["lp_runtime_sec"],
                "mip_runtime_sec": result["runtime_sec"],
                "runtime_sec": runtime,
                "timed_out": result["timed_out"],
                "status": result["status"],
                "status_code": result["status_code"],
                "time_limit_sec": TIME_LIMIT_SEC,
            }
            writer.writerow(row)
            output.flush()

            print(
                "%-14s n=%2d K=%4d LP=%10.2f incumbent=%s bound=%s "
                "gap=%s%% runtime=%.2fs status=%s" %
                (row["instance"], row["n"], row["K"],
                 row["lp_relaxation"],
                 "-" if row["best_solution"] is None else row["best_solution"],
                 "-" if row["best_bound"] is None else
                 "%.2f" % row["best_bound"],
                 "-" if row["gap_pct"] is None else "%.3f" % row["gap_pct"],
                 row["runtime_sec"], row["status"]),
                flush=True,
            )

    print("Saved " + OUTPUT_FILE, flush=True)


if __name__ == "__main__":
    main()
