"""
column_generation.py

Gilmore-Gomory column generation for the Cutting Stock Problem (AOS5, Part B).

Steps:
  1. Start the restricted master with one simple pattern per item.
  2. Solve the restricted master LP and read the duals pi.
  3. Solve the integer knapsack with profits pi (dynamic programming).
  4. If the reduced cost 1 - (best knapsack value) is negative, add the
     pattern and go back to step 2. Otherwise the LP is solved.
  5. Get an integer solution: solve the master as an integer program using
     only the generated patterns, and also try rounding up.

Run it with:
    python column_generation.py
This solves the 4-item example from the project brief.
Expected: 515.31 -> 485.17 -> 452.25, integer master = 453, rounding = 454.
"""

import json
import math
import time

import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds


# Tolerance for "reduced cost is negative"
REDUCED_COST_TOLERANCE = -1e-6


# ---------------------------------------------------------------------------
# Step 0: reading an instance
# ---------------------------------------------------------------------------

def load_instance(path):
    """Read an instance from a JSON file with keys "W", "w" and "d"."""
    with open(path, "r") as file:
        data = json.load(file)
    W = int(data["W"])
    w = []
    for width in data["w"]:
        w.append(int(width))
    d = []
    for demand in data["d"]:
        d.append(int(demand))
    return W, w, d


# ---------------------------------------------------------------------------
# Step 1: starting patterns
# ---------------------------------------------------------------------------

def make_initial_patterns(W, w):
    """One pattern per item: cut as many copies of item i as fit, W // w[i]."""
    n = len(w)
    patterns = []
    for i in range(n):
        pattern = [0] * n
        pattern[i] = W // w[i]
        patterns.append(pattern)
    return patterns


# ---------------------------------------------------------------------------
# Step 2: restricted master LP
# ---------------------------------------------------------------------------

def build_pattern_matrix(patterns, n):
    """Matrix A with one row per item and one column per pattern.
    A[i][p] = number of pieces of item i that pattern p produces."""
    number_of_patterns = len(patterns)
    A = np.zeros((n, number_of_patterns))
    for p in range(number_of_patterns):
        for i in range(n):
            A[i][p] = patterns[p][i]
    return A


def solve_master_lp(patterns, d):
    """Solve the restricted master LP:
        minimize   sum over p of lambda_p
        subject to sum over p of a_ip * lambda_p >= d_i   for every item i
                   lambda_p >= 0

    linprog only accepts "<=" constraints, so we write the demand rows as
        -A * lambda <= -d
    The dual values linprog returns (marginals) are for the "<=" rows, so
    they come out with the opposite sign. We flip the sign to get pi >= 0.

    Returns (lp_value, lambda_values, pi).
    """
    n = len(d)
    A = build_pattern_matrix(patterns, n)
    number_of_patterns = len(patterns)

    cost = np.ones(number_of_patterns)
    A_ub = -A
    b_ub = -np.array(d, dtype=float)

    result = linprog(cost, A_ub=A_ub, b_ub=b_ub,
                     bounds=(0, None), method="highs")
    if result.status != 0:
        raise RuntimeError("Master LP failed: " + result.message)

    lp_value = result.fun
    lambda_values = result.x

    pi = []
    for i in range(n):
        pi.append(-result.ineqlin.marginals[i])

    return lp_value, lambda_values, pi


# ---------------------------------------------------------------------------
# Step 3: knapsack pricing problem (dynamic programming)
# ---------------------------------------------------------------------------

def solve_knapsack(W, w, pi):
    """Integer (unbounded) knapsack:
        maximize   sum of pi_i * a_i
        subject to sum of w_i * a_i <= W,  a_i non-negative integers

    best_value[c] = best profit using total width at most c.
    Recurrence:
        best_value[c] = max( best_value[c - 1],
                             best_value[c - w_i] + pi_i  for every item i with w_i <= c )
    last_item[c] remembers which item was added at capacity c
    (-1 means "nothing added, same as c - 1"), so we can rebuild the pattern.

    Returns (best value, pattern as a list of counts).
    """
    n = len(w)
    best_value = [0.0] * (W + 1)
    last_item = [-1] * (W + 1)

    for c in range(1, W + 1):
        # Option 1: leave one unit of width unused
        best_value[c] = best_value[c - 1]
        last_item[c] = -1
        # Option 2: add one piece of item i
        for i in range(n):
            if w[i] <= c:
                candidate = best_value[c - w[i]] + pi[i]
                if candidate > best_value[c] + 1e-12:
                    best_value[c] = candidate
                    last_item[c] = i

    # Rebuild the pattern by walking back from capacity W
    pattern = [0] * n
    c = W
    while c > 0:
        i = last_item[c]
        if i == -1:
            c = c - 1
        else:
            pattern[i] = pattern[i] + 1
            c = c - w[i]

    return best_value[W], pattern


# ---------------------------------------------------------------------------
# Step 4: the column generation loop
# ---------------------------------------------------------------------------

def run_column_generation(W, w, d, verbose=True):
    """Run column generation until no pattern has negative reduced cost.

    Returns a dictionary with:
        patterns       all generated patterns
        lp_value       final LP bound
        lambda_values  final LP solution
        pi             final duals
        log            list of per-iteration records
        runtime_sec    total time
    """
    start_time = time.time()
    patterns = make_initial_patterns(W, w)
    log = []
    iteration = 0

    if verbose:
        print("iter |   LP value |  min reduced cost |  Farley LB | patterns | new pattern")
        print("-" * 85)

    while True:
        iteration = iteration + 1

        # Step 2: solve the restricted master LP and read the duals
        lp_value, lambda_values, pi = solve_master_lp(patterns, d)

        # Step 3: pricing problem
        knapsack_value, new_pattern = solve_knapsack(W, w, pi)
        reduced_cost = 1.0 - knapsack_value

        # Farley lower bound: scaling pi by 1 / knapsack_value makes it dual
        # feasible, so lp_value / knapsack_value is a valid lower bound.
        if knapsack_value > 1.0:
            farley_lower_bound = lp_value / knapsack_value
        else:
            farley_lower_bound = lp_value

        elapsed = time.time() - start_time
        record = {
            "iteration": iteration,
            "lp_value": lp_value,
            "min_reduced_cost": reduced_cost,
            "farley_lower_bound": farley_lower_bound,
            "num_patterns": len(patterns),
            "elapsed_sec": elapsed,
        }
        log.append(record)

        stop = reduced_cost >= REDUCED_COST_TOLERANCE

        if verbose:
            if stop:
                pattern_text = "none (stop)"
            else:
                pattern_text = str(new_pattern)
            print("%4d | %10.2f | %17.4f | %10.2f | %8d | %s"
                  % (iteration, lp_value, reduced_cost,
                     farley_lower_bound, len(patterns), pattern_text))

        # Step 4: stop or add the new column
        if stop:
            break
        patterns.append(new_pattern)

    total_time = time.time() - start_time
    return {
        "patterns": patterns,
        "lp_value": lp_value,
        "lambda_values": lambda_values,
        "pi": pi,
        "log": log,
        "runtime_sec": total_time,
    }


# ---------------------------------------------------------------------------
# Step 5: integer solution from the generated patterns
# ---------------------------------------------------------------------------

def solve_integer_master(patterns, d, time_limit=600):
    """Solve the master problem as an integer program, using only the
    generated patterns:
        minimize   sum of lambda_p
        subject to A * lambda >= d,  lambda_p non-negative integers

    Returns (number of rolls, integer lambda values).
    """
    n = len(d)
    A = build_pattern_matrix(patterns, n)
    number_of_patterns = len(patterns)

    cost = np.ones(number_of_patterns)
    demand_constraint = LinearConstraint(A, lb=np.array(d, dtype=float), ub=np.inf)
    integrality = np.ones(number_of_patterns)
    bounds = Bounds(0, np.inf)

    result = milp(cost, constraints=demand_constraint,
                  integrality=integrality, bounds=bounds,
                  options={"time_limit": time_limit})
    if result.x is None:
        raise RuntimeError("Integer master failed: " + result.message)

    integer_lambda = []
    for value in result.x:
        integer_lambda.append(int(round(value)))

    total_rolls = 0
    for value in integer_lambda:
        total_rolls = total_rolls + value

    return total_rolls, integer_lambda


def naive_rounding(lambda_values):
    """Round every LP value up. This is always feasible because the
    patterns only cover more demand when lambda grows."""
    total = 0
    for value in lambda_values:
        total = total + math.ceil(value - 1e-9)
    return total


# ---------------------------------------------------------------------------
# Full solve: column generation + integer solution, with a summary
# ---------------------------------------------------------------------------

def solve_cutting_stock(W, w, d, verbose=True):
    """Run all 5 steps and return a summary dictionary."""
    cg = run_column_generation(W, w, d, verbose=verbose)

    ip_start = time.time()
    ip_rolls, integer_lambda = solve_integer_master(cg["patterns"], d)
    ip_time = time.time() - ip_start

    rounded_rolls = naive_rounding(cg["lambda_values"])

    lp_value = cg["lp_value"]
    lp_ceiling = math.ceil(lp_value - 1e-9)
    # Gap of the integer solution to the LP bound (rounded up, since any
    # integer solution needs at least ceil(LP) rolls)
    gap_ip = (ip_rolls - lp_ceiling) / lp_ceiling
    gap_rounding = (rounded_rolls - lp_ceiling) / lp_ceiling

    summary = {
        "lp_value": lp_value,
        "lp_ceiling": lp_ceiling,
        "ip_rolls": ip_rolls,
        "rounded_rolls": rounded_rolls,
        "gap_ip": gap_ip,
        "gap_rounding": gap_rounding,
        "iterations": len(cg["log"]),
        "num_patterns": len(cg["patterns"]),
        "cg_time_sec": cg["runtime_sec"],
        "ip_time_sec": ip_time,
        "total_time_sec": cg["runtime_sec"] + ip_time,
        "patterns": cg["patterns"],
        "integer_lambda": integer_lambda,
        "lambda_values": cg["lambda_values"],
        "log": cg["log"],
    }

    if verbose:
        print_summary(summary)

    return summary


def print_summary(summary):
    print()
    print("LP bound:                  %.2f  (so at least %d rolls)"
          % (summary["lp_value"], summary["lp_ceiling"]))
    print("Integer master (generated patterns): %d rolls, gap to ceil(LP) = %.2f%%"
          % (summary["ip_rolls"], 100 * summary["gap_ip"]))
    print("Naive rounding up:         %d rolls, gap to ceil(LP) = %.2f%%"
          % (summary["rounded_rolls"], 100 * summary["gap_rounding"]))
    print("Iterations: %d, patterns: %d, time: %.3f s"
          % (summary["iterations"], summary["num_patterns"],
             summary["total_time_sec"]))

    print()
    print("Fractional LP solution (patterns with lambda > 0):")
    for p in range(len(summary["patterns"])):
        value = summary["lambda_values"][p]
        if value > 1e-9:
            print("  %8.2f x %s" % (value, summary["patterns"][p]))

    print()
    print("Cutting plan (integer master):")
    for p in range(len(summary["patterns"])):
        count = summary["integer_lambda"][p]
        if count > 0:
            print("  %6d rolls x pattern %s" % (count, summary["patterns"][p]))


# ---------------------------------------------------------------------------
# Test on the 4-item example from the brief
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    W = 100
    w = [45, 36, 31, 14]
    d = [97, 610, 395, 211]

    print("4-item example: W = %d, w = %s, d = %s" % (W, w, d))
    print()
    solve_cutting_stock(W, w, d)