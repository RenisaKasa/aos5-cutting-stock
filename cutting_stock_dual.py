"""
cutting_stock_dual.py

Extension (AOS5, Part B): dual cutting planes vs primal column generation.

The cutting stock LP can be solved from two sides:

  PRIMAL (column generation)
      minimize   sum over p of c_p * lambda_p
      subject to sum over p of a_ip * lambda_p >= d_i     for every item i
                 lambda_p >= 0
      Too many columns (patterns) -> add a column when the knapsack finds a
      pattern with negative reduced cost  c_p - sum_i pi_i * a_ip.

  DUAL (cutting planes)
      maximize   sum over i of d_i * y_i
      subject to sum over i of a_ip * y_i <= c_p          for every pattern p
                 y_i >= 0
      Too many constraints -> add a constraint (a cut) when the knapsack finds
      a pattern whose constraint is violated:  sum_i a_ip * y_i > c_p.

The knapsack is the same in both methods: in the primal it is the "pricing
problem", in the dual it is the "separation problem". Adding a column to the
primal is exactly adding a cut to the dual, so both methods give the same
value in every round.

This file supports several stock types (lengths L_j with costs c_j), which is
needed for the 1961 Gilmore-Gomory example. The single-roll case of the
brief is just one stock type with cost 1.

Run it with:
    python cutting_stock_dual.py
It solves both examples with both methods, prints the rounds side by side,
and saves results/primal_dual_<example>.csv for plot_primal_dual.py.
"""

import csv
import os

import numpy as np
from scipy.optimize import linprog

from column_generation import solve_knapsack


TOLERANCE = 1e-6
RESULTS_FOLDER = "results"


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------
# A pattern is stored as a dictionary:
#     {"stock": j, "counts": [a_1, ..., a_n], "cost": c_j}
# meaning: cut one roll of stock type j into a_i pieces of item i.

def make_initial_patterns(lengths, stock_lengths, stock_costs):
    """One pattern per item, using the first stock type:
    cut as many copies of item i as fit, L_0 // l_i.
    With a single stock type this is the same rule as the brief."""
    n = len(lengths)
    patterns = []
    for i in range(n):
        counts = [0] * n
        counts[i] = stock_lengths[0] // lengths[i]
        patterns.append({"stock": 0, "counts": counts, "cost": stock_costs[0]})
    return patterns


def find_best_pattern(lengths, stock_lengths, stock_costs, prices):
    """Solve one knapsack per stock type with profits = prices.

    For stock type j the knapsack value is  max sum_i prices_i * a_i
    over patterns that fit in length L_j.
    violation_j = knapsack value - c_j
      (primal view: minus the reduced cost of that pattern;
       dual view: how much the dual constraint of that pattern is broken)

    Returns:
        best_pattern     the pattern with the largest violation
        best_violation   its violation
        theta            max over j of (knapsack value / c_j), for Farley
    """
    best_pattern = None
    best_violation = None
    theta = 0.0

    for j in range(len(stock_lengths)):
        value, counts = solve_knapsack(stock_lengths[j], lengths, prices)
        violation = value - stock_costs[j]
        if best_violation is None or violation > best_violation + 1e-12:
            best_violation = violation
            best_pattern = {"stock": j, "counts": counts, "cost": stock_costs[j]}
        ratio = value / stock_costs[j]
        if ratio > theta:
            theta = ratio

    return best_pattern, best_violation, theta


# ---------------------------------------------------------------------------
# The two LPs
# ---------------------------------------------------------------------------

def solve_restricted_primal(patterns, demands):
    """Restricted primal (master) LP. Returns (value, lambda, pi)."""
    n = len(demands)
    number_of_patterns = len(patterns)

    cost = np.zeros(number_of_patterns)
    A = np.zeros((n, number_of_patterns))
    for p in range(number_of_patterns):
        cost[p] = patterns[p]["cost"]
        for i in range(n):
            A[i][p] = patterns[p]["counts"][i]

    # Demand rows written as -A * lambda <= -d for linprog
    result = linprog(cost, A_ub=-A, b_ub=-np.array(demands, dtype=float),
                     bounds=(0, None), method="highs")
    if result.status != 0:
        raise RuntimeError("Primal LP failed: " + result.message)

    pi = []
    for i in range(n):
        pi.append(-result.ineqlin.marginals[i])
    return result.fun, result.x, pi


def solve_restricted_dual(patterns, demands):
    """Restricted dual LP, with one constraint per known pattern.
        maximize sum_i d_i * y_i  ->  linprog minimizes  -sum_i d_i * y_i
    Returns (value, y)."""
    n = len(demands)
    number_of_patterns = len(patterns)

    A_ub = np.zeros((number_of_patterns, n))
    b_ub = np.zeros(number_of_patterns)
    for p in range(number_of_patterns):
        b_ub[p] = patterns[p]["cost"]
        for i in range(n):
            A_ub[p][i] = patterns[p]["counts"][i]

    objective = -np.array(demands, dtype=float)
    result = linprog(objective, A_ub=A_ub, b_ub=b_ub,
                     bounds=(0, None), method="highs")
    if result.status != 0:
        raise RuntimeError("Dual LP failed: " + result.message)

    y = []
    for i in range(n):
        y.append(result.x[i])
    return -result.fun, y


# ---------------------------------------------------------------------------
# Method 1: dual cutting planes
# ---------------------------------------------------------------------------

def run_dual_cutting_planes(lengths, demands, stock_lengths, stock_costs):
    """Add violated pattern constraints to the dual until none is violated.
    Returns (rounds log, final patterns)."""
    patterns = make_initial_patterns(lengths, stock_lengths, stock_costs)
    rounds = []

    while True:
        dual_value, y = solve_restricted_dual(patterns, demands)
        pattern, violation, theta = find_best_pattern(
            lengths, stock_lengths, stock_costs, y)

        # Farley: y / theta satisfies every pattern constraint, so
        # dual_value / theta is a lower bound on the LP optimum.
        if theta > 1.0:
            lower_bound = dual_value / theta
        else:
            lower_bound = dual_value

        stop = violation <= TOLERANCE
        record = {"round": len(rounds) + 1,
                  "value": dual_value,
                  "lower_bound": lower_bound,
                  "violation": violation,
                  "prices": y,
                  "pattern": None if stop else pattern}
        rounds.append(record)

        if stop:
            break
        patterns.append(pattern)   # add the cut

    return rounds, patterns


# ---------------------------------------------------------------------------
# Method 2: primal column generation
# ---------------------------------------------------------------------------

def run_primal_column_generation(lengths, demands, stock_lengths, stock_costs):
    """Add columns with negative reduced cost to the primal until none exists.
    Returns (rounds log, final patterns, final lambda)."""
    patterns = make_initial_patterns(lengths, stock_lengths, stock_costs)
    rounds = []

    while True:
        primal_value, lambda_values, pi = solve_restricted_primal(patterns, demands)
        pattern, violation, theta = find_best_pattern(
            lengths, stock_lengths, stock_costs, pi)

        stop = violation <= TOLERANCE
        record = {"round": len(rounds) + 1,
                  "value": primal_value,
                  "reduced_cost": -violation,
                  "prices": pi,
                  "pattern": None if stop else pattern}
        rounds.append(record)

        if stop:
            break
        patterns.append(pattern)   # add the column

    return rounds, patterns, lambda_values


# ---------------------------------------------------------------------------
# Comparison of both methods on one example
# ---------------------------------------------------------------------------

def pattern_text(pattern, stock_lengths):
    if pattern is None:
        return "none (optimal)"
    return "%s on L=%d" % (pattern["counts"], stock_lengths[pattern["stock"]])


def compare_methods(name, lengths, demands, stock_lengths, stock_costs):
    print("=" * 100)
    print("Example: " + name)
    print("  piece lengths %s, demands %s" % (lengths, demands))
    print("  stock lengths %s, costs %s" % (stock_lengths, stock_costs))
    print()

    dual_rounds, dual_patterns = run_dual_cutting_planes(
        lengths, demands, stock_lengths, stock_costs)
    primal_rounds, primal_patterns, lambda_values = run_primal_column_generation(
        lengths, demands, stock_lengths, stock_costs)

    print("round | dual LP (cuts) | primal LP (columns) | Farley LB | "
          "violation | pattern added (cuts)      | same pattern?")
    print("-" * 100)

    number_of_rounds = max(len(dual_rounds), len(primal_rounds))
    rows = []
    all_match = True
    for r in range(number_of_rounds):
        if r < len(dual_rounds):
            dual = dual_rounds[r]
        else:
            dual = None
        if r < len(primal_rounds):
            primal = primal_rounds[r]
        else:
            primal = None

        same = False
        if dual is not None and primal is not None:
            same_value = abs(dual["value"] - primal["value"]) < 1e-6
            same_pattern = dual["pattern"] == primal["pattern"]
            same = same_value and same_pattern
        if not same:
            all_match = False

        dual_value_text = "%14.2f" % dual["value"] if dual else "%14s" % "-"
        primal_value_text = "%19.2f" % primal["value"] if primal else "%19s" % "-"
        lower_text = "%9.2f" % dual["lower_bound"] if dual else "%9s" % "-"
        violation_text = "%9.3f" % max(dual["violation"], 0.0) if dual else "%9s" % "-"
        added_text = pattern_text(dual["pattern"], stock_lengths) if dual else "-"

        print("%5d | %s | %s | %s | %s | %-25s | %s"
              % (r + 1, dual_value_text, primal_value_text, lower_text,
                 violation_text, added_text, "yes" if same else "NO"))

        rows.append([r + 1,
                     round(dual["value"], 4) if dual else "",
                     round(primal["value"], 4) if primal else "",
                     round(dual["lower_bound"], 4) if dual else "",
                     round(max(dual["violation"], 0.0), 4) if dual else "",
                     added_text])

    print()
    if all_match:
        print("Both methods add the same pattern and reach the same value "
              "in every round.")
    else:
        print("The methods took different paths (possible when the dual "
              "solution is not unique), but the final values are:")
    print("Final LP value: dual = %.4f, primal = %.4f"
          % (dual_rounds[len(dual_rounds) - 1]["value"],
             primal_rounds[len(primal_rounds) - 1]["value"]))

    print()
    print("Primal solution (rolls cut with each pattern):")
    for p in range(len(primal_patterns)):
        if lambda_values[p] > 1e-9:
            print("  %8.2f x %s" % (lambda_values[p],
                                    pattern_text(primal_patterns[p], stock_lengths)))
    print()

    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    path = os.path.join(RESULTS_FOLDER, "primal_dual_" + name + ".csv")
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["round", "dual_lp_value", "primal_lp_value",
                         "farley_lower_bound", "violation", "pattern_added"])
        for row in rows:
            writer.writerow(row)
    print("Saved " + path)
    print()


if __name__ == "__main__":
    # Example 1: the 4-item lecture example (one roll type, cost 1 per roll)
    compare_methods("lecture_4_items",
                    lengths=[45, 36, 31, 14],
                    demands=[97, 610, 395, 211],
                    stock_lengths=[100],
                    stock_costs=[1])

    # Example 2: Gilmore and Gomory (1961), three stock types with costs
    compare_methods("gilmore_gomory_1961",
                    lengths=[2, 3, 4],
                    demands=[20, 10, 20],
                    stock_lengths=[5, 6, 9],
                    stock_costs=[6, 7, 10])