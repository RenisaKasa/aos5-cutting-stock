"""First-Fit Decreasing and the compact Kantorovich cutting-stock model."""

import operator
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import lil_matrix, vstack


def _validate_instance(W, w, d):
    """Return integer instance data, rejecting invalid widths or demands."""
    try:
        W = operator.index(W)
        widths = [operator.index(value) for value in w]
        demands = [operator.index(value) for value in d]
    except TypeError:
        raise ValueError("W, widths, and demands must be integers")

    if W <= 0:
        raise ValueError("W must be positive")
    if len(widths) != len(demands):
        raise ValueError("widths and demands must have the same length")
    if any(width <= 0 or width > W for width in widths):
        raise ValueError("every item width must be between 1 and W")
    if any(demand < 0 for demand in demands):
        raise ValueError("demands must be non-negative")

    return W, widths, demands


def first_fit_decreasing(W, w, d):
    """Return the number of rolls used by First-Fit Decreasing.

    Demands are expanded into individual pieces, sorted by decreasing width,
    and placed into the first existing roll with enough remaining capacity.
    """
    W, widths, demands = _validate_instance(W, w, d)

    pieces = []
    for width, demand in zip(widths, demands):
        pieces.extend([width] * demand)
    pieces.sort(reverse=True)

    remaining_capacity = []
    for width in pieces:
        for roll_index, remaining in enumerate(remaining_capacity):
            if remaining >= width:
                remaining_capacity[roll_index] -= width
                break
        else:
            remaining_capacity.append(W - width)

    return len(remaining_capacity)


def solve_kantorovich(W, w, d, time_limit=600):
    """Solve the Kantorovich LP relaxation and integer model.

    The roll bound K is computed with First-Fit Decreasing. Returns the LP
    value, MIP incumbent/bound/gap/status, runtimes, model sizes, and the
    incumbent roll assignment when one is available.
    """
    W, widths, demands = _validate_instance(W, w, d)
    if time_limit <= 0:
        raise ValueError("time_limit must be positive")

    n = len(widths)
    K = first_fit_decreasing(W, widths, demands)
    variable_count = K * (n + 1)
    constraint_count = n + K

    if K == 0:
        return {
            "K": 0,
            "variable_count": 0,
            "constraint_count": n,
            "lp_relaxation": 0.0,
            "lp_runtime_sec": 0.0,
            "best_solution": 0,
            "best_bound": 0.0,
            "gap_pct": 0.0,
            "runtime_sec": 0.0,
            "status": "optimal",
            "status_code": 0,
            "timed_out": False,
            "y": [],
            "z": [[] for _ in widths],
        }

    # Variables are y_k first, followed by z_ik in item-major order.
    def z_index(item, roll):
        return K + item * K + roll

    variable_count = K * (n + 1)
    objective = np.zeros(variable_count)
    objective[:K] = 1.0

    matrix = lil_matrix((constraint_count, variable_count), dtype=float)
    row_lower = np.full(constraint_count, -np.inf)
    row_upper = np.full(constraint_count, np.inf)

    for item in range(n):
        row_lower[item] = demands[item]
        for roll in range(K):
            matrix[item, z_index(item, roll)] = 1.0

    for roll in range(K):
        row = n + roll
        row_upper[row] = 0.0
        matrix[row, roll] = -float(W)
        for item in range(n):
            matrix[row, z_index(item, roll)] = float(widths[item])

    matrix = matrix.tocsr()
    lower_bounds = np.zeros(variable_count)
    upper_bounds = np.full(variable_count, np.inf)
    upper_bounds[:K] = 1.0
    variable_bounds = list(zip(lower_bounds, upper_bounds))

    lp_matrix = vstack((-matrix[:n], matrix[n:]), format="csr")
    lp_rhs = np.concatenate((-np.asarray(demands, dtype=float),
                             np.zeros(K)))
    lp_start = time.perf_counter()
    lp_result = linprog(
        objective,
        A_ub=lp_matrix,
        b_ub=lp_rhs,
        bounds=variable_bounds,
        method="highs",
    )
    lp_runtime = time.perf_counter() - lp_start
    if lp_result.status != 0:
        raise RuntimeError("Kantorovich LP failed: " + lp_result.message)

    mip_start = time.perf_counter()
    mip_result = milp(
        objective,
        integrality=np.ones(variable_count, dtype=int),
        bounds=Bounds(lower_bounds, upper_bounds),
        constraints=LinearConstraint(matrix, row_lower, row_upper),
        options={"time_limit": float(time_limit)},
    )
    mip_runtime = time.perf_counter() - mip_start

    status_names = {
        0: "optimal",
        1: "limit_reached",
        2: "infeasible",
        3: "unbounded",
        4: "solver_error",
    }
    status = status_names.get(mip_result.status, "unknown")

    if mip_result.x is None:
        best_solution = None
        y_values = None
        z_values = None
    else:
        best_solution = int(round(float(mip_result.fun)))
        y_values = [int(round(value)) for value in mip_result.x[:K]]
        z_values = [
            [int(round(mip_result.x[z_index(item, roll)]))
             for roll in range(K)]
            for item in range(n)
        ]

    best_bound = getattr(mip_result, "mip_dual_bound", None)
    if best_bound is not None:
        best_bound = float(best_bound)

    gap = getattr(mip_result, "mip_gap", None)
    if gap is not None:
        gap = 100.0 * float(gap)

    return {
        "K": K,
        "variable_count": variable_count,
        "constraint_count": constraint_count,
        "lp_relaxation": float(lp_result.fun),
        "lp_runtime_sec": lp_runtime,
        "best_solution": best_solution,
        "best_bound": best_bound,
        "gap_pct": gap,
        "runtime_sec": mip_runtime,
        "status": status,
        "status_code": int(mip_result.status),
        "timed_out": mip_result.status == 1,
        "y": y_values,
        "z": z_values,
    }
