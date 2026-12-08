"""
plot_primal_dual.py

Figure 3: primal-dual equivalence on the two small examples.
For every round it plots:
  - the dual LP value from cutting planes (upper bound on the LP optimum)
  - the primal LP value from column generation (drawn on top: same values)
  - the Farley lower bound
The upper and lower bounds close to the same value in the last round.

It reads the files written by cutting_stock_dual.py:
    results/primal_dual_lecture_4_items.csv
    results/primal_dual_gilmore_gomory_1961.csv

Usage:
    python plot_primal_dual.py

Output:
    figures/figure3_primal_dual.png
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")  # save to file only, no window
import matplotlib.pyplot as plt


RESULTS_FOLDER = "results"
FIGURES_FOLDER = "figures"

EXAMPLES = [
    ("lecture_4_items", "4-item lecture example (rolls)"),
    ("gilmore_gomory_1961", "Gilmore-Gomory 1961 example (cost)"),
]


def read_rounds(example_name):
    path = os.path.join(RESULTS_FOLDER, "primal_dual_" + example_name + ".csv")
    rounds = []
    dual_values = []
    primal_values = []
    lower_bounds = []
    with open(path, "r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rounds.append(int(row["round"]))
            dual_values.append(float(row["dual_lp_value"]))
            primal_values.append(float(row["primal_lp_value"]))
            lower_bounds.append(float(row["farley_lower_bound"]))
    return rounds, dual_values, primal_values, lower_bounds


def main():
    for example in EXAMPLES:
        path = os.path.join(RESULTS_FOLDER, "primal_dual_" + example[0] + ".csv")
        if not os.path.isfile(path):
            print("Missing " + path + ". Run cutting_stock_dual.py first.")
            return

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for k in range(len(EXAMPLES)):
        example_name = EXAMPLES[k][0]
        title = EXAMPLES[k][1]
        rounds, dual_values, primal_values, lower_bounds = read_rounds(example_name)
        axis = axes[k]

        axis.plot(rounds, dual_values, marker="o", markersize=9, linewidth=2,
                  label="Dual LP, cutting planes (upper bound)")
        axis.plot(rounds, primal_values, marker="x", markersize=9,
                  linestyle="--", color="black",
                  label="Primal LP, column generation")
        axis.plot(rounds, lower_bounds, marker="s", markersize=6,
                  label="Farley lower bound")

        final_value = dual_values[len(dual_values) - 1]
        axis.axhline(final_value, color="gray", linestyle=":", linewidth=1,
                     label="LP optimum = %.2f" % final_value)

        axis.set_title(title)
        axis.set_xlabel("Round")
        axis.set_ylabel("LP value")
        axis.set_xticks(rounds)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)

    figure.suptitle("Cutting planes on the dual = column generation on the primal")
    figure.tight_layout()

    os.makedirs(FIGURES_FOLDER, exist_ok=True)
    output_path = os.path.join(FIGURES_FOLDER, "figure3_primal_dual.png")
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    print("Saved " + output_path)


if __name__ == "__main__":
    main()