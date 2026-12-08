"""Entropies of entropies.py with the GA runs (data/ga, 15,000 generations) next to baseline_long:
plots/entropies_ga.

    uv run python -m scripts.figures.entropies_ga

Not only the repertoire differs: configs/ga.yml uses `fitness: target`, baseline_long `fitness: energy`.
"""
from scripts.figures.entropies import EXP, entropy_figure, load
from src.figures.theme import WIDTH, save

if __name__ == "__main__":
    conditions = {"MAP-Elites": ("solid", *load(EXP)), "GA": ("dash", *load("ga"))}
    save(entropy_figure(conditions, y_range=(0, 4.5), width=WIDTH), "entropies_ga")
