"""Coverage, developmental / mutational entropy and genetic diversity over time, with and without developmental
noise, for a constant and an annealed mutation size: plots/annealing/annealing_noise.

    uv run python -m scripts.figures.annealing_noise

Same panels as annealing_curves.py (mean over the seeds available at each generation, band: std). Color: decay of
σ_mut (categorical: constant = baseline, annealed); line: developmental noise σ (solid 0.05, dashed 0).
"""
from scripts.figures.annealing_curves import EXP, curves_figure
from src.figures.theme import AQUA, VIOLET, save

ANNEALED = "1e-05"
COLOR = {"0.0": AQUA, ANNEALED: VIOLET}
CONDITIONS = [      # decay, developmental noise, label
    ("0.0", "0.05", "Constant σ<sub>mut</sub>, noise"),
    ("0.0", "0.0", "Constant σ<sub>mut</sub>, no noise"),
    (ANNEALED, "0.05", "Annealed (1e-5), noise"),
    (ANNEALED, "0.0", "Annealed (1e-5), no noise"),
]


def main():
    fig = curves_figure([(f"decay={d}_sigma={s}", label, COLOR[d], "solid" if s != "0.0" else "dash")
                         for d, s, label in CONDITIONS])
    save(fig, "annealing_noise", f"data/{EXP}")


if __name__ == "__main__":
    main()
