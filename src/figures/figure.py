import matplotlib.pyplot as plt


def make_figure(*args, **kwargs) -> tuple[plt.Figure, plt.Axes]:
    return plt.subplots(*args, **kwargs)
