"""Values of lost load (USD per MWh) used for the discrete policy comparisons."""

VOLL_GRID = (1_000, 2_500, 5_000, 10_000, 20_000, 50_000, 100_000)
# An additional point for the separate forecast-accuracy experiment.
SENSITIVITY_GRID = tuple(sorted((*VOLL_GRID, 3_000)))
