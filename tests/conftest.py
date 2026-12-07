import matplotlib

# Non-interactive backend: tests and CI never open windows.
matplotlib.use("Agg")
