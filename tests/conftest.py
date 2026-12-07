"""Headless plotting for every test: a Tk figure created in one thread and collected in another
crashes the interpreter on Windows."""
import matplotlib

matplotlib.use("Agg")
