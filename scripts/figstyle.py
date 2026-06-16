"""Shared matplotlib style for publication-grade figures."""

import matplotlib as mpl
import matplotlib.pyplot as plt

COLORS = {
    "fp32": "#c0392b",
    "int8": "#2980b9",
    "gt": "#27ae60",
    "accent": "#8e44ad",
    "neutral": "#566573",
}


def apply():
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "lines.linewidth": 2.0,
        "lines.markersize": 8,
    })


def scale_to_pct(scale_str):
    return f"{int(round(float(scale_str) * 100))}%"