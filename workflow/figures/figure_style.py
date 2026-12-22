"""Shared layout and Helvetica typography for the feedback figures."""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
from matplotlib.lines import Line2D

from fbeeg import config

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, TEAL, VERMILLION, PURPLE, GRAY = '#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#8A8A8A'
BLACK = '#111111'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Helvetica','Arial','TeX Gyre Heros'],
                     'text.usetex':False,'mathtext.fontset':'custom','mathtext.rm':'Helvetica',
                     'mathtext.it':'Helvetica:italic','mathtext.bf':'Helvetica:bold','mathtext.sf':'Helvetica',
                     'mathtext.fallback':'stixsans','axes.unicode_minus':True,
                     'font.size':9.5,'axes.labelsize':9.5,'axes.titlesize':10,'xtick.labelsize':9,
                     'ytick.labelsize':9,'legend.fontsize':9,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.linewidth':0.8,'lines.linewidth':1.35,
                     'lines.markersize':4.5,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})


def results_path():
    parser = argparse.ArgumentParser(description="Generate a vector figure from the analysis results.")
    parser.add_argument("--paths", type=Path, default=None)
    return config.load_paths(parser.parse_args().paths)["results"]


def grid(rows, cols, height):
    return plt.subplots(rows, cols, figsize=(6.5,height), layout='constrained', squeeze=False)

def panel(ax, letter, heading):
    ax.set_title(f'({letter.lower()})  {heading}', loc='left', fontweight='normal', pad=8)

def zero(ax, axis='y'):
    (ax.axhline if axis=='y' else ax.axvline)(0, color=GRAY, lw=.8, ls='--', zorder=0)

def legend(ax, **kwargs):
    ax.legend(frameon=False, handlelength=2.2, **kwargs)


def save(fig, results, name):
    """Write a vector PDF to the manuscript output directory."""
    output = results / "manuscript"
    output.mkdir(exist_ok=True)
    fig.savefig(output / f"{name}.pdf")
    plt.close(fig)


ROLES = ("primary_study1_untreated", "confirmation_study2_placebo")


def interval(ax, x, y, lo, hi, color=BLUE, marker='o', horizontal=False, label=None):
    """Draw a point estimate with limits lo and hi along the selected axis."""
    value = x if horizontal else y
    errors = np.array([[value - lo], [hi - value]])
    ax.errorbar(x, y, **({"xerr" if horizontal else "yerr": errors}), fmt=marker,
                color=color, capsize=2.5, elinewidth=1.1, markersize=4.5, label=label, zorder=3)
