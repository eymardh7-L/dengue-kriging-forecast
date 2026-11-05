"""Minimal figure style for the paper figures: font sizes tied to the journal body text, printed width set
in inches, and PDF + PNG output. Only the two functions the figure scripts use are provided."""
import matplotlib as mpl
import matplotlib.pyplot as plt

SERIF = {
    "times": (["Times New Roman", "Nimbus Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"], "stix"),
    "cm": (["cmr10", "DejaVu Serif"], "cm"),
}
MATLAB_COLORS = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F"]


def setup(style="matlab", body_pt=10, width_in=3.4, aspect=0.75, font="cm"):
    """Reset Matplotlib and set fonts and sizes for a figure printed at width_in inches next to body_pt text.
    style="ml" uses the SciencePlots 'science' style; style="matlab" uses boxed axes with inward ticks."""
    mpl.rcdefaults()
    if style == "ml":
        import scienceplots  # noqa: F401  (registers the 'science' style)
        plt.style.use(["science", "no-latex"])
    serif, math = SERIF[font]
    small = 0.9 * body_pt
    rc = {"font.family": "serif", "font.serif": serif, "mathtext.fontset": math, "axes.unicode_minus": False,
          "font.size": small, "axes.labelsize": body_pt, "axes.titlesize": body_pt, "xtick.labelsize": small,
          "ytick.labelsize": small, "legend.fontsize": small, "figure.figsize": (width_in, width_in * aspect),
          "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
          "ps.fonttype": 42, "lines.linewidth": 1.3, "axes.linewidth": 0.6}
    if style == "matlab":
        rc.update({"axes.prop_cycle": mpl.cycler(color=MATLAB_COLORS), "xtick.direction": "in",
                   "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.size": 3,
                   "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
                   "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": False, "axes.axisbelow": True,
                   "grid.color": "0.85", "grid.linewidth": 0.4, "patch.linewidth": 0.6,
                   "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "0.15",
                   "legend.framealpha": 1.0, "legend.borderpad": 0.4, "legend.handlelength": 1.8})
    mpl.rcParams.update(rc)


def finalize(fig, stem, dpi=600):
    """Write <stem>.pdf (vector, TrueType fonts) and <stem>.png."""
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png", dpi=dpi)
    print(f"saved {stem}.pdf and {stem}.png")
