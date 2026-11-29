"""
The load study's charts. They share one style: a palette checked for colour-blind readers, thin lines with ringed
markers, light grids, a legend plus a label at the end of each line, and text in ink colours, never in a series colour.
"""
import math
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

# The first four categorical colours, always in this order. Checked with a colour-blindness validator: they stay apart
# for every type of colour blindness, but three are light on white, so each line also gets a label at its end.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SURFACE, INK, SECONDARY, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 1, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.color": SECONDARY, "ytick.color": SECONDARY, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.labelcolor": SECONDARY, "axes.labelsize": 9,
    "legend.fontsize": 9, "legend.labelcolor": INK,
})


def new_chart(title, subtitle, size=(7.6, 4.6), left=0.1, right=0.78):
    """An empty chart with a title and a subtitle above it, aligned with the plot's left edge."""
    figure, axes = plt.subplots(figsize=size)
    # The subtitle may also use the room kept on the right for the line labels; about 5.2 points per character
    characters_per_line = int(size[0] * (0.97 - left) * 72 / 5.2)
    subtitle = textwrap.fill(subtitle, characters_per_line)
    lines = subtitle.count("\n") + 1
    room = 16 + 13 * lines + 26  # points above the plot for the title and the subtitle
    figure.subplots_adjust(left=left, right=right, top=1 - room / (size[1] * 72), bottom=0.13)
    axes.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 10), textcoords="offset points",
                  fontsize=9, color=SECONDARY, va="bottom", linespacing=1.4)
    axes.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, 16 + 13 * lines),
                  textcoords="offset points", fontsize=12, fontweight="bold", color=INK, va="bottom")
    return figure, axes


LOG_TICKS = (1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000)


def milliseconds(value, _position=None):
    return f"{value / 1000:g} s" if value >= 1000 else f"{value:g} ms"


def end_labels(figure, axes, xs, series):
    """
    A label beside the last point of each line (a line with missing points ends earlier). Labels that would
    overlap are moved apart, and a thin leader line links a moved label to its line's end.
    """
    figure.canvas.draw()
    to_points = 72 / figure.dpi
    ends_by_x = {}
    for name, values in series:
        points = [(x, value) for x, value in zip(xs, values) if value is not None and not math.isnan(value)]
        if points:
            x, value = points[-1]
            ends_by_x.setdefault(x, []).append((name, value))
    for x, ends in ends_by_x.items():
        placed = sorted((axes.transData.transform((x, value))[1] * to_points, name, value) for name, value in ends)
        spacing, previous = 12, -math.inf
        for y, name, value in placed:
            label_y = max(y, previous + spacing)
            previous = label_y
            axes.annotate(name, xy=(x, value), xytext=(12, label_y - y), textcoords="offset points", fontsize=9,
                          color=INK, va="center", annotation_clip=False,
                          arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.8, shrinkA=0, shrinkB=5)
                          if abs(label_y - y) > 3 else None)


def line_chart(title, subtitle, users, series, y_label, log_y=False):
    """series: [(name, [value per number of users]), ...] in a fixed order. Missing values (None) break the line."""
    figure, axes = new_chart(title, subtitle)
    for color, (name, values) in zip(SERIES, series):
        axes.plot(users, [math.nan if value is None else value for value in values], color=color, linewidth=2,
                  solid_capstyle="round", solid_joinstyle="round", marker="o", markersize=8,
                  markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=2, label=name, clip_on=False)
    axes.set_xscale("log", base=2)
    axes.xaxis.set_major_locator(FixedLocator(users))
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axes.xaxis.set_minor_locator(NullLocator())
    axes.set_xlim(users[0] / 1.25, users[-1] * 1.25)
    axes.set_xlabel("Users sending requests at the same time")
    axes.set_ylabel(y_label)
    if log_y:
        # The axis runs from the tick just below the lowest value to the tick just above the highest
        values = [value for _, line in series for value in line if value is not None and not math.isnan(value)]
        low = max([tick for tick in LOG_TICKS if tick <= min(values)], default=LOG_TICKS[0])
        high = min([tick for tick in LOG_TICKS if tick >= max(values)], default=LOG_TICKS[-1])
        axes.set_yscale("log")
        axes.set_ylim(low, high)
        axes.yaxis.set_major_locator(FixedLocator([tick for tick in LOG_TICKS if low <= tick <= high]))
        axes.yaxis.set_major_formatter(FuncFormatter(milliseconds))
        axes.yaxis.set_minor_locator(NullLocator())
    else:
        axes.set_ylim(bottom=0)
        axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axes.grid(True, axis="y")
    keys = [Line2D([], [], color=color, linewidth=2, solid_capstyle="round") for color in SERIES[:len(series)]]
    axes.legend(keys, [name for name, _ in series], loc="upper left", frameon=False, handlelength=1.6)
    end_labels(figure, axes, users, series)
    return figure
