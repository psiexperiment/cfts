# Generates inspector-icon.png and inspector-icon.ico, the icon of
# cfts-inspect (the stimulus inspector). Run from anywhere:
#   python make_inspector_icon.py
#
# The frame, palette and output sizes come from psi.launcher.icons, shared with
# the other psi programs (pip install psiexperiment[icons]). Only the motif is
# drawn here: a magnifying glass over a tone pip, for a program that shows the
# stimuli a paradigm plays rather than running it.
#
# Only the tone pip inside the lens is drawn, rather than a trace across the
# whole icon with the lens over part of it: a second trace outside the lens
# blurs into the ring at 16x16.
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle

from psi.launcher.icons import FOREGROUND, TRACE_WIDTH, make_icon, plot_signal


HERE = Path(__file__).parent

#: Center and radius of the lens, in data units. Up and to the left of center
#: to leave room for the handle.
LENS_CENTER = (-2, 2)
LENS_RADIUS = 7.5

#: Width of the lens ring and handle, in points. Heavier than the trace, so
#: the glass reads as an object over the signal rather than part of it.
RING_WIDTH = 6
HANDLE_WIDTH = 11


def tone_pip(t, cycles=2.5, sigma=0.4):
    '''
    A sine under a Gaussian envelope, peaking at +/-1, over `t` in [-1, 1].
    Few enough cycles that each stays visible at 16x16.
    '''
    return np.exp(-0.5 * (t / sigma) ** 2) * np.cos(2 * np.pi * cycles * t / 2)


def draw(ax):
    x0, y0 = LENS_CENTER

    # The tone pip, filled down to the bottom of the lens and clipped to it.
    # It spans the lens and a little beyond, so its ends run under the ring.
    t = np.linspace(-1, 1, 400)
    x = x0 + t * LENS_RADIUS * 1.1
    y = y0 + tone_pip(t) * LENS_RADIUS * 0.6
    clip = Circle(LENS_CENTER, LENS_RADIUS, transform=ax.transData)
    for artist in plot_signal_clipped(ax, x, y, y0 - LENS_RADIUS):
        artist.set_clip_path(clip)

    ring = Circle(LENS_CENTER, LENS_RADIUS, facecolor='none',
                  edgecolor=FOREGROUND, linewidth=RING_WIDTH, zorder=4)
    ax.add_patch(ring)

    # The handle, from the ring toward the lower right corner. It runs under
    # the frame, like the traces of the other icons.
    d = np.array([1, -1]) / np.sqrt(2)
    start = np.array(LENS_CENTER) + d * LENS_RADIUS
    end = np.array(LENS_CENTER) + d * 30
    ax.plot([start[0], end[0]], [start[1], end[1]], color=FOREGROUND,
            linewidth=HANDLE_WIDTH, solid_capstyle='butt', zorder=4)


def plot_signal_clipped(ax, x, y, floor):
    '''
    `plot_signal`, returning the artists it adds so they can be clipped.
    '''
    before = set(ax.get_children())
    plot_signal(ax, x, y, floor=floor, width=TRACE_WIDTH)
    return [a for a in ax.get_children() if a not in before]


if __name__ == '__main__':
    # Both ranges are the same length so the lens comes out round.
    make_icon(draw, HERE / 'inspector-icon.png', HERE / 'inspector-icon.ico',
              xlim=(-14, 14), ylim=(-14, 14))
