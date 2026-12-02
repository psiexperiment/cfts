# Generates main-icon.png and main-icon.ico, the icon of the cfts launcher.
# Run from anywhere:
#   python make_icon.py
#
# The frame, palette and output sizes come from psi.launcher.icons, shared with
# the other psi programs (pip install psiexperiment[icons]). Only the motif is
# drawn here: a DPOAE spectrum -- the f1 and f2 primaries plus the smaller
# 2*f1-f2 distortion product rising from the noise floor -- evoking the
# otoacoustic emission measurements this suite records, where cftscal's icon
# has a chirp.
#
# The spectrum is one trace over a filled area, like the other signal icons,
# rather than separate outlined peaks: at 16x16 those blur into three white
# spikes with no fill showing between their edges.
from pathlib import Path

import numpy as np

from psi.launcher.icons import make_icon, plot_signal


HERE = Path(__file__).parent

#: Level of the noise floor the peaks rise from, in data units.
NOISE_FLOOR = -0.9

#: Position and height above the noise floor of each peak (2*f1-f2, f1, f2),
#: in data units.
PEAKS = [(0.22, 0.8), (0.5, 1.9), (0.78, 1.6)]

#: Half the width of each peak at its base, in data units. Wide enough for the
#: fill to show inside the peak at 16x16.
HALF_WIDTH = 0.1


def spectrum(x):
    y = np.full_like(x, NOISE_FLOOR)
    for x0, height in PEAKS:
        y += height * np.clip(1 - np.abs(x - x0) / HALF_WIDTH, 0, None)
    return y


def draw(ax):
    # Start and end beyond the edges of the icon so the trace runs under the
    # frame rather than ending in a visible cap.
    x = np.linspace(-0.1, 1.1, 1201)
    plot_signal(ax, x, spectrum(x))


if __name__ == '__main__':
    make_icon(draw, HERE / 'main-icon.png', HERE / 'main-icon.ico')
