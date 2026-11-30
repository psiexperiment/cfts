'''
Measurements of the stimuli an output plays, for the inspector's plots and
its `--check` summary.
'''
import numpy as np
import pandas as pd
from scipy import signal

from psiaudio import util


def envelope(waveform):
    '''
    Magnitude of the analytic signal (Hilbert envelope).
    '''
    if len(waveform) < 2:
        return np.abs(waveform)
    return np.abs(signal.hilbert(waveform))


def spectrum(waveform, fs, calibration=None):
    '''
    Spectrum of `waveform`, as the RMS level of each frequency bin.

    Returns a Series indexed by frequency (Hz): dB re the calibration's
    reference (e.g., dB SPL) if `calibration` is given, otherwise dB re 1
    Vrms. Bins with no energy are -inf.
    '''
    waveform = np.asarray(waveform, dtype=float)
    psd = util.psd_df(waveform, fs, detrend=None)
    with np.errstate(divide='ignore'):
        if calibration is None:
            return util.db(psd)
        # The calibration may not cover DC.
        level = pd.Series(-np.inf, index=psd.index)
        mask = (psd.index > 0) & (psd.values > 0)
        level[mask] = calibration.get_db(psd.index[mask], psd.values[mask])
        return level


def spectrogram(waveform, fs, nperseg=256, min_segments=8):
    '''
    Short-time spectrum of `waveform` in dB re its maximum.

    Segments are `nperseg` samples, or shorter if needed to fit
    `min_segments` into the waveform. Returns time (s), frequency (Hz) and
    power (frequency x time). None if the waveform is too short.
    '''
    nperseg = min(nperseg, len(waveform) // min_segments)
    if nperseg < 16:
        return None
    f, t, s = signal.spectrogram(waveform, fs=fs, nperseg=nperseg,
                                 noverlap=nperseg * 3 // 4, mode='magnitude')
    peak = s.max()
    if peak == 0:
        return t, f, np.full_like(s, -np.inf)
    with np.errstate(divide='ignore'):
        return t, f, util.db(s / peak)


def summarize(sequence):
    '''
    Table of the stimuli `sequence` plays, one row per condition: the
    settings that differ between them, how many trials of each, their peak and
    RMS voltage, and, for a stimulus with a counterpart of opposite polarity,
    the largest sample of their sum (0 if they cancel exactly).
    '''
    table = sequence.condition_table()
    peak, rms = [], []
    for key in table.index:
        w = sequence.waveform(key)
        peak.append(np.abs(w).max() if len(w) else 0)
        rms.append(np.sqrt(np.mean(w ** 2)) if len(w) else 0)
    table['peak (V)'] = peak
    table['rms (V)'] = rms
    residual = pd.Series(np.nan, index=table.index)
    for key, other in sequence.polarity_pairs():
        r = polarity_residual(sequence.waveform(key), sequence.waveform(other))
        residual[key] = residual[other] = r
    table['polarity sum (V)'] = residual
    return table


def polarity_residual(a, b):
    '''
    Largest sample of `a + b`, for stimuli of opposite polarity.
    '''
    if len(a) != len(b):
        return np.inf
    return np.abs(a + b).max() if len(a) else 0


def schedule_summary(sequence):
    '''
    Timing of the trials `sequence` plays: number of trials, total duration
    and the range of intervals between trials (s).
    '''
    trials = sequence.trials
    if not len(trials):
        return {'trials': 0}
    end = trials['t0'].iloc[-1] + trials['duration'].iloc[-1]
    iti = trials['iti'].dropna()
    return {
        'trials': len(trials),
        'duration': end,
        'iti_min': iti.min() if len(iti) else np.nan,
        'iti_max': iti.max() if len(iti) else np.nan,
        'truncated': sequence.truncated,
    }
