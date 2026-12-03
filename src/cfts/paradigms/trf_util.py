'''
Playlist, trial order and event log for the temporal response function (TRF)
paradigm.

Kept free of psi so it can be tested on its own; `trf.enaml` wires it into
the paradigm.

Playlist
--------
A CSV file with one row per stimulus (wav or FLAC file) and the columns:

filename (required)
    Wav or FLAC file, relative to the playlist's folder unless absolute.
block (default 1)
    Blocks play in the order they first appear in the playlist.
condition (default blank)
    Label for the stimulus (e.g., 'story', 'noise_ceiling'). Saved as the
    event's `trial_type`.
repeats (default 1)
    Number of times the stimulus plays in its block (e.g., 1 for an hour of
    speech, 10 for a sentence used to estimate the noise ceiling).
duration (optional, for information only)
    Duration of the file (s), to help plan blocks. Not used: what plays is
    read from the file.

Any other column (e.g., your own calculations) is ignored, with a warning in
the log naming it, so check the log for a misspelled column name.

``cfts-trf-playlist <folder>`` (`main`) writes a playlist of every sound file
in a folder, with its duration and the default columns filled in to edit,
and with ``--fs`` also prepares the files (``psiaudio-prepare-wavs``).

Event log
---------
Each trial is written as a row of a BIDS events file (`EVENT_COLUMNS`,
described by `EVENTS_SIDECAR`) once the EEG has been acquired up to the
trial's onset (see `TrialTracker`), so the log is complete up to the trial
playing if the program stops.
'''
import logging
log = logging.getLogger(__name__)

from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from psiaudio import wav_cache


PLAYLIST_DEFAULTS = {
    'block': 1,
    'condition': '',
    'repeats': 1,
}

#: Columns a playlist may have that are for information only (ignored).
PLAYLIST_INFO_COLUMNS = ['duration']


def summarize_names(names, limit=3):
    '''
    The first `limit` of `names`, joined by commas, and how many more there
    are (e.g., "a.wav, b.wav, c.wav and 9 more"). For error messages shown
    in a dialog, which must stay short however long the list; the full list
    belongs in the log.
    '''
    names = list(names)
    shown = ', '.join(names[:limit])
    if len(names) > limit:
        shown += f' and {len(names) - limit} more'
    return shown


def load_playlist(filename):
    '''
    Read and check a playlist (see module docstring).

    Returns
    -------
    playlist : DataFrame
        The playlist with defaults filled in, plus `path`, the resolved path
        to each wav file, and `stim_id`, a number for each distinct wav file
        (1, 2, ... in the order they first appear).
    '''
    filename = Path(filename)
    playlist = pd.read_csv(filename, dtype={'filename': str,
                                            'condition': str})
    if 'filename' not in playlist:
        raise ValueError(f'Playlist {filename} has no "filename" column')
    if playlist.empty:
        raise ValueError(f'Playlist {filename} is empty')
    # Other columns (e.g., calculations added in a spreadsheet, which pandas
    # names "Unnamed: N" when they have no header) are dropped. They are
    # logged by name, since a misspelled column (e.g., "repeat") would
    # otherwise silently fall back to its default.
    known = set(PLAYLIST_DEFAULTS) | set(PLAYLIST_INFO_COLUMNS) | {'filename'}
    unknown = [c for c in playlist.columns if c not in known]
    if unknown:
        log.warning('Playlist %s: ignoring unrecognized columns: %s',
                    filename, ', '.join(map(str, unknown)))
        playlist = playlist.drop(columns=unknown)
    for column, default in PLAYLIST_DEFAULTS.items():
        if column not in playlist:
            playlist[column] = default
        else:
            playlist[column] = playlist[column].fillna(default)
    playlist['filename'] = playlist['filename'].str.strip()

    repeats = pd.to_numeric(playlist['repeats'], errors='coerce')
    if repeats.isna().any() or (repeats < 1).any() or \
            (repeats != repeats.round()).any():
        raise ValueError(f'Playlist {filename}: repeats must be whole numbers '
                         'of at least 1')
    playlist['repeats'] = repeats.astype(int)

    def resolve(f):
        f = Path(f)
        return f if f.is_absolute() else filename.parent / f

    playlist['path'] = playlist['filename'].map(resolve)
    missing = [str(p) for p in playlist['path'] if not p.exists()]
    if missing:
        raise ValueError(f'Playlist {filename}: files not found: '
                         f'{", ".join(missing)}')

    ids = {p: i + 1 for i, p in enumerate(playlist['path'].unique())}
    playlist['stim_id'] = playlist['path'].map(ids)
    return playlist


def expand_trials(playlist, alternate_polarity=False, shuffle=True, seed=0):
    '''
    Trials in the order they play.

    Blocks play in the order they first appear in the playlist. Within each
    block, every row's repeats are expanded and, if `shuffle`, the block's
    trials are shuffled (seeded by `seed`, so the order can be regenerated).

    With `alternate_polarity`, each stimulus's repeats alternate between
    polarity 1 and -1 (1, -1, 1, ...), and an odd number of repeats is
    rounded up so both polarities play equally often.

    Returns
    -------
    trials : list of dict
        One per trial, with `trial_index` (0, 1, ... in playing order),
        `block`, `condition`, `filename` (as in the playlist), `path`,
        `stim_id`, `repeat` (0, 1, ... for each stimulus within its block) and
        `polarity`.
    '''
    rng = np.random.default_rng(seed)
    trials = []
    for block in pd.unique(playlist['block']):
        block_trials = []
        for _, row in playlist[playlist['block'] == block].iterrows():
            n = int(row['repeats'])
            if alternate_polarity and n % 2:
                log.warning('Playing %s %d times rather than %d so each '
                            'polarity plays equally often', row['filename'],
                            n + 1, n)
                n += 1
            for repeat in range(n):
                polarity = -1 if (alternate_polarity and repeat % 2) else 1
                block_trials.append({
                    'block': _python(block),
                    'condition': row['condition'],
                    'filename': row['filename'],
                    'path': row['path'],
                    'stim_id': int(row['stim_id']),
                    'repeat': repeat,
                    'polarity': polarity,
                })
        if shuffle:
            block_trials = [block_trials[i] for i in
                            rng.permutation(len(block_trials))]
        trials.extend(block_trials)
    for i, trial in enumerate(trials):
        trial['trial_index'] = i
    return trials


def _python(x):
    # numpy scalars (e.g., from pandas) to Python ones, for JSON.
    return x.item() if isinstance(x, np.generic) else x


def trial_gaps(trials, trial_gap, block_break):
    '''
    Silence (s) after each trial: `block_break` before the first trial of a
    new block, `trial_gap` otherwise (including after the last trial, so the
    recording ends with silence).
    '''
    gaps = []
    for trial, following in zip(trials, trials[1:] + [None]):
        if following is not None and following['block'] != trial['block']:
            gaps.append(block_break)
        else:
            gaps.append(trial_gap)
    return gaps


def reference_rms(infos, normalization, scope):
    '''
    RMS each file is normalized by.

    Parameters
    ----------
    infos : dict
        Sidecar of each prepared wav file (see `psiaudio.wav_cache`), keyed by
        path.
    normalization : {None, 'pe', 'rms', 'rms_active'}
        See `psiaudio.stim.PreparedWavFileFactory`.
    scope : {'file', 'corpus'}
        If 'file', each file is normalized by its own RMS (or peak), so all
        play at the same level. If 'corpus', all are normalized by the RMS of
        all the files pooled together, so the corpus plays at the level and
        the files keep their levels relative to one another.

    Returns
    -------
    reference : dict
        RMS to pass as `reference_rms` for each path (None to use the file's
        own).
    '''
    if scope == 'file':
        return {p: None for p in infos}
    if scope != 'corpus':
        raise ValueError(f'Unrecognized normalization scope: {scope}')
    if normalization not in ('rms', 'rms_active'):
        raise ValueError('Normalizing across the corpus requires RMS '
                         'normalization')
    rms = wav_cache.pooled_rms(list(infos.values()),
                               active=normalization == 'rms_active')
    return {p: rms for p in infos}


def reference_spectrum(infos, normalization, scope):
    '''
    Spectrum each file's calibration is weighted by when setting its level.

    Parameters are as for `reference_rms`.

    Returns
    -------
    reference : dict
        Spectrum (frequency, power) to pass as `spectrum` for each path (None
        to use the file's own). With scope 'corpus', the spectrum of all the
        files pooled together, so they keep their levels relative to one
        another (as with `reference_rms`) whatever the shape of the
        calibration.
    '''
    if scope == 'file' or normalization not in ('rms', 'rms_active'):
        return {p: None for p in infos}
    if scope != 'corpus':
        raise ValueError(f'Unrecognized normalization scope: {scope}')
    spectrum = wav_cache.pooled_spectrum(list(infos.values()))
    return {p: spectrum for p in infos}


################################################################################
# Event log
################################################################################
#: Columns of the events file. The first six are defined by BIDS.
EVENT_COLUMNS = [
    'onset', 'duration', 'sample', 'trial_type', 'value', 'stim_file',
    'trial_index', 'block', 'repeat', 'polarity', 'stim_sha256', 'level',
    'scale_factor', 'wav_fs', 'output_fs', 'eeg_fs',
]


EVENTS_SIDECAR = {
    'onset': {
        'Description': 'Time of the first sample of the stimulus, from the '
        'first sample of the EEG recording. Output and EEG run off the same '
        'sample clock.',
        'Units': 's',
    },
    'duration': {
        'Description': 'Duration of the stimulus (not including the silence '
        'after it).',
        'Units': 's',
    },
    'sample': {
        'Description': 'Onset as a sample number of the EEG recording '
        '(0 is the first sample), i.e., round(onset * eeg_fs).',
    },
    'trial_type': {
        'Description': 'Condition from the playlist ("stimulus" if blank).',
    },
    'value': {
        'Description': 'Number of the stimulus (sound file): 1, 2, ... in the '
        'order the files first appear in the playlist.',
    },
    'stim_file': {
        'Description': 'Wav file, as named in the playlist (relative to the '
        'playlist folder unless absolute).',
    },
    'trial_index': {
        'Description': 'Number of the trial in playing order, from 0.',
    },
    'block': {
        'Description': 'Block from the playlist.',
    },
    'repeat': {
        'Description': 'Number of the repeat of this stimulus within its '
        'block, from 0.',
    },
    'polarity': {
        'Description': 'Polarity the stimulus played in.',
        'Levels': {'1': 'as in the sound file', '-1': 'inverted'},
    },
    'stim_sha256': {
        'Description': 'SHA-256 of the sound file.',
    },
    'level': {
        'Description': 'Level the stimulus played at (see normalization in '
        'the TRF plan file).',
        'Units': 'dB SPL',
    },
    'scale_factor': {
        'Description': 'Factor the sound file samples (full scale 1, resampled '
        'to output_fs) were multiplied by to give the output voltage, '
        'including polarity.',
        'Units': 'V',
    },
    'wav_fs': {
        'Description': 'Sampling rate of the sound file (wav or FLAC).',
        'Units': 'Hz',
    },
    'output_fs': {
        'Description': 'Sampling rate of the output (the sound file was '
        'resampled to it).',
        'Units': 'Hz',
    },
    'eeg_fs': {
        'Description': 'Sampling rate of the EEG recording.',
        'Units': 'Hz',
    },
}


def event_row(info, eeg_fs):
    '''
    Row of the events file for a trial.

    Parameters
    ----------
    info : dict
        The queue's information about the trial (`t0`, `duration` and
        `metadata`, the trial from `expand_trials` plus `stim_sha256`,
        `level`, `scale_factor`, `wav_fs` and `output_fs`).
    eeg_fs : float
        Sampling rate of the EEG.
    '''
    md = info['metadata']
    return {
        'onset': info['t0'],
        'duration': info['duration'],
        'sample': int(round(info['t0'] * eeg_fs)),
        'trial_type': md['condition'] or 'stimulus',
        'value': md['stim_id'],
        'stim_file': md['filename'],
        'trial_index': md['trial_index'],
        'block': md['block'],
        'repeat': md['repeat'],
        'polarity': md['polarity'],
        'stim_sha256': md['stim_sha256'],
        'level': md['level'],
        'scale_factor': md['scale_factor'],
        'wav_fs': md['wav_fs'],
        'output_fs': md['output_fs'],
        'eeg_fs': eeg_fs,
    }


class TrialTracker:
    '''
    Follows the EEG as it is acquired, to log each trial and tell when the
    last one is over.

    The queue announces each trial (`add`) when it generates the trial's
    samples, which can be seconds before they play. A trial is passed to
    `trial_cb` only once the EEG has been acquired up to its onset (so it
    has started playing), and `complete_cb` is called once the EEG has been
    acquired to `tail` past the end of the last of `n_trials` trials.

    `add` may be called from another thread than `send`.

    Parameters
    ----------
    fs : float
        Sampling rate of the EEG.
    n_trials : int
        Number of trials queued.
    tail : float
        Silence (s) to record after the last trial before `complete_cb`.
    trial_cb : callable
        Called with the queue's information about each trial.
    complete_cb : callable
        Called (once) when the last trial and its tail have been acquired.
    '''

    def __init__(self, fs, n_trials, tail, trial_cb, complete_cb):
        self.fs = fs
        self.n_trials = n_trials
        self.tail = tail
        self.trial_cb = trial_cb
        self.complete_cb = complete_cb
        self.pending = deque()
        self.n_logged = 0
        self.last_end = None
        self.complete = False

    def add(self, info):
        self.pending.append(info)

    def send(self, data):
        t = (data.s0 + data.shape[-1]) / self.fs
        while self.pending and self.pending[0]['t0'] < t:
            info = self.pending.popleft()
            self.trial_cb(info)
            self.n_logged += 1
            self.last_end = info['t0'] + info['duration']
        if not self.complete and self.n_logged >= self.n_trials and \
                self.last_end is not None and t >= self.last_end + self.tail:
            self.complete = True
            self.complete_cb()


def plan(playlist_file, settings, trials, infos):
    '''
    Everything needed to regenerate the run, saved before it starts.

    Parameters
    ----------
    playlist_file : {str, Path}
    settings : dict
        Paradigm settings (level, normalization, seed, ...).
    trials : list of dict
        From `expand_trials`.
    infos : dict
        Sidecar of each prepared wav file, keyed by path.
    '''
    stimuli = {}
    for t in trials:
        stimuli.setdefault(t['stim_id'], t)
    return {
        'playlist': str(playlist_file),
        'settings': settings,
        'stimuli': [
            {
                'value': stim_id,
                'stim_file': t['filename'],
                'path': str(t['path']),
                'sha256': infos[t['path']]['source']['sha256'],
                'wav_fs': infos[t['path']]['wav_fs'],
                'duration': infos[t['path']]['n_samples']
                / infos[t['path']]['fs'],
                # Settings and sums for the active (silence excluded) RMS.
                'active': infos[t['path']]['active'],
            }
            for stim_id, t in sorted(stimuli.items())
        ],
        'trials': [
            {k: (str(v) if k == 'path' else v) for k, v in t.items()}
            for t in trials
        ],
    }


################################################################################
# Playlist template
################################################################################
COMMAND = 'cfts-trf-playlist'


def find_sound_files(folder, recursive=False):
    '''
    Wav and FLAC files in `folder` (and its subfolders if `recursive`),
    sorted by path. Prepared copies (`wav_cache.CACHE_DIR`) are skipped.
    '''
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f'{folder} is not a folder')
    candidates = folder.rglob('*') if recursive else folder.iterdir()
    return sorted(f for f in candidates
                  if f.is_file()
                  and f.suffix.lower() in wav_cache.EXTENSIONS
                  and wav_cache.CACHE_DIR not in f.relative_to(folder).parts)


def make_playlist(folder, output=None, recursive=False, block=1,
                  condition='', repeats=1, overwrite=False):
    '''
    Write a playlist of every sound file in `folder` (see module docstring).

    Parameters
    ----------
    folder : {str, Path}
        Folder with the wav and FLAC files.
    output : {None, str, Path}
        Playlist to write. Defaults to ``playlist.csv`` in `folder`. Files
        are listed relative to the playlist's folder when they are inside it
        and by absolute path otherwise.
    recursive : bool
        Include files in subfolders.
    block, condition, repeats
        Value of each column for every file (to edit afterwards). The
        `duration` column is each file's duration (s, to the millisecond).
    overwrite : bool
        Replace `output` if it exists.

    Returns
    -------
    output : Path
        Playlist written.
    playlist : DataFrame
        Its contents.
    '''
    folder = Path(folder)
    output = folder / 'playlist.csv' if output is None else Path(output)
    if output.exists() and not overwrite:
        raise FileExistsError(f'{output} exists. Use --overwrite to replace '
                              'it.')
    files = find_sound_files(folder, recursive)
    if not files:
        where = 'or its subfolders ' if recursive else ''
        raise ValueError(f'No wav or FLAC files in {folder} {where}'.strip())

    base = output.parent.resolve()
    names = []
    for f in files:
        f = f.resolve()
        try:
            names.append(f.relative_to(base).as_posix())
        except ValueError:
            names.append(str(f))
    playlist = pd.DataFrame({
        'filename': names,
        'block': block,
        'condition': condition,
        'repeats': repeats,
        'duration': [round(wav_cache.source_info(f)['duration'], 3)
                     for f in files],
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    playlist.to_csv(output, index=False)
    return output, playlist


def format_duration(seconds):
    '''
    Duration as h:mm:ss (e.g., ``1:02:03``) or m:ss under an hour.
    '''
    seconds = round(seconds)
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f'{h}:{m:02d}:{s:02d}' if h else f'{m}:{s:02d}'


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        prog=COMMAND, allow_abbrev=False,
        description='Write a TRF playlist of every wav and FLAC file in a '
        'folder, to edit (block, condition, repeats) before use. With --fs, '
        f'also prepare the files for playback ({wav_cache.COMMAND}); options '
        'not listed here (e.g., --force, --silence-threshold) are passed on '
        f'to {wav_cache.COMMAND}.')
    parser.add_argument('folder', help='Folder with the sound files')
    parser.add_argument('-o', '--output', help='Playlist to write (default: '
                        'playlist.csv in the folder)')
    parser.add_argument('-r', '--recursive', action='store_true',
                        help='Include files in subfolders')
    parser.add_argument('--block', default=PLAYLIST_DEFAULTS['block'],
                        help='Block of every file (default: %(default)s)')
    parser.add_argument('--condition', default=PLAYLIST_DEFAULTS['condition'],
                        help='Condition of every file (default: blank)')
    parser.add_argument('--repeats', type=int,
                        default=PLAYLIST_DEFAULTS['repeats'],
                        help='Repeats of every file (default: %(default)s)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Replace the playlist if it exists')
    parser.add_argument('--fs', type=float, help='Sampling rate (Hz) of the '
                        'output. If given, the files are prepared for it.')
    args, prepare_args = parser.parse_known_args(argv)
    if prepare_args and args.fs is None:
        parser.error(f'unrecognized arguments: {" ".join(prepare_args)} '
                     f'(options for {wav_cache.COMMAND} need --fs)')
    if args.repeats < 1:
        parser.error('--repeats must be at least 1')

    try:
        output, playlist = make_playlist(
            args.folder, args.output, args.recursive, args.block,
            args.condition, args.repeats, args.overwrite)
    except (ValueError, FileExistsError) as e:
        parser.exit(1, f'{COMMAND}: error: {e}\n')
    total = playlist['duration'].sum()
    print(f'Wrote {output} ({len(playlist)} files, '
          f'{format_duration(total)} in all)')

    if args.fs is None:
        print('Edit it as needed, then prepare the files for playback with:\n'
              f'  {wav_cache.COMMAND} --fs <output fs> "{output}"')
    else:
        wav_cache.main([str(output), '--fs', str(args.fs), *prepare_args])
