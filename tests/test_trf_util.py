'''
Playlist, trial order and event log of the TRF paradigm (`trf_util`).
'''
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from psiaudio import wav_cache

from cfts.paradigms import trf_util
from cfts.paradigms.trf_util import (EVENT_COLUMNS, EVENTS_SIDECAR,
                                     TrialTracker, event_row, expand_trials,
                                     load_playlist, make_playlist, plan,
                                     reference_rms, reference_spectrum,
                                     summarize_names,
                                     trial_gaps)


def write_wav(path, samples, fs=1000):
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, fs, np.asarray(samples, dtype=np.float32))
    return path


@pytest.fixture
def stimuli(tmp_path):
    write_wav(tmp_path / 'story.wav', np.full(4000, 0.1))
    write_wav(tmp_path / 'sentences' / 'a.wav', np.full(1000, 0.3))
    write_wav(tmp_path / 'sentences' / 'b.wav', np.full(1000, 0.2))
    return tmp_path


def write_playlist(tmp_path, text, name='playlist.csv'):
    path = tmp_path / name
    path.write_text(text)
    return path


################################################################################
# Playlist
################################################################################
def test_load_playlist(stimuli):
    path = write_playlist(stimuli, 'filename,block,condition,repeats\n'
                          'story.wav,1,story,1\n'
                          'sentences/a.wav,2,noise_ceiling,10\n'
                          'sentences/b.wav,2,,3\n')
    playlist = load_playlist(path)
    assert list(playlist['path']) == [stimuli / 'story.wav',
                                      stimuli / 'sentences/a.wav',
                                      stimuli / 'sentences/b.wav']
    assert list(playlist['stim_id']) == [1, 2, 3]
    assert list(playlist['repeats']) == [1, 10, 3]
    assert list(playlist['condition']) == ['story', 'noise_ceiling', '']


def test_playlist_defaults(stimuli):
    playlist = load_playlist(write_playlist(stimuli, 'filename\nstory.wav\n'))
    row = playlist.iloc[0]
    assert (row['block'], row['condition'], row['repeats']) == (1, '', 1)


def test_playlist_same_file_twice_has_one_id(stimuli):
    path = write_playlist(stimuli, 'filename,block\n'
                          'sentences/a.wav,1\nstory.wav,1\n'
                          'sentences/a.wav,2\n')
    assert list(load_playlist(path)['stim_id']) == [1, 2, 1]


def test_playlist_absolute_path(stimuli, tmp_path_factory):
    other = tmp_path_factory.mktemp('other')
    path = write_playlist(other, f'filename\n{stimuli / "story.wav"}\n')
    assert load_playlist(path)['path'][0] == stimuli / 'story.wav'


def test_playlist_ignores_other_columns(stimuli, caplog):
    # E.g., calculations added in a spreadsheet, including ones with no
    # header (which pandas names "Unnamed: N").
    path = write_playlist(stimuli, 'filename,repeats,level,,\n'
                          'story.wav,2,60,1.5,x\n')
    playlist = load_playlist(path)
    assert 'level' not in playlist
    assert not any(str(c).startswith('Unnamed') for c in playlist.columns)
    assert playlist['repeats'][0] == 2
    assert 'ignoring unrecognized columns: level, Unnamed: 3, Unnamed: 4' \
        in caplog.text


@pytest.mark.parametrize('names, expected', [
    ([], ''),
    (['a.wav'], 'a.wav'),
    (['a.wav', 'b.wav', 'c.wav'], 'a.wav, b.wav, c.wav'),
    (['a.wav', 'b.wav', 'c.wav', 'd.wav'], 'a.wav, b.wav, c.wav and 1 more'),
    ([f'{i}.flac' for i in range(500)], '0.flac, 1.flac, 2.flac and 497 more'),
])
def test_summarize_names(names, expected):
    # Error dialogs stay short however many files are listed.
    assert summarize_names(names) == expected
    # Accepts any iterable, e.g., a generator of file names.
    assert summarize_names(iter(names)) == expected


@pytest.mark.parametrize('text, match', [
    ('name\nstory.wav\n', 'no "filename" column'),
    ('filename\n', 'empty'),
    ('filename,repeats\nstory.wav,0\n', 'repeats'),
    ('filename,repeats\nstory.wav,1.5\n', 'repeats'),
    ('filename,repeats\nstory.wav,x\n', 'repeats'),
    ('filename\nmissing.wav\n', 'not found: .*missing.wav'),
])
def test_bad_playlist(stimuli, text, match):
    with pytest.raises(ValueError, match=match):
        load_playlist(write_playlist(stimuli, text))


################################################################################
# Trial order
################################################################################
@pytest.fixture
def playlist(stimuli):
    return load_playlist(write_playlist(
        stimuli, 'filename,block,condition,repeats\n'
        'sentences/a.wav,B,noise_ceiling,4\n'
        'sentences/b.wav,B,noise_ceiling,3\n'
        'story.wav,A,story,1\n'))


def test_blocks_play_in_playlist_order(playlist):
    trials = expand_trials(playlist, shuffle=True, seed=1)
    blocks = [t['block'] for t in trials]
    assert blocks == ['B'] * 7 + ['A']
    assert [t['trial_index'] for t in trials] == list(range(8))


def test_repeats_and_no_shuffle(playlist):
    trials = expand_trials(playlist, shuffle=False)
    assert [(t['filename'], t['repeat']) for t in trials] == [
        ('sentences/a.wav', 0), ('sentences/a.wav', 1),
        ('sentences/a.wav', 2), ('sentences/a.wav', 3),
        ('sentences/b.wav', 0), ('sentences/b.wav', 1),
        ('sentences/b.wav', 2), ('story.wav', 0),
    ]
    assert all(t['polarity'] == 1 for t in trials)
    assert trials[0]['condition'] == 'noise_ceiling'
    assert trials[-1]['stim_id'] == 3


def test_shuffle_is_seeded_and_within_block(playlist):
    a = expand_trials(playlist, shuffle=True, seed=3)
    b = expand_trials(playlist, shuffle=True, seed=3)
    key = lambda trials: [(t['filename'], t['repeat']) for t in trials]
    assert key(a) == key(b)
    orders = {tuple(key(expand_trials(playlist, shuffle=True, seed=s)))
              for s in range(10)}
    assert len(orders) > 1
    # Shuffling never moves a trial out of its block, nor drops one.
    unshuffled = expand_trials(playlist, shuffle=False)
    assert Counter(key(a)) == Counter(key(unshuffled))


def test_alternate_polarity(playlist):
    trials = expand_trials(playlist, alternate_polarity=True, shuffle=False)
    by_file = {}
    for t in trials:
        by_file.setdefault(t['filename'], []).append(t['polarity'])
    assert by_file['sentences/a.wav'] == [1, -1, 1, -1]
    # Odd repeats are rounded up so both polarities play equally often (the
    # hour-long story plays twice).
    assert by_file['sentences/b.wav'] == [1, -1, 1, -1]
    assert by_file['story.wav'] == [1, -1]


def test_trial_gaps(playlist):
    trials = expand_trials(playlist, shuffle=False)
    assert trial_gaps(trials, 2, 30) == [2] * 6 + [30, 2]
    assert trial_gaps(trials[:1], 2, 30) == [2]


################################################################################
# Normalization
################################################################################
@pytest.fixture
def infos(playlist):
    paths = list(dict.fromkeys(playlist['path']))
    return {p: wav_cache.prepare_wav(p, 1000) for p in paths}


def test_reference_rms_each_file(infos):
    for normalization in ('rms', 'rms_active', 'pe'):
        assert set(reference_rms(infos, normalization, 'file').values()) \
            == {None}


def test_reference_rms_corpus(infos):
    # 4000 samples at 0.1 and 1000 each at 0.3 and 0.2.
    expected = np.sqrt((4000 * 0.01 + 1000 * 0.09 + 1000 * 0.04) / 6000)
    for normalization in ('rms', 'rms_active'):
        ref = reference_rms(infos, normalization, 'corpus')
        assert set(ref) == set(infos)
        for value in ref.values():
            assert value == pytest.approx(expected, rel=1e-5)


def test_reference_spectrum_each_file(infos):
    for normalization in ('rms', 'rms_active', 'pe'):
        assert set(reference_spectrum(infos, normalization, 'file')
                   .values()) == {None}


def test_reference_spectrum_corpus(infos):
    # The pooled spectrum: the sum of the files' power in each band.
    expected = np.sum([wav_cache.file_spectrum(i)[1] for i in infos.values()],
                      axis=0)
    for normalization in ('rms', 'rms_active'):
        ref = reference_spectrum(infos, normalization, 'corpus')
        assert set(ref) == set(infos)
        for frequency, power in ref.values():
            np.testing.assert_allclose(power, expected)
    # Peak normalization sets the level with the calibration at 1 kHz.
    assert set(reference_spectrum(infos, 'pe', 'corpus').values()) == {None}


def test_reference_rms_corpus_requires_rms(infos):
    with pytest.raises(ValueError, match='requires RMS'):
        reference_rms(infos, 'pe', 'corpus')
    with pytest.raises(ValueError, match='scope'):
        reference_rms(infos, 'rms', 'block')


################################################################################
# Event log
################################################################################
def trial_info(t0, duration=1.0, **overrides):
    metadata = {
        'condition': 'story', 'stim_id': 2, 'filename': 'story.wav',
        'trial_index': 4, 'block': 1, 'repeat': 0, 'polarity': -1,
        'stim_sha256': 'abc', 'level': 60, 'scale_factor': -0.5,
        'wav_fs': 44100.0, 'output_fs': 100000.0,
    }
    metadata.update(overrides)
    return {'t0': t0, 'duration': duration, 'metadata': metadata}


def test_event_row():
    row = event_row(trial_info(12.345678), eeg_fs=25000.0)
    assert list(row) == EVENT_COLUMNS
    assert row['onset'] == 12.345678
    assert row['sample'] == round(12.345678 * 25000)
    assert row['trial_type'] == 'story'
    assert row['value'] == 2
    assert row['polarity'] == -1
    assert row['eeg_fs'] == 25000.0
    assert event_row(trial_info(0, condition=''), 1000)['trial_type'] == \
        'stimulus'


def test_events_sidecar_describes_every_column():
    assert set(EVENTS_SIDECAR) == set(EVENT_COLUMNS)
    assert all('Description' in v for v in EVENTS_SIDECAR.values())


def block(s0, n):
    return SimpleNamespace(s0=s0, shape=(n,))


def test_trial_tracker():
    fs = 1000
    logged, complete = [], []
    tracker = TrialTracker(fs, n_trials=2, tail=0.5, trial_cb=logged.append,
                           complete_cb=lambda: complete.append(True))
    # The queue announces trials before they play.
    tracker.add(trial_info(1.0, duration=2.0))
    tracker.add(trial_info(4.0, duration=1.0))

    tracker.send(block(0, 1000))        # to 1.0 s: first not started yet
    assert logged == []
    tracker.send(block(1000, 1))        # its first sample is acquired
    assert [i['t0'] for i in logged] == [1.0]
    tracker.send(block(1001, 3000))     # to 4.001 s: second has started
    assert [i['t0'] for i in logged] == [1.0, 4.0]
    tracker.send(block(4001, 1400))     # to 5.401 s: tail not over
    assert complete == []
    tracker.send(block(5401, 100))      # to 5.501 s
    assert complete == [True]
    tracker.send(block(5501, 100))      # Only once.
    assert complete == [True]


def test_trial_tracker_late_announcement():
    # A trial announced after the EEG has passed its onset is logged as soon
    # as it is announced.
    logged = []
    tracker = TrialTracker(1000, 1, 0, logged.append, lambda: None)
    tracker.send(block(0, 2000))
    tracker.add(trial_info(1.0))
    tracker.send(block(2000, 10))
    assert len(logged) == 1


def test_trial_tracker_waits_for_every_trial():
    complete = []
    tracker = TrialTracker(1000, 2, 0, lambda i: None,
                           lambda: complete.append(True))
    tracker.add(trial_info(0, duration=0.1))
    tracker.send(block(0, 5000))
    assert complete == []


def test_plan(playlist, infos, stimuli):
    trials = expand_trials(playlist, shuffle=True, seed=5)
    result = plan(stimuli / 'playlist.csv', {'seed': 5}, trials, infos)
    assert result['settings'] == {'seed': 5}
    assert [s['value'] for s in result['stimuli']] == [1, 2, 3]
    assert result['stimuli'][2]['stim_file'] == 'story.wav'
    assert result['stimuli'][2]['duration'] == pytest.approx(4)
    assert result['stimuli'][0]['sha256'] == \
        wav_cache.file_sha256(stimuli / 'sentences/a.wav')
    assert [t['trial_index'] for t in result['trials']] == list(range(8))
    # Serializable as is.
    import json
    json.dumps(result)


################################################################################
# Playlist template
################################################################################
def test_make_playlist(stimuli):
    (stimuli / 'notes.txt').write_text('')
    output, playlist = make_playlist(stimuli)
    assert output == stimuli / 'playlist.csv'
    assert list(playlist['filename']) == ['story.wav']
    # Loads as is, with the defaults.
    loaded = load_playlist(output)
    assert list(loaded['path']) == [stimuli / 'story.wav']
    assert (loaded['block'][0], loaded['condition'][0],
            loaded['repeats'][0]) == (1, '', 1)


def test_make_playlist_recursive(stimuli):
    # Prepared copies are not sound files to list.
    wav_cache.prepare_wav(stimuli / 'story.wav', 1000)
    _, playlist = make_playlist(stimuli, recursive=True, block=2,
                                condition='sentence', repeats=10)
    assert list(playlist['filename']) == ['sentences/a.wav',
                                          'sentences/b.wav', 'story.wav']
    loaded = load_playlist(stimuli / 'playlist.csv')
    assert set(loaded['repeats']) == {10}
    assert set(loaded['condition']) == {'sentence'}


def test_make_playlist_output_elsewhere(stimuli, tmp_path_factory):
    output = tmp_path_factory.mktemp('other') / 'list.csv'
    make_playlist(stimuli / 'sentences', output)
    assert list(load_playlist(output)['path']) == [
        stimuli / 'sentences/a.wav', stimuli / 'sentences/b.wav']


def test_make_playlist_finds_flac(tmp_path):
    soundfile = pytest.importorskip('soundfile')
    soundfile.write(tmp_path / 'a.flac', np.zeros(10), 1000)
    write_wav(tmp_path / 'b.WAV', np.zeros(10))
    _, playlist = make_playlist(tmp_path)
    assert list(playlist['filename']) == ['a.flac', 'b.WAV']


def test_make_playlist_refuses(stimuli, tmp_path):
    make_playlist(stimuli)
    with pytest.raises(FileExistsError, match='overwrite'):
        make_playlist(stimuli)
    make_playlist(stimuli, overwrite=True)
    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(ValueError, match='No wav or FLAC'):
        make_playlist(empty)


def test_playlist_command(stimuli, capsys):
    trf_util.main([str(stimuli), '--recursive'])
    out = capsys.readouterr().out
    assert '3 files' in out and 'psiaudio-prepare-wavs --fs' in out
    assert not wav_cache.cache_paths(stimuli / 'story.wav', 1000)[0].exists()


def test_playlist_command_prepares(stimuli):
    # Options it does not know go to psiaudio-prepare-wavs.
    trf_util.main([str(stimuli), '-r', '--fs', '1000',
                   '--silence-threshold', '-30'])
    for name in ('story.wav', 'sentences/a.wav', 'sentences/b.wav'):
        info = wav_cache.load_prepared_info(stimuli / name, 1000)
        assert info['active']['threshold'] == -30


def test_playlist_command_errors(stimuli):
    with pytest.raises(SystemExit):
        # Options for psiaudio-prepare-wavs without --fs.
        trf_util.main([str(stimuli), '--force'])
    trf_util.main([str(stimuli)])
    with pytest.raises(SystemExit):
        trf_util.main([str(stimuli)])


def test_make_playlist_duration(stimuli):
    _, playlist = make_playlist(stimuli, recursive=True)
    # 1000 samples at 1 kHz for the sentences, 4000 for the story.
    assert list(playlist['duration']) == [1.0, 1.0, 4.0]
    # The column is accepted, and ignored, when the playlist is loaded.
    loaded = load_playlist(stimuli / 'playlist.csv')
    assert list(loaded['duration']) == [1.0, 1.0, 4.0]


def test_playlist_command_prints_total(stimuli, capsys):
    trf_util.main([str(stimuli), '-r'])
    assert '3 files, 0:06 in all' in capsys.readouterr().out


@pytest.mark.parametrize('seconds, expected', [
    (0, '0:00'), (59.6, '1:00'), (754, '12:34'), (3723, '1:02:03'),
])
def test_format_duration(seconds, expected):
    assert trf_util.format_duration(seconds) == expected
