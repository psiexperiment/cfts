'''
Tests of the stimulus inspector (`cfts-inspect`).

The session tests set up real cfts paradigms on the inspector's null-engine
hardware, so they need psiexperiment, cftscal and Qt, but no hardware.
'''
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from psiaudio import queue as psi_queue
from psiaudio import stim
from psiaudio.calibration import FlatCalibration

from cfts.inspector import analysis
from cfts.inspector.session import (OutputSequence, ParadigmSession,
                                    read_queue)


FS = 100e3


@pytest.fixture(scope='module')
def app():
    from enaml.application import Application
    from enaml.qt.qt_application import QtApplication
    return Application.instance() or QtApplication()


def make_queue(itis=(0.01, 0.013)):
    '''
    Two tone bursts of opposite polarity, alternating, three of each.
    '''
    calibration = FlatCalibration.from_spl(110)
    q = psi_queue.GroupedFIFOSignalQueue(group_size=2, fs=FS)
    for polarity in (1, -1):
        tone = stim.ToneFactory(FS, 4000, 60, polarity=polarity,
                                calibration=calibration)
        burst = stim.Cos2EnvelopeFactory(FS, 5e-3, 0.5e-3, tone)
        q.append(burst, 3, itis[polarity < 0],
                 metadata={'level': 60, 'tone_polarity': polarity})
    return q, calibration


def make_sequence(**kw):
    q, calibration = make_queue(**kw)
    output = SimpleNamespace(queue=q, fs=FS, name='target', label='Target',
                             channel=SimpleNamespace(name='ao'),
                             calibration=calibration)
    return read_queue(output)


def test_read_queue_schedule():
    sequence = make_sequence()
    assert len(sequence.conditions) == 2
    assert len(sequence.trials) == 6
    assert not sequence.truncated
    assert list(sequence.trials['key']) == \
        [k for _ in range(3) for k in sequence.conditions]
    # The ITI follows the stimulus that was just played.
    iti = sequence.trials['iti'].dropna().round(6)
    assert list(iti) == [0.01, 0.013, 0.01, 0.013, 0.01]


def test_stream_matches_queue():
    '''
    The stream assembled from the schedule is sample for sample what the
    queue plays.
    '''
    sequence = make_sequence()
    q, _ = make_queue()
    expected = q.pop_buffer(int(0.1 * FS))
    np.testing.assert_array_equal(sequence.stream(0, 0.1), expected)
    # Starting partway through a trial.
    np.testing.assert_array_equal(sequence.stream(0.012, 0.03),
                                  expected[1200:4200])


def test_polarity_pairs_cancel():
    sequence = make_sequence()
    pairs = sequence.polarity_pairs()
    assert len(pairs) == 1
    a, b = pairs[0]
    assert analysis.polarity_residual(sequence.waveform(a),
                                      sequence.waveform(b)) == 0
    table = analysis.summarize(sequence)
    assert (table['polarity sum (V)'] == 0).all()
    # 60 dB SPL on a 110 dB SPL/Vrms output is 3.16 mVrms for the plateau.
    # Over each 0.5 ms cos^2 ramp the power averages 3/8 of the plateau's, so
    # the 5 ms burst's mean power is (4 + 2 * 0.5 * 3/8) / 5 of it.
    expected = 10 ** (-50 / 20) * np.sqrt((4 + 2 * 0.5 * 3 / 8) / 5)
    np.testing.assert_allclose(table['rms (V)'].max(), expected, rtol=0.01)


def test_polarity_pairs_ignore_flags():
    # `alternate_polarity` is a bool, not a polarity.
    a = SimpleNamespace(setting={'alternate_polarity': True,
                                 'tone_polarity': 1})
    b = SimpleNamespace(setting={'alternate_polarity': True,
                                 'tone_polarity': -1})
    sequence = OutputSequence('t', 't', 'ao', FS, None,
                              {'a': a, 'b': b}, trials=None)
    assert sequence.polarity_pairs() == [('a', 'b')]


def test_spectrum_level():
    t = np.arange(1000) / FS
    w = np.sqrt(2) * np.sin(2 * np.pi * 4000 * t)
    level = analysis.spectrum(w, FS, FlatCalibration.from_spl(110))
    assert level.idxmax() == 4000
    assert level.max() == pytest.approx(110)
    assert analysis.spectrum(w, FS).max() == pytest.approx(0, abs=1e-9)


def read_context_preferences(session):
    from psi.core.api import Preferences
    point = session.workbench.get_extension_point('psi.experiment.preferences')
    for extension in point.extensions:
        for preference in extension.get_children(Preferences):
            if preference.name == 'context':
                return preference.get_preferences(session.workbench)


def test_session_click(app):
    with ParadigmSession('abr_io_click', fs=FS, spl=110) as session:
        sequence = session.sequences['target']
        assert sequence.channel == 'starship_A_primary'
        assert len(sequence.trials) > 0
        assert session.context['rate'] == 80


def test_session_applies_preferences(app, tmp_path):
    '''
    Settings saved for a paradigm decide what the inspector shows.
    '''
    with ParadigmSession('abr_io_click', fs=FS) as session:
        context = read_context_preferences(session)
    for group in context['parameters'].values():
        if 'rate' in group:
            group['rate']['expression'] = '20'
    filename = tmp_path / 'slow.preferences'
    filename.write_text(yaml.dump({'context': context}))

    with ParadigmSession('abr_io_click', filename, fs=FS) as session:
        assert session.context['rate'] == 20
        t0 = session.sequences['target'].trials['t0']
        np.testing.assert_allclose(np.diff(t0), 1 / 20)


def test_session_switching(app):
    '''
    Paradigms can be set up one after the other in the same process, also
    after one fails.
    '''
    with pytest.raises(Exception):
        ParadigmSession('dpoae_io')
    for paradigm in ('efr_sam_epoch', 'abr_io_click'):
        with ParadigmSession(paradigm) as session:
            assert session.sequences


def test_model_overlay():
    '''
    The sequence plot overlays the outputs checked, in the order the session
    lists them, on one time axis.
    '''
    from cfts.inspector.model import InspectorModel
    # A session without a paradigm behind it.
    session = ParadigmSession.__new__(ParadigmSession)
    session.workbench = None
    session.sequences = {
        'target': make_sequence(),
        'probe': make_sequence(itis=(0.02, 0.02)),
    }
    model = InspectorModel(session=session, overlay=['target'])
    model.output = 'target'
    model.stream_duration = 0.1
    model.set_overlaid('probe', True)
    model.set_overlaid('target', True)
    assert model.overlay == ['target', 'probe']
    np.testing.assert_array_equal(model.stream('probe'),
                                  session.sequences['probe'].stream(0, 0.1))
    np.testing.assert_array_equal(model.stream(), model.stream('target'))
    probe_t0 = session.sequences['probe'].trials['t0']
    assert list(model.onsets('probe')['t0']) == list(probe_t0[probe_t0 < 0.1])
    model.set_overlaid('target', False)
    assert model.overlay == ['probe']


def trf_preferences(tmp_path, masker):
    '''
    Settings for the TRF paradigm with a one-file playlist, prepared for `FS`.
    '''
    from scipy.io import wavfile
    from psiaudio import wav_cache
    rng = np.random.default_rng(0)
    wav = tmp_path / 'speech.wav'
    wavfile.write(wav, 16000, (rng.standard_normal(16000) * 0.1)
                  .astype(np.float32))
    wav_cache.prepare_wav(wav, FS)
    playlist = tmp_path / 'playlist.csv'
    playlist.write_text('filename\nspeech.wav\n')
    context = {
        'parameters': {
            'trf': {
                'trf_playlist': {'path': str(playlist), 'rove': False},
                'trf_level': {'expression': '60', 'rove': False},
            },
            'trf_masker_row': {
                'trf_masker': {'expression': repr(masker), 'rove': False},
                'trf_masker_snr': {'expression': '10', 'rove': False},
            },
        },
        'selectors': {},
        'meta': {},
    }
    filename = tmp_path / 'trf.preferences'
    filename.write_text(yaml.dump({'context': context}))
    return filename


@pytest.mark.parametrize('masker', [True, False])
def test_session_trf_masker(app, tmp_path, masker):
    '''
    The TRF masker's level follows the speech level and the SNR, its peak
    counts toward the output's range, and its settings are in the plan.
    '''
    filename = trf_preferences(tmp_path, masker)
    with ParadigmSession('trf', filename, fs=FS) as session:
        # The level is set by an expression, whatever the token's default.
        assert session.context['masker_bandlimited_noise_level'] == 50
        controller = session.workbench.get_plugin('psi.controller')
        target = controller.get_output('target')
        run_plan = controller.get_input('trf_trial_log').run_plan
        settings = run_plan['settings']
        speech_peak = max(c.source.max_amplitude() for c in
                          session.sequences['target'].conditions.values())
        if masker:
            source = controller.get_output('masker').source
            assert source is not None
            assert settings['masker']['token'] == 'bandlimited_noise'
            assert settings['masker']['level'] == 50
            assert settings['masker']['settings'][
                'masker_bandlimited_noise_level'] == 50
            expected = (speech_peak + source.max_amplitude()) * 1.01
        else:
            assert settings['masker'] is None
            expected = speech_peak * 1.01
        assert target.channel.expected_range[1] == pytest.approx(expected)
