'''
Which calibrations the cfts launcher accepts for a starship (from its
microphone's entry under File > Update Hardware Config > Inputs) and a
speaker (from its entry under Outputs).
'''
import json
from types import SimpleNamespace

import enaml
import pytest

from cftscal.objects import (
    NominalInputCalibration, NominalSpeakerCalibration, speaker_manager,
    starship_manager,
)
from cftscal.plugins.settings import (
    MultiTypeSensorReference, SpeakerCalibrationReference,
)

with enaml.imports():
    from cfts.app.exp_launcher_gui import Settings


def resolve(device_type, sensitivity=1.0):
    sensor = MultiTypeSensorReference(device_type=device_type,
                                      sensitivity=sensitivity)
    settings = SimpleNamespace(
        monitor_input_sensors={'starship_K_microphone': sensor},
        output_sensors={},
    )
    return Settings.equipment_calibration(settings, 'starship_K', 'Starship')


def test_unconfigured_starship_rejected():
    # Unity is what an input channel nobody has configured defaults to.
    assert resolve('Unity') is None
    assert resolve('Meas. Mic.') is None


def test_nominal_starship_accepted():
    # E.g., the digital loopback in cftscal.io.keyboard, which has no
    # starship calibration on file.
    sensor = resolve('Nominal', 50)
    assert sensor is not None
    # The paradigm loads it from the string the launcher passes on.
    cal_str = sensor.get_calibration().to_string()
    cal = starship_manager.from_string(cal_str)
    assert isinstance(cal, NominalInputCalibration)
    assert cal.sensitivity == 50


def test_nominal_starship_needs_sensitivity():
    assert resolve('Nominal', 0) is None


def resolve_speaker(device_type, sensitivity=110):
    sensor = SpeakerCalibrationReference(device_type=device_type,
                                         sensitivity=sensitivity)
    settings = SimpleNamespace(monitor_input_sensors={},
                               output_sensors={'speaker_1': sensor})
    return Settings.equipment_calibration(settings, 'speaker_1', 'Speaker')


def test_uncalibrated_speaker_rejected():
    # No speaker calibration picked.
    assert resolve_speaker('Speaker') is None
    assert resolve_speaker('Nominal', 0) is None


def test_nominal_speaker_accepted():
    # E.g., the sound card outputs in cftscal.io.keyboard.
    sensor = resolve_speaker('Nominal', 120)
    assert sensor is not None
    cal_str = sensor.get_calibration().to_string()
    cal = speaker_manager.from_string(cal_str)
    assert isinstance(cal, NominalSpeakerCalibration)
    assert cal.spl == 120


def test_hardware_config_with_starship_output_loads(monkeypatch, tmp_path):
    # Outputs used to offer starship calibrations. A hardware config saved
    # with one still loads, leaving that output for the user to set.
    monkeypatch.setenv('CFTSCAL_IO', 'cftscal.io.keyboard.IOManifest')
    filename = tmp_path / 'hardware.json'
    filename.write_text(json.dumps({'output_sensors': {
        'speaker_1': {'name': 'A/B', 'device_type': 'Starship',
                      'sensitivity': 1.0},
        'speaker_2': {'name': '', 'device_type': 'Nominal',
                      'sensitivity': 120.0},
    }}))
    settings = Settings()
    settings.load_hardware_config(filename)
    speaker_1 = settings.output_sensors['speaker_1']
    assert (speaker_1.device_type, speaker_1.name) == ('Speaker', '')
    assert settings.equipment_calibration('speaker_1', 'Speaker') is None
    speaker_2 = settings.equipment_calibration('speaker_2', 'Speaker')
    assert speaker_2.get_calibration().spl == 120


def _fake_manifest(monkeypatch, *channels):
    import cftscal.util
    from psi.controller.api import HardwareAIChannel, HardwareAOChannel
    classes = {'hw_ai': HardwareAIChannel, 'hw_ao': HardwareAOChannel}
    objs = [classes[t](name=n, label=n, supported_devices=[d])
            for t, n, d in channels]
    manifest = SimpleNamespace(traverse=lambda: iter(objs))
    monkeypatch.setattr(cftscal.util, 'io_manifest', lambda: manifest)


def test_config_loads_without_starships(monkeypatch):
    # Freefield rigs have speakers but no starship.
    _fake_manifest(monkeypatch, ('hw_ao', 'speaker_1', 'speaker'))
    settings = Settings()
    settings.load_config()
    assert settings.starship_config == {}
    assert list(settings.speaker_config) == ['speaker_1']
    # Nor an EEG amplifier (e.g., MEMR and DPOAE only).
    assert settings.input_amp_config['input_name'] is None


def test_config_drops_missing_amplifier(monkeypatch, tmp_path):
    _fake_manifest(monkeypatch, ('hw_ao', 'speaker_1', 'speaker'),
                   ('hw_ai', 'eeg', 'input_amplifier'))
    filename = tmp_path / 'config.json'
    for saved, expected in (('eeg', 'eeg'), ('old_eeg', None)):
        filename.write_text(json.dumps(
            {'input_amp_config': {'input_name': saved}}))
        settings = Settings()
        settings.load_config(filename)
        assert settings.input_amp_config['input_name'] == expected


def test_config_loads_without_speakers(monkeypatch):
    _fake_manifest(monkeypatch,
                   ('hw_ai', 'starship_A_microphone', 'starship'),
                   ('hw_ao', 'starship_A_primary', 'starship'),
                   ('hw_ao', 'starship_A_secondary', 'starship'))
    settings = Settings()
    settings.load_config()
    assert list(settings.starship_config) == ['starship_A']
    assert settings.speaker_config == {}
