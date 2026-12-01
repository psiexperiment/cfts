'''
Enabling and disabling input/output channels under File > Update Hardware
Config: every channel is enabled until switched off there, a disabled
channel is hidden from the launcher's main window and ignored when an
experiment is launched, and channels are listed in natural order (Output 10
after Output 9).
'''
import json
from types import SimpleNamespace

import enaml
import pytest

with enaml.imports():
    from cfts.app.exp_launcher_gui import (
        enabled_speakers, enabled_starships, filter_channels, select_enabled,
        Settings, sort_channels,
    )


def _fake_manifest(monkeypatch, *channels):
    import cftscal.util
    from psi.controller.api import HardwareAIChannel, HardwareAOChannel
    classes = {'hw_ai': HardwareAIChannel, 'hw_ao': HardwareAOChannel}
    objs = [classes[t](name=n, label=n, supported_devices=[d])
            for t, n, d in channels]
    manifest = SimpleNamespace(traverse=lambda: iter(objs))
    monkeypatch.setattr(cftscal.util, 'io_manifest', lambda: manifest)


RIG = (
    ('hw_ai', 'starship_A_microphone', 'starship'),
    ('hw_ao', 'starship_A_primary', 'starship'),
    ('hw_ao', 'starship_A_secondary', 'starship'),
    ('hw_ai', 'starship_B_microphone', 'starship'),
    ('hw_ao', 'starship_B_primary', 'starship'),
    ('hw_ao', 'starship_B_secondary', 'starship'),
    ('hw_ao', 'speaker_10', 'speaker'),
    ('hw_ao', 'speaker_9', 'speaker'),
    ('hw_ai', 'eeg', 'input_amplifier'),
)


@pytest.fixture
def settings(monkeypatch):
    _fake_manifest(monkeypatch, *RIG)
    settings = Settings()
    settings.load_config()
    return settings


def test_everything_enabled_by_default(settings):
    assert settings.disabled_channels == []
    assert list(settings.enabled_starships()) == ['starship_A', 'starship_B']
    assert list(settings.enabled_speakers()) == ['speaker_9', 'speaker_10']


def test_set_channels_enabled(settings):
    settings.set_channels_enabled(['speaker_9', 'eeg'], False)
    assert settings.disabled_channels == ['eeg', 'speaker_9']
    assert not settings.channel_enabled('eeg')
    settings.set_channels_enabled(['eeg'], True)
    assert settings.disabled_channels == ['speaker_9']
    # Assigned anew rather than mutated, so Enaml bindings see the change.
    seen = []
    settings.observe('disabled_channels', seen.append)
    settings.set_channels_enabled(['speaker_10'], False)
    assert len(seen) == 1
    # Nothing changes, so no notification.
    settings.set_channels_enabled(['speaker_10'], False)
    assert len(seen) == 1


def test_starship_enabled_by_its_microphone(settings):
    settings.set_channels_enabled(['starship_B_microphone'], False)
    assert list(settings.enabled_starships()) == ['starship_A']
    # The starship's outputs don't switch it off; only its microphone does.
    settings.set_channels_enabled(['starship_B_microphone'], True)
    settings.set_channels_enabled(['starship_A_primary'], False)
    assert list(settings.enabled_starships()) == ['starship_A', 'starship_B']


def test_enabled_inputs(settings):
    settings.set_channels_enabled(['eeg'], False)
    assert settings.enabled_inputs() == {
        'starship_A_microphone': 'starship_A_microphone',
        'starship_B_microphone': 'starship_B_microphone',
    }


def test_natural_order():
    channels = {'Output 10': 'ao10', 'Output 9': 'ao9', 'Output 1': 'ao1'}
    assert sort_channels(channels) == [
        ('Output 1', 'ao1'), ('Output 9', 'ao9'), ('Output 10', 'ao10'),
    ]
    assert list(select_enabled(channels, ['ao1'])) == \
        ['Output 9', 'Output 10']
    speakers = {'speaker_10': {'label': 'Speaker 10'},
                'speaker_9': {'label': 'Speaker 9'}}
    assert list(enabled_speakers(speakers, [])) == \
        ['speaker_9', 'speaker_10']
    starships = {'starship_10': {'label': '10'}, 'starship_9': {'label': '9'},
                 'starship_1': {'label': '1'}}
    assert list(enabled_starships(starships, ['starship_1_microphone'])) == \
        ['starship_9', 'starship_10']


def test_filter_channels():
    channels = {
        'ADAT 10': 'fireface_ai_20',
        'ADAT 9': 'fireface_ai_19',
        'Analog 1': 'fireface_ai_1',
        'Starship A microphone': 'starship_A_microphone',
    }
    # Blank keeps everything, in natural order.
    assert list(filter_channels(channels, '')) == \
        ['ADAT 9', 'ADAT 10', 'Analog 1', 'Starship A microphone']
    assert len(filter_channels(channels, '  ')) == 4
    # Ignores case, and keeps the natural order.
    assert list(filter_channels(channels, 'adat')) == ['ADAT 9', 'ADAT 10']
    # Matches the name as well as the label.
    assert list(filter_channels(channels, 'ai_1')) == \
        ['ADAT 9', 'Analog 1']
    assert list(filter_channels(channels, 'STARSHIP_a')) == \
        ['Starship A microphone']
    assert filter_channels(channels, 'speaker') == {}


def test_disabled_channels_in_natural_order(settings):
    settings.set_channels_enabled(['speaker_10', 'speaker_9'], False)
    assert settings.disabled_channels == ['speaker_9', 'speaker_10']


def test_find_output_ignores_disabled(settings):
    # Both speakers set to the left ear is ambiguous ...
    settings.speaker_config['speaker_9']['ear'] = 'left'
    settings.speaker_config['speaker_10']['ear'] = 'left'
    with pytest.raises(ValueError):
        settings.find_output('left')
    # ... until one is disabled, which also hides its ear setting.
    settings.set_channels_enabled(['speaker_10'], False)
    assert settings.find_output('left') == 'speaker_9'

    settings.starship_config['starship_A']['ear'] = 'right'
    assert settings.find_output('right', monaural=False) == 'starship_A'
    settings.set_channels_enabled(['starship_A_microphone'], False)
    with pytest.raises(ValueError):
        settings.find_output('right', monaural=False)


def test_hardware_config_round_trip(settings, tmp_path):
    filename = tmp_path / 'hardware.json'
    settings.set_channels_enabled(['speaker_10', 'starship_B_microphone'],
                                  False)
    settings.save_hardware_config(filename)
    assert json.loads(filename.read_text())['disabled_channels'] == \
        ['speaker_10', 'starship_B_microphone']

    loaded = Settings()
    loaded.load_hardware_config(filename)
    assert loaded.disabled_channels == ['speaker_10', 'starship_B_microphone']


def test_old_hardware_config_enables_everything(settings, tmp_path):
    # Saved before channels could be disabled.
    filename = tmp_path / 'hardware.json'
    filename.write_text(json.dumps({'output_sensors': {}}))
    settings.set_channels_enabled(['speaker_9'], False)
    settings.load_hardware_config(filename)
    assert settings.disabled_channels == []
