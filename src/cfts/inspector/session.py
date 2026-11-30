'''
Set up a cfts paradigm the way an experiment would, without hardware, and
read back the stimuli it would play.

The paradigm's own plugins are loaded into a psiexperiment workbench whose
hardware is `cfts.inspector.io_manifest` (psiexperiment's `NullEngine`). A
saved `.preferences` file (the ones the launcher lists) is applied, and the
experiment is taken through the steps that decide what to play:

1. `plugins_started`. cftscal's Starship, Speaker and InputAmplifier objects
   are configured from environment variables, as when the launcher starts an
   experiment (see `inspector_env`).
2. `experiment_initialize`. The context is initialized and the outputs are
   connected to their channels.
3. The paradigm's configure action: the `experiment_prepare` action at
   `CALIBRATION_START_WEIGHT + 1`, the weight the cfts paradigms use for it.
   It fills each output's queue with the stimuli, their order, how many of
   each and the intervals between them.

The rest of `experiment_prepare` (the in-ear calibration, the data stores and
configuring the engines) is skipped. In its place, the Starship outputs are
given a flat calibration of a nominal sensitivity. The speakers get the same
sensitivity as a Nominal calibration (cftscal's `NominalSpeakerCalibration`),
which is what the launcher would pass for a speaker set to Nominal.

The queues are then played out, as the engine would, to get the time each
trial starts. Every trial is assumed to be accepted: in an experiment, a trial
rejected as an artifact is played again.
'''
from contextlib import contextmanager
import copy
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import enaml

from psiaudio.calibration import FlatCalibration

from psi.controller.api import CALIBRATION_START_WEIGHT
from psi.core.api import Preferences
from psi.experiment.api import paradigm_manager

from cftscal import util as cftscal_util
from cftscal.objects import NominalSpeakerCalibration, UnityInputCalibration


log = logging.getLogger(__name__)


IO_MANIFEST = 'cfts.inspector.io_manifest.IOManifest'

#: Modules that register the paradigms that can be inspected.
PARADIGM_MODULES = ('cfts.paradigms',)

#: Default sensitivity of every output (dB SPL at 1 Vrms).
DEFAULT_SPL = 110

#: Default sampling rate of every channel (Hz).
DEFAULT_FS = 100e3

#: Plugins that only record or report the run. They are required by the
#: paradigms but have no part in the stimuli, and the event log needs its
#: table in the experiment window.
SKIP_PLUGINS = {
    'psi.data.sinks.event_log.EventLogManifest',
    'psi.paradigms.core.websocket_mixins.WebsocketClientManifest',
}

#: Sections of a `.preferences` file that decide the stimuli: the context
#: (every parameter and the selectors' settings) and the token chosen for
#: each output. The rest restore the layout of the experiment window.
PREFERENCES = ('context', 'output.')

#: Weight of the action that configures the experiment. See module docstring.
CONFIGURE_WEIGHT = CALIBRATION_START_WEIGHT + 1

#: Longest an output's sequence is played out for. Anything after it is left
#: out of the trial schedule.
MAX_SEQUENCE_DURATION = 3600

#: Number of samples generated at a time when playing out a queue.
BLOCK_SIZE = 2**16


class InspectorError(Exception):
    pass


def list_paradigms():
    '''
    Paradigms that can be inspected, as {name: title}.
    '''
    import_paradigms()
    return {p.name: p.title for p in paradigm_manager.list_paradigms()}


def import_paradigms():
    for module in PARADIGM_MODULES:
        __import__(module)


def list_preferences(paradigm):
    '''
    The `.preferences` files saved for `paradigm`, the same ones the launcher
    lists.
    '''
    import_paradigms()
    return list(paradigm_manager.get_paradigm(paradigm).list_preferences())


def inspector_env(spl=DEFAULT_SPL):
    '''
    The environment the launcher would give an experiment, for the channels in
    `cfts.inspector.io_manifest`.

    Starship A is the test (and left) Starship, B the nontest (and right) one,
    and speaker_1 is the free-field speaker. Microphones have a unity
    calibration and no gain, and speakers have a flat calibration of `spl` dB
    SPL at 1 Vrms.
    '''
    mic = UnityInputCalibration().to_string()
    speaker = NominalSpeakerCalibration(spl).to_string()
    env = {
        'CFTSCAL_IO': IO_MANIFEST,
        'CFTSCAL_TEST_STARSHIP': 'starship_A',
        'CFTSCAL_LEFT_STARSHIP': 'starship_A',
        'CFTSCAL_NONTEST_STARSHIP': 'starship_B',
        'CFTSCAL_RIGHT_STARSHIP': 'starship_B',
        'CFTSCAL_SPEAKER': 'speaker_1',
        'CFTSCAL_INPUT_AMPLIFIER': 'eeg',
        'CFTSCAL_INPUT_AMPLIFIER_EEG_GAIN': '0',
        'CFTSCAL_INPUT_AMPLIFIER_EEG_FREQ_LB': '0',
        'CFTSCAL_INPUT_AMPLIFIER_EEG_FREQ_UB': '0',
    }
    for starship in ('STARSHIP_A', 'STARSHIP_B'):
        env[f'CFTSCAL_STARSHIP_{starship}'] = mic
        env[f'CFTSCAL_STARSHIP_{starship}_GAIN'] = '0'
    for speaker_name in ('speaker_1', 'speaker_2'):
        env[f'CFTSCAL_SPEAKER_{speaker_name.upper()}'] = speaker
    return env


@contextmanager
def patched_env(env):
    '''
    Set `env` while the paradigm is loaded, and restore the environment (and
    cftscal's cached IO manifest, which `CFTSCAL_IO` selects) after.
    '''
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    cftscal_util.reset_io_manifest()
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        cftscal_util.reset_io_manifest()


@dataclass
class Condition:
    '''
    One stimulus queued on an output: a distinct waveform and the settings it
    was generated from.
    '''
    key: str
    setting: dict
    trials: float
    duration: float
    source: object = field(repr=False)

    def waveform(self):
        '''
        The samples played for one trial of this stimulus. The source is reset
        for each trial, as the queue does, so a stimulus that changes from
        trial to trial (e.g., noise that is not seeded) differs from call to
        call.
        '''
        source = copy.deepcopy(self.source)
        if isinstance(source, np.ndarray):
            return source
        source.reset()
        return source.get_samples_remaining()


@dataclass
class OutputSequence:
    '''
    What a queued output plays: its stimuli and the trial schedule.
    '''
    name: str
    label: str
    channel: str
    fs: float
    calibration: object = field(repr=False)
    #: Stimuli by key, in the order they are first played.
    conditions: dict
    #: One row per trial: `trial`, `t0` (s re. the start of the output),
    #: `key`, `duration` and `iti` (s from the end of the trial to the start
    #: of the next).
    trials: pd.DataFrame
    #: True if the schedule was cut off at `MAX_SEQUENCE_DURATION`.
    truncated: bool = False

    def condition_table(self):
        '''
        The stimuli as a table, one row per condition, with the settings that
        differ between them, the number of trials and their duration.
        '''
        settings = pd.DataFrame([c.setting for c in self.conditions.values()])
        varies = [c for c in settings.columns
                  if settings[c].astype(str).nunique() > 1]
        table = settings[varies].copy()
        table['trials'] = [c.trials for c in self.conditions.values()]
        table['duration'] = [c.duration for c in self.conditions.values()]
        table.index = pd.Index(list(self.conditions), name='key')
        return table

    def constant_settings(self):
        '''
        The settings shared by every stimulus.
        '''
        settings = pd.DataFrame([c.setting for c in self.conditions.values()])
        return {c: settings[c].iloc[0] for c in settings.columns
                if settings[c].astype(str).nunique() == 1}

    def waveform(self, key):
        return self.conditions[key].waveform()

    def stream(self, start, duration):
        '''
        The samples the output plays from `start` for `duration` seconds,
        assembled from the trial schedule.
        '''
        i_start = int(round(start * self.fs))
        n = int(round(duration * self.fs))
        stream = np.zeros(n)
        t = self.trials
        playing = t[(t['t0'] < start + duration)
                    & (t['t0'] + t['duration'] > start)]
        cache = {}
        for row in playing.itertuples():
            i0 = int(round(row.t0 * self.fs)) - i_start
            if row.key not in cache:
                cache[row.key] = self.waveform(row.key)
            w = cache[row.key]
            lb, ub = max(i0, 0), min(i0 + len(w), n)
            stream[lb:ub] = w[lb - i0:ub - i0]
        return stream

    def polarity_pairs(self):
        '''
        Conditions that differ only in their polarity, as a list of (key,
        opposite key). A setting is a polarity if its name ends in
        `_polarity`.
        '''
        pairs = []
        by_setting = {}
        for key, c in self.conditions.items():
            polarity = {k: v for k, v in c.setting.items()
                        if k.endswith('_polarity') and is_polarity(v)}
            if not polarity:
                continue
            rest = tuple(sorted((k, repr(v)) for k, v in c.setting.items()
                                if k not in polarity))
            for other_key, other_polarity in by_setting.get(rest, []):
                if all(other_polarity[k] == -v for k, v in polarity.items()):
                    pairs.append((other_key, key))
            by_setting.setdefault(rest, []).append((key, polarity))
        return pairs


def is_polarity(value):
    # Not a bool (e.g., `alternate_polarity`), which is also an int.
    return not isinstance(value, (bool, np.bool_)) and value in (-1, 1)


def play_out(queue, fs, max_duration=MAX_SEQUENCE_DURATION):
    '''
    Play `queue` out as an output would, and return each trial as it starts
    (the queue's `added` notifications) and whether the queue was still
    playing at `max_duration`.

    Each trial is counted as played (the queue is decremented), as if no trial
    were rejected.
    '''
    added = []
    queue.connect(added.append, 'added')
    max_samples = int(round(max_duration * fs))
    samples = 0
    while not queue.is_empty() and samples < max_samples:
        n = min(BLOCK_SIZE, max_samples - samples)
        queue.pop_buffer(n, decrement=True)
        samples += n
    queue.notifier.join()
    return added, not queue.is_empty()


def read_queue(output, max_duration=MAX_SEQUENCE_DURATION):
    queue = output.queue
    added, truncated = play_out(queue, output.fs, max_duration)
    conditions = {}
    rows = []
    for i, info in enumerate(added):
        key = info['key']
        if key not in conditions:
            data = queue.get_info(key)
            conditions[key] = Condition(
                key=key,
                setting=dict(info['metadata']),
                trials=data['requested_trials'],
                duration=info['duration'],
                source=data['source'],
            )
        rows.append({'trial': i, 't0': info['t0'], 'key': key,
                     'duration': info['duration']})
    trials = pd.DataFrame(rows, columns=['trial', 't0', 'key', 'duration'])
    if len(trials):
        end = trials['t0'] + trials['duration']
        trials['iti'] = trials['t0'].shift(-1) - end
    else:
        trials['iti'] = []
    return OutputSequence(
        name=output.name,
        label=output.label or output.name,
        channel=output.channel.name,
        fs=output.fs,
        calibration=output.calibration,
        conditions=conditions,
        trials=trials,
        truncated=truncated,
    )


def get_manifests(paradigm):
    '''
    New instances of the manifests of the plugins `paradigm` requires.

    `PluginDescription.manifest` keeps the one instance it creates, and a
    manifest belongs to the workbench it was registered with.
    '''
    manifests = []
    for plugin in paradigm.plugins:
        if not plugin.required:
            continue
        vars(plugin).pop('manifest', None)
        manifest = plugin.manifest
        name = f'{type(manifest).__module__}.{type(manifest).__name__}'
        if name in SKIP_PLUGINS:
            continue
        manifests.append(manifest)
    return manifests


def load_preferences(workbench, filename):
    '''
    Apply the sections of the `.preferences` file that decide the stimuli (see
    `PREFERENCES`).
    '''
    state = yaml.load(Path(filename).read_text(), Loader=yaml.Loader)
    point = workbench.get_extension_point('psi.experiment.preferences')
    for extension in point.extensions:
        for preference in extension.get_children(Preferences):
            if not preference.name.startswith(PREFERENCES):
                continue
            if preference.name not in state:
                log.warning('%s has no saved %s', filename, preference.name)
                continue
            preference.set_preferences(workbench, state[preference.name])


class ParadigmSession:
    '''
    A paradigm set up with saved preferences, and the sequences its queued
    outputs play.

    Parameters
    ----------
    paradigm : str
        Name of the paradigm (e.g., 'abr_io').
    preferences : {str, Path, None}
        `.preferences` file to apply. If None, the paradigm's defaults are
        used.
    fs : float
        Sampling rate of every channel.
    spl : float
        Sensitivity of every output, in dB SPL at 1 Vrms.
    max_duration : float
        Longest each output's sequence is played out for (s).
    '''

    def __init__(self, paradigm, preferences=None, fs=DEFAULT_FS,
                 spl=DEFAULT_SPL, max_duration=MAX_SEQUENCE_DURATION):
        import_paradigms()
        self.paradigm = paradigm_manager.get_paradigm(paradigm)
        self.preferences = Path(preferences) if preferences else None
        self.fs = fs
        self.spl = spl
        self.max_duration = max_duration
        self.workbench = None
        self.sequences = {}
        self.context = {}
        self._load()

    def _load(self):
        try:
            self._setup()
        except Exception:
            self.close()
            raise

    def _setup(self):
        with enaml.imports():
            from psi.application.workbench import PSIWorkbench

        with patched_env(inspector_env(self.spl)):
            workbench = self.workbench = PSIWorkbench()
            workbench.register_core_plugins(IO_MANIFEST,
                                            get_manifests(self.paradigm))
            controller = workbench.get_plugin('psi.controller')
            core = workbench.get_plugin('enaml.workbench.core')
            # Starship outputs are calibrated in the ear at the start of an
            # experiment, which is skipped. The speakers' calibration is
            # replaced by the Nominal one in `inspector_env` on
            # `plugins_started`.
            calibration = FlatCalibration.from_spl(self.spl)
            for channel in controller.get_channels(timing='hardware',
                                                   active=False):
                channel.fs = self.fs
                if channel in controller.get_channels('analog', 'output',
                                                      active=False):
                    channel.calibration = calibration

            configure = self._find_configure(controller)
            if self.preferences is not None:
                load_preferences(workbench, self.preferences)

            controller.invoke_actions('plugins_started')
            controller.invoke_actions('experiment_initialize')
            for action in configure:
                action.invoke(core, timestamp=0, event='experiment_prepare')

        context = workbench.get_plugin('psi.context')
        self.context = context.get_values()
        for output in controller.io.outputs.values():
            if getattr(output, 'queue', None) is None:
                continue
            self.sequences[output.name] = read_queue(output,
                                                     self.max_duration)
        if not self.sequences:
            raise InspectorError(
                f'{self.paradigm.title} did not queue any stimuli. Only '
                'paradigms that play their stimuli from a queue can be '
                'inspected.')

    def _find_configure(self, controller):
        '''
        The paradigm's configure actions. See module docstring.
        '''
        # The controller has no public list of its actions.
        actions = [a for a in controller._actions
                   if 'experiment_prepare' in a.dependencies
                   and a.weight == CONFIGURE_WEIGHT]
        if not actions:
            raise InspectorError(
                f'{self.paradigm.title} has no configure action (an '
                f'experiment_prepare action at weight {CONFIGURE_WEIGHT}), so '
                'the inspector cannot tell how it sets up its stimuli.')
        return actions

    def close(self):
        '''
        Stop the controller's thread and drop the workbench.
        '''
        if self.workbench is None:
            return
        workbench, self.workbench = self.workbench, None
        workbench.get_plugin('psi.controller').stop()
        flush_events()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def flush_events():
    '''
    Run the calls the plugins left queued for the GUI thread (e.g., updates of
    widgets that were never shown), so they don't run during the next
    session. They refer to objects that have been destroyed, so their errors
    are logged and dropped.
    '''
    from enaml.qt.QtWidgets import QApplication
    if QApplication.instance() is None:
        return
    # An error stops Qt from delivering the rest, so carry on until a pass
    # gets through them all.
    for _ in range(1000):
        try:
            QApplication.processEvents()
            return
        except Exception as e:
            log.debug('Dropped a call left by a closed session: %s', e)
