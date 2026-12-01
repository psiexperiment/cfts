'''
State behind the stimulus inspector window.
'''
import logging
import traceback

from atom.api import Atom, Bool, Dict, Float, List, Str, Typed, Value, observe
import numpy as np
import pandas as pd

from . import analysis
from .session import (DEFAULT_FS, DEFAULT_SPL, ParadigmSession,
                      list_paradigms, list_preferences)


log = logging.getLogger(__name__)


class InspectorModel(Atom):

    #: Paradigms that can be inspected, as {name: title}.
    paradigms = Dict()
    paradigm = Str()

    #: Preferences saved for the paradigm. None uses the paradigm's defaults.
    preferences_choices = List()
    preferences = Value()

    fs = Float(DEFAULT_FS)
    spl = Float(DEFAULT_SPL)

    session = Typed(ParadigmSession)

    #: Name of the output being inspected, and what it plays.
    output = Str()
    sequence = Value()

    #: One row per stimulus (see `analysis.summarize`).
    conditions = Typed(pd.DataFrame)

    #: Settings shared by every stimulus, as a two-column table.
    constants = Typed(pd.DataFrame)

    #: The trial schedule of the output.
    trials = Typed(pd.DataFrame)

    #: Key of the stimulus selected in the table.
    key = Str()

    #: Samples of the selected stimulus, and of its opposite-polarity
    #: counterpart (None if it has none).
    waveform = Typed(np.ndarray)
    opposite = Value()

    #: Outputs whose sequences are overlaid in the sequence plot. They share a
    #: time base: each output's trials are timed from the start of the
    #: experiment, when every queued output starts.
    overlay = List(Str())

    #: Scale each overlaid sequence to its own peak, so outputs of very
    #: different levels can be compared.
    normalize = Bool(False)

    #: Start and length (s) of the excerpt of the sequence that is plotted.
    stream_start = Float(0)
    stream_duration = Float(0.25)

    status = Str()
    error = Str()

    def _default_paradigms(self):
        return list_paradigms()

    def paradigm_label(self, name):
        return f'{self.paradigms[name]} ({name})'

    def _observe_paradigm(self, event):
        choices = [None]
        if self.paradigm:
            choices += list_preferences(self.paradigm)
        self.preferences_choices = choices
        # The first saved settings, since the paradigm defaults are rarely
        # what is run.
        self.preferences = choices[1] if len(choices) > 1 else None

    def load(self):
        '''
        Set up the selected paradigm with the selected preferences.
        '''
        self._load(self.paradigm, self.preferences)

    def reload(self):
        '''
        Set up the loaded paradigm again (e.g., after changing `fs` or
        `spl`), whatever is now selected.
        '''
        if self.session is not None:
            self._load(self.session.paradigm.name, self.session.preferences)

    def _load(self, paradigm, preferences):
        if self.session is not None:
            self.session.close()
            self.session = None
        self.sequence = None
        self.output = ''
        self.overlay = []
        self.error = ''
        try:
            self.session = ParadigmSession(paradigm, preferences, fs=self.fs,
                                           spl=self.spl)
        except Exception as e:
            log.exception('Could not set up %s', paradigm)
            self.error = ''.join(traceback.format_exception_only(e)).strip()
            self.status = f'Could not set up {paradigm}'
            return
        self.output = next(iter(self.session.sequences))
        self._observe_output(None)
        self.overlay = [self.output]

    @observe('output')
    def _observe_output(self, event):
        if self.session is None or not self.output:
            return
        sequence = self.sequence = self.session.sequences[self.output]
        self.conditions = analysis.summarize(sequence)
        self.constants = pd.DataFrame(
            [{'setting': k, 'value': str(v)}
             for k, v in sorted(sequence.constant_settings().items())])
        self.trials = sequence.trials
        timing = analysis.schedule_summary(sequence)
        status = f'{len(sequence.conditions)} stimuli, {timing["trials"]} ' \
            f'trials on {sequence.channel} at {sequence.fs:.0f} Hz'
        if timing['trials']:
            status += f', {timing["duration"]:.1f} s'
        if timing.get('truncated'):
            status += ' (schedule cut off)'
        self.status = status
        self.key = ''
        self.key = self.conditions.index[0]

    @observe('key')
    def _observe_key(self, event):
        if not self.key or self.sequence is None:
            return
        self.waveform = self.sequence.waveform(self.key)
        self.opposite = None
        for a, b in self.sequence.polarity_pairs():
            if self.key in (a, b):
                other = b if self.key == a else a
                self.opposite = self.sequence.waveform(other)

    def set_overlaid(self, output, overlaid):
        '''
        Add `output` to, or remove it from, the outputs overlaid in the
        sequence plot, keeping them in the order the session lists them.
        '''
        if self.session is None:
            return
        names = set(self.overlay)
        if overlaid:
            names.add(output)
        else:
            names.discard(output)
        self.overlay = [n for n in self.session.sequences if n in names]

    def stream(self, output=None):
        '''
        The plotted excerpt of what `output` plays (by default, the output
        being inspected).
        '''
        sequence = self._sequence(output)
        if sequence is None:
            return np.array([])
        return sequence.stream(self.stream_start, self.stream_duration)

    def onsets(self, output=None):
        '''
        Trials of `output` (by default, the output being inspected) that start
        in the plotted excerpt of the sequence.
        '''
        sequence = self._sequence(output)
        if sequence is None:
            return None
        t = sequence.trials
        ub = self.stream_start + self.stream_duration
        return t[(t['t0'] >= self.stream_start) & (t['t0'] < ub)]

    def _sequence(self, output):
        if output is None:
            return self.sequence
        if self.session is None:
            return None
        return self.session.sequences.get(output)

    def close(self):
        if self.session is not None:
            self.session.close()
