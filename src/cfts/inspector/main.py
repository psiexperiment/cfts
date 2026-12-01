'''
`cfts-inspect`: look at the stimuli a cfts paradigm plays with saved settings,
without running the experiment. See `cfts.inspector.session` for how the
paradigm is set up.
'''
import argparse
import logging
from pathlib import Path
import sys

import pandas as pd

from . import analysis
from .session import (DEFAULT_FS, DEFAULT_SPL, MAX_SEQUENCE_DURATION,
                      ParadigmSession, list_paradigms, list_preferences)


def find_preferences(paradigm, preferences):
    '''
    The `.preferences` file named by `preferences`: a path, or the name of one
    saved for `paradigm` (as the launcher lists them).
    '''
    if preferences is None:
        return None
    path = Path(preferences)
    if path.exists():
        return path
    saved = list_preferences(paradigm)
    for p in saved:
        if p.stem == preferences or p.name == preferences:
            return p
    names = '\n'.join(f'  {p.stem}' for p in saved) or '  (none)'
    raise SystemExit(f'No settings named "{preferences}" for {paradigm}. '
                     f'Saved settings are:\n{names}')


def print_paradigms():
    for name, title in sorted(list_paradigms().items()):
        print(f'{name:32} {title}')


def print_preferences(paradigm):
    for p in list_preferences(paradigm):
        print(p.stem)


def print_check(session):
    print(f'{session.paradigm.title} ({session.paradigm.name}), settings: '
          f'{session.preferences.stem if session.preferences else "defaults"}')
    with pd.option_context('display.max_rows', None, 'display.width', 200,
                           'display.max_columns', None):
        for sequence in session.sequences.values():
            timing = analysis.schedule_summary(sequence)
            print(f'\nOutput {sequence.name} on {sequence.channel} at '
                  f'{sequence.fs:.0f} Hz: {len(sequence.conditions)} stimuli, '
                  f'{timing["trials"]} trials')
            if timing['trials']:
                print(f'  Sequence lasts {timing["duration"]:.2f} s'
                      + (' (cut off)' if timing['truncated'] else '')
                      + f'; interval between trials '
                      f'{timing["iti_min"] * 1e3:.2f} to '
                      f'{timing["iti_max"] * 1e3:.2f} ms')
            table = analysis.summarize(sequence).reset_index(drop=True)
            print(table.to_string())


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='cfts-inspect',
        description='Inspect the stimuli a cfts paradigm plays with saved '
        'settings, without running the experiment or any hardware.')
    parser.add_argument('paradigm', nargs='?',
                        help='Paradigm (e.g., abr_io). Use --list to see '
                        'them all.')
    parser.add_argument('preferences', nargs='?',
                        help='Saved settings for the paradigm: the name the '
                        'launcher lists, or a path to a .preferences file. '
                        'The paradigm defaults are used if omitted.')
    parser.add_argument('--list', action='store_true',
                        help='List the paradigms or, with a paradigm, its '
                        'saved settings.')
    parser.add_argument('--fs', type=float, default=DEFAULT_FS,
                        help='Sampling rate of the outputs (Hz).')
    parser.add_argument('--spl', type=float, default=DEFAULT_SPL,
                        help='Sensitivity of the outputs, in dB SPL at 1 '
                        'Vrms.')
    parser.add_argument('--max-duration', type=float,
                        default=MAX_SEQUENCE_DURATION,
                        help='Longest the trial schedule is worked out for '
                        '(s).')
    parser.add_argument('--check', action='store_true',
                        help='Print a summary of the stimuli instead of '
                        'opening the window.')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    if args.list:
        if args.paradigm:
            print_preferences(args.paradigm)
        else:
            print_paradigms()
        return 0

    # The paradigms are Enaml, and need an application even without a window.
    from enaml.qt.qt_application import QtApplication
    app = QtApplication()

    if args.check:
        if not args.paradigm:
            parser.error('--check needs a paradigm')
        preferences = find_preferences(args.paradigm, args.preferences)
        with ParadigmSession(args.paradigm, preferences, fs=args.fs,
                             spl=args.spl,
                             max_duration=args.max_duration) as session:
            print_check(session)
        return 0

    import enaml
    from psi.core.app_id import set_app_id
    from .model import InspectorModel
    with enaml.imports():
        from .gui import LauncherWindow

    model = InspectorModel(fs=args.fs, spl=args.spl)
    if args.paradigm:
        model.paradigm = args.paradigm
        if args.preferences:
            model.preferences = find_preferences(args.paradigm,
                                                 args.preferences)
    set_app_id('psi.cfts.inspector')
    launcher = LauncherWindow(model=model)
    launcher.show()
    # Given a paradigm, go straight to its stimuli.
    if args.paradigm:
        launcher.inspect()
    app.start()
    return 0


if __name__ == '__main__':
    sys.exit(main())
