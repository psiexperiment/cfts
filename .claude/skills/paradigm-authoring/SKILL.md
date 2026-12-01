---
name: cfts-paradigm-authoring
description: Use when creating a new auditory experiment paradigm or modifying an existing paradigm in CFTS (cfts/src/cfts/paradigms). Explains the ControllerManifest architecture, the two stimulus generation paths (declarative token blocks vs. queuing psiaudio factories directly), which existing paradigms to copy from, launcher registration, and how to verify a new paradigm.
---

# CFTS Paradigm Authoring Guide

CFTS paradigms run on top of `psiexperiment` and use declarative Enaml
manifests to wire together stimulus generation, DAQ hardware I/O, trial
sequences, live plotting and data stores. This guide describes the patterns
and points to the existing paradigms that use them. Paths are relative to the
cfts repo root; functions and classes are named rather than cited by line
number, so search for them.

## 1. Stimulus generation: token blocks vs. direct factories

Stimuli do not have to be built from declarative token blocks. Pick the path
by how much control over the waveform you need.

### Path A: declarative token blocks (`psi.token.tokens`)

- **When to use**: stimuli that the primitives in `psi.token.primitives`
  can describe (`Tone`, `Click`, `Chirp`, `SAMTone`, `BandlimitedFIRNoise`,
  envelopes such as `Cos2Envelope` and `SquareWaveEnvelope`, ...). This is
  what almost every CFTS paradigm uses, including complex ones.
- **How it works**: the manifest declares a tree of blocks under
  `psi.token.tokens` (e.g., a `Tone` inside an `Envelope`). Their parameters
  register in the context as `{output}_{block}_{param}`. The output picks a
  token with `workbench.get_plugin('psi.token').get_token(name)`, and the
  configure handler queues one setting per trial type with
  `output.add_setting(setting, averages, iti)`.
- **Examples**:
  - `abr_base.enaml` (`ABRBaseManifest`): token declarations.
  - `abr_io.enaml` (`configure_tone_queue`, `configure_click_queue`):
    choosing a queue and calling `add_setting`.
  - `memr.enaml` (`configure_memr`): two outputs (probe and elicitor), each
    with its own tokens and queue, kept in step.

### Path B: queuing factories directly (`output.add_factory`)

- **When to use**: you need sample-level control that no token primitive
  gives, e.g., playing WAV/FLAC files or a waveform computed in Python.
- **How it works**: omit `psi.token.tokens`. In the configure handler, build
  any `psiaudio.stim` factory (e.g., `PreparedWavFileFactory`) with its
  calibration, set `output.queue` (e.g., `FIFOSignalQueue()`), and queue
  each factory with `output.add_factory(factory, averages, iti, metadata)`.
- **Example**: `trf.enaml` (`configure_trf`) is currently the only paradigm
  that does this. It queues one `PreparedWavFileFactory` per file, with its
  helper logic in `trf_util.py`.

## 2. Existing paradigms to copy from

All in `src/cfts/paradigms/`. Start from the smallest one that matches what
you need; `memr.enaml` is about 1,800 lines.

| Paradigm | Files | Techniques |
| :--- | :--- | :--- |
| Tone & click ABR | `abr_base.enaml`, `abr_io.enaml` | Token blocks (`Envelope` wrapping `Tone`; `Click`), alternating polarity, `QueuedEpochOutput` feeding `ExtractEpochs`, rounding averages up to even. |
| ABR adaptation | `abr_adaptation.enaml` | Token blocks for trains of tone pips. |
| Binaural interaction (BIC) | `bic.enaml`, `bic_util.py` | Left/right outputs, per-condition queueing; pure-Python helpers in a tested `_util` module. |
| Crosstalk | `crosstalk.enaml`, `crosstalk_util.py` | Alternating between ears with `InterleavedFIFOSignalQueue`, two microphone epoch extractors. |
| WAV playlist / TRF | `trf.enaml`, `trf_util.py` | No token blocks: `PreparedWavFileFactory` + `add_factory`, full-bandwidth EEG, BIDS events sidecar. |
| Modulated EFR | `efr_epochs.enaml` | `SAMTone`, `SquareWaveEnvelope`, `CFTSSequenceSelector`, live `GroupedEpochFFTPlot`. |
| MEMR | `memr.enaml` | Probe (click or chirp) + noise elicitor outputs, `@coroutine` processing pipelines that reject trials and requeue them (`queue.decrement_key`), a `question` dialog when settings exceed the hardware. |
| MOC | `moc.enaml`, `moc_pipeline.py` | Elicitor + probe; processing pipeline in a tested module. |
| DPOAE | `dpoae_base.enaml`, `dpoae_io.enaml`, `dpgram.enaml` | Two primaries on separate `EpochOutput`s, `@coroutine` `process` pipeline with an online noise-floor stopping criterion, `check_range`. |

## 3. Manifest structure and extension points

All paradigms inherit from `ControllerManifest`:

```
ControllerManifest
  ├── psi.token.tokens         (omit when queuing factories directly)
  ├── psi.controller.io        (QueuedEpochOutput, EpochOutput, ExtractEpochs)
  ├── psi.context.items        (ContextGroup, Parameter, EnumParameter, Expression)
  ├── psi.context.selectors    (CFTSSelector, CFTSSequenceSelector)
  ├── enaml.workbench.core.commands (configure handler)
  ├── psi.controller.actions   (e.g., experiment_prepare, engines_configured, <output>_end)
  ├── psi.data.sinks           (BinaryStore, TextStore, TableStore)
  └── psi.data.plots           (dock items, ViewBox, PlotContainer)
```

### Rules

1. **Connect the output queue to the epoch extractor.** In
   `psi.controller.io`, subscribe the extractor to the output's queue so
   epochs are cut at the exact sample each stimulus starts, with no
   hardware trigger:
   ```enaml
   QueuedEpochOutput: output:
       name = 'target'
       queue ::
           extract.subscribe_to_queue(self.queue)
   ```
   See `ABRBaseManifest` in `abr_base.enaml`.
2. **Set the DAC's expected range from the calibration.** In the configure
   handler, set `output.channel.expected_range` from the largest scaling
   factor the experiment needs, so the hardware range is chosen correctly
   and settings the hardware can't produce are caught before the run.
   - For tones, use the shared helper `check_range(outputs, settings)` in
     `cfts_mixins.enaml` (used by `dpoae_io.enaml`, `dpgram.enaml`,
     `moc.enaml`) instead of writing the calculation again. It converts RMS
     to peak (`* np.sqrt(2)`) with 1% headroom (`* 1.01`), sums tones that
     share a channel, sets `expected_range`, and returns
     `(good_settings, bad_settings)`.
   - Other stimuli compute it themselves from `calibration.get_sf(...)`
     (see `configure_trf` in `trf.enaml`, `configure_memr` in `memr.enaml`).
     If a helper is needed for a new stimulus type, generalize
     `check_range` rather than adding a parallel one.
3. **Alternating polarity needs an even number of averages.** Round
   `averages` up to the next even number before queueing half of them at
   each polarity. See `configure_tone_queue` in `abr_io.enaml`.

## 4. Registering in `src/cfts/paradigms/__init__.py`

To make the paradigm available in the CFTS launcher, add a
`ParadigmDescription` in `src/cfts/paradigms/__init__.py` (see the `abr_io`
and `trf` entries). Pick the hardware mixins defined at the top of that file,
e.g.:

- `selectable_starship_mixin`: closed-field starship earprobe, with one of
  its speaker outputs selected (plus its microphone). `dual_starship_mixin`
  uses both outputs (primary and secondary), e.g. for DPOAE primaries.
- `selectable_speaker_mixin`: calibrated free-field speaker.
- `eeg_dec_mixin`: EEG decimated to 25 kHz (`target_fs=25e3`).
- `eeg_mixin`: full-bandwidth EEG (`target_fs=None`).
- `temperature_mixin`: core temperature monitor.
- `microphone_mixin` / `microphone_fft_mixin`: live microphone views.
- `eeg_view_mixin`, `eeg_fft_view_mixin` (and their `_required` variants):
  live EEG views.

## 5. Verification

1. **Unit-test the Python logic.** Keep non-Enaml logic (queue planning,
   processing pipelines, file handling) in a `_util.py` or `_pipeline.py`
   module next to the manifest and test it in `tests/`, as with
   `trf_util.py` (`tests/test_trf_util.py`), `bic_util.py`,
   `crosstalk_util.py` and `moc_pipeline.py`.
2. **Launcher integration.** Run `cfts`, then check that the paradigm
   appears, its preferences save and load, and its plots dock correctly.
   Run it on the hardware with a loopback or an ear simulator to check the
   stimulus and timing.

Per the workspace CLAUDE.md, write or update the tests with the change, but
only run them (or the launcher) when the user asks.
