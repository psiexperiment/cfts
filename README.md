# CFTS

## Introduction

Cochlear Function Test Suite (CFTS) is a peripheral auditory testing framework
built on top of psiexperiment that includes the following experiments:

* Auditory brainstem response (ABR)
  * Conventional ABR
  * Interleaved ABR (https://doi.org/10.1007/s10162-020-00754-3)
* Distortion product otoacoustic emission (DPOAE)
  * Input-output functions (monaural, binaural)
  * DP-grams (monaural)
* Envelope following response (EFR)
  * Sinusoidal amplitude modulation (SAM)
  * Rectangular amplitude modulation (RAM)
* Middle ear muscle reflex (MEMR), also known as the wideband acoustic reflex
  * Keefe (ipsilateral, contralateral)
  * Valero (contralateral)
  * Sweep (contralateral)
* Temporal response function (TRF): continuous speech (or other wav or FLAC
  files) with the EEG recorded throughout, and each trial's onset logged to the
  sample in a BIDS events file. `cfts-trf-playlist <folder>` writes a
  playlist of the folder's sound files to edit (see
  `cfts/paradigms/trf_util.py` for the format). The files must then be
  prepared for the output's sampling rate:
  `psiaudio-prepare-wavs --fs <output fs> playlist.csv`, or add
  `--fs <output fs>` to `cfts-trf-playlist` to do both at once. A continuous
  masker (bandlimited noise for now) can play under the speech for the whole
  run, at a set SNR re. the speech level.

CFTS nominally supports both National Instruments and TDT hardware. Those using National Instruments hardware will have to do some setup work to map the appropriate inputs and outputs as well as ensure that all devices are running off of the same sample clock (to ensure precise timing).

For TDT hardware, only the RZ6 is currently supported; however, the RZ6 is standard so no customization should be needed to run CFTS on top of the RZ6.

## Inspecting stimuli

`cfts-inspect` shows what a paradigm would play with the settings saved for it
(the `.preferences` files the launcher lists), without running the experiment
or needing any hardware: each stimulus (waveform, envelope, spectrum,
spectrogram and, where it has a counterpart of opposite polarity, their sum),
the order they are played in and the intervals between them. The Sequence tab
overlays the outputs you check (e.g., the MOC elicitor and probe) on one time
axis to show their relative timing; check "Scale each output to its peak" to
compare outputs of very different levels.

    cfts-inspect                                # pick paradigm and settings
    cfts-inspect abr_io "Gerbil - 4 kHz conventional"
    cfts-inspect abr_io --list                  # the saved settings
    cfts-inspect abr_io_click "Gerbil - conventional" --check   # summary only

The paradigm is set up with its own plugins on null hardware, up to the point
where it queues its stimuli. Every output has a flat calibration (`--spl`, in
dB SPL at 1 Vrms) in place of the in-ear or speaker calibration, and every
trial is assumed to be accepted. Paradigms that queue their stimuli (ABR, EFR,
BIC, crosstalk, MEMR and the MOC elicitor) can be inspected; the DPOAE
paradigms cannot yet. See `cfts/inspector/session.py` for details.

## Installing

Install your preferred Python distribution. For use with National Instruments hardware:

    pip install cfts[ni]

For use with TDT hardware:

    pip install cfts[tdt]
