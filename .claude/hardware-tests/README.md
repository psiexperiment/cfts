# CFTS Hardware Tests

Hardware-in-the-loop (HIL) tests for the Cochlear Function Test Suite (CFTS).

These tests run paradigms through real DAQ hardware (e.g., an RME Fireface UCX II looped back on itself digitally in TotalMix FX or via physical loopback cables), validating:
1. **Pillar 1: Exact ITI & Timing**: Ensuring the Inter-Trial Interval (ITI) is strictly as requested (deterministic PRNG interval sequences matching sample-for-sample with $0$ sample deviation).
2. **Pillar 2: Waveform Shape Fidelity (Independent Mathematical Synthesis)**: Validates that the entire signal generation chain is intact by synthesizing ideal mathematical stimulus templates independently from first principles (pure equations, not internal factories) and asserting fit residuals $\le -60\ \text{dB}$ (analog) / $-\infty$ (digital).
3. **Pillar 3: Opposing Polarity Cancellation & Envelope Stability**: Opposing polarities cancel completely to 0 ($\le -60\ \text{dB}$). Single-polarity averages show no amplitude shrinkage or smearing (proving zero timing jitter without noisy thresholding). First and last waveforms match identically.
4. **Pillar 4: Spectral Purity**: Total Harmonic Distortion ($\text{THD}$) $\le 0.1\%$ ($-60\ \text{dB}$) and individual spurious harmonics $\le -70\ \text{dBFS}$, with no digital clipping or DAC overdrive.
5. **Pillar 5: Accurate Output Level ($\text{dB SPL}$)**: Output level is accurate within **$1\ \text{dB}$** for analog cable loopback with in-situ calibration ($0.00\ \text{dB}$ in pure digital loopback). In-situ calibration curves are validated for physical plausibility before use.
6. **Continuous Stimulus Paradigms (DPOAE)**: Dynamically verifies uninterrupted stimulus generation that continues until online stopping criteria are satisfied.

## Full Specification

For detailed mathematical formulations, first-principles synthesis equations, channel mappings, paradigm-by-paradigm requirements, and acceptance criteria, refer to:
- [HARDWARE_TEST_SPEC.md](HARDWARE_TEST_SPEC.md)

## Running the Tests

Hardware tests require connected hardware and are skipped by default. To run them with an RME Fireface UCX II:

```bash
pytest tests/hardware --fireface
```

To run a specific paradigm test:

```bash
pytest tests/hardware/test_abr.py --fireface
pytest tests/hardware/test_dpoae.py --fireface
pytest tests/hardware/test_efr.py --fireface
pytest tests/hardware/test_bic.py --fireface
pytest tests/hardware/test_crosstalk.py --fireface
pytest tests/hardware/test_moc.py --fireface
pytest tests/hardware/test_memr.py --fireface
```

Test results, plots, waveforms, and reports are saved to:
`tests/hardware/results/<date time>/index.html`
