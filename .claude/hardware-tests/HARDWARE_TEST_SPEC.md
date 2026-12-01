# CFTS Hardware-in-the-Loop (HIL) Test Specification

## 1. Overview and Purpose

The **Cochlear Function Test Suite (CFTS)** is a neurophysiology and psychoacoustic testing framework built on top of `psiexperiment`, `psiaudio`, and `cftscal`. CFTS generates complex auditory stimuli (tone bursts, clicks, chirps, modulated carriers, bandlimited noise) and synchronously records electrophysiological (ABR, EFR, MLR/LLR) and acoustic (DPOAE, MEMR, in-ear calibration) responses via Data Acquisition (DAQ) hardware.

Because experimental auditory protocols depend on microsecond-accurate timing and precise acoustic sound pressure levels ($\text{dB SPL}$), software mockups or virtual stubs cannot validate that:
1. Output sample streams reach the transducers without buffer slips, xruns, or latency compensation errors.
2. The acoustic scaling pipeline accurately converts user-specified $\text{dB SPL}$ targets through transducer calibration curves to DAC voltage.
3. Multi-channel stimuli (e.g., binaural ABR BIC, contralateral MOC, simultaneous MEMR probe/elicitor) maintain sample-accurate inter-channel synchronization.
4. The internal software signal generation chain (from tokens and context parameters down through buffer callbacks) produces the exact mathematical waveform intended by the auditory protocol.

This document serves as the formal specification for **automated agents, developer tools, and test harnesses** to:
- Execute Hardware-in-the-Loop (HIL) unit and integration tests using loopback hardware (specifically the **RME Fireface UCX II** with TotalMix FX digital loopback, or equivalent NI/TDT hardware with direct loopback wiring).
- Review acquired post-run datasets (`psidata` / `cftsdata` stores) to detect acoustic calibration drifts, timing jitter, clipping, or incorrect polarity handling.

---

## 2. Hardware Loopback Architecture (RME Fireface UCX II)

### 2.1 Routing and Manifest Topology
In CFTS hardware tests, the test rig runs against `cftscal.io.dummy_fireface.IOManifest` (or `rig_io.IOManifest`).

```
                    ┌───────────────────────────────────────────────┐
                    │               RME Fireface UCX II             │
                    │                                               │
 [DAC Outputs]      │   TotalMix FX Routing Matrix (Digital / ASIO) │     [ADC Inputs]
starship_A_primary   ──(ch 0)─►───────────────────────────►(ch 0)───────► starship_A_microphone
starship_A_secondary ──(ch 1)─►───────────────────────────►(ch 1)───────► starship_B_microphone
starship_B_primary   ──(ch 2)─►─────────────┬─────────────►(ch 2)───────► eeg
starship_B_secondary ──(ch 3)─►             │             ►(ch 3)───────► cal_microphone
speaker_1            ──(ch 4)─►             │             ►(ch 4)───────► microphone_1
speaker_2            ──(ch 5)─►             │             ►(ch 5)───────► loopback_1
ir_emitter           ──(ch 6)─►             │             ►(ch 6)───────► output_monitor
                                            │             ►(ch 7)───────► temperature
                                            ▼
                           (Binaural summation into EEG:
                            starship_A_pri + starship_B_pri)
```

Channel numbers in `cftscal.io.dummy_fireface` (0-based):
- **Outputs**:
  - `starship_A_primary`: Channel 0
  - `starship_A_secondary`: Channel 1
  - `starship_B_primary`: Channel 2
  - `starship_B_secondary`: Channel 3
  - `speaker_1`: Channel 4
  - `speaker_2`: Channel 5
  - `ir_emitter`: Channel 6
- **Inputs**:
  - `starship_A_microphone`: Channel 0
  - `starship_B_microphone`: Channel 1
  - `eeg`: Channel 2
  - `cal_microphone`: Channel 3
  - `microphone_1`: Channel 4
  - `loopback_1`: Channel 5
  - `output_monitor`: Channel 6
  - `temperature`: Channel 7

---

### 2.2 Calibration and Level Translation Mathematics
Acoustic testing requires translating user-defined levels in $\text{dB SPL}$ to DAC digital output values, and recovering physical levels from ADC input values.

#### 2.2.1 Output Scaling ($\text{dB SPL} \to \text{DAC Voltage}$)
For any acoustic output (speaker, Starship probe), sensitivity $S(f)$ is defined in $\text{dB SPL per } 1\ \text{V}_{\text{rms}}$:
$$\text{Sensitivity } S(f) = 20 \log_{10}\left(\frac{p_{\text{measured}}}{20\ \mu\text{Pa}}\right) - 20 \log_{10}(V_{\text{rms}})$$

When a user requests target level $L$ ($\text{dB SPL}$):
1. **Target RMS Voltage**:
   $$V_{\text{rms}}(f) = 10^{\frac{L - S(f)}{20}}$$
2. **Pure Tone Peak Voltage**:
   $$V_{\text{peak}} = \sqrt{2} \cdot V_{\text{rms}}(f)$$
   In `psiaudio.stim.tone`:
   $$y(t) = \text{polarity} \cdot \sqrt{2} \cdot V_{\text{rms}} \cdot \cos(2\pi f t + \phi)$$
3. **Rectangular Click Voltage**:
   Clicks are DC rectangular pulses of duration $D$. In `psiaudio.stim.ClickFactory`, the scaling factor is evaluated at $0\ \text{Hz}$ (or nominal sensitivity):
   $$V_{\text{click}} = \text{polarity} \cdot 10^{\frac{L - S(0)}{20}}$$
   *(Note: $V_{\text{click}}$ is not multiplied by $\sqrt{2}$; the DC pulse height equals $V_{\text{rms}}$).*

#### 2.2.2 DAQ Digital Full-Scale ($dBFS$) and Routing Gain
- On the Fireface UCX II, digital full-scale ($1.0$ normalized) corresponds to a physical analog clipping level defined by the channel hardware sensitivity (e.g., $+19\ \text{dBu}$ or $+13\ \text{dBu}$).
- In TotalMix digital loopback (fader at $0\ \text{dB}$), the output float value $y[n]$ is routed directly into input buffer $x[n]$ with routing gain $G_{\text{route}}$ (measured via probe noise by `measure_routing`).
- `SoundcardHardwareAIChannel` normalizes input data into Volts using `Input.dBFS`:
  $$\text{Scale Factor } SF_{\text{in}} = 10^{\frac{-dBFS + \text{gain}}{20}}$$
  The soundcard input thread divides raw stream samples by $SF_{\text{in}}$:
  $$x_{\text{recorded}}[n] = \frac{x_{\text{raw}}[n]}{SF_{\text{in}}} = x_{\text{raw}}[n] \cdot 10^{\frac{dBFS}{20}}$$
  Therefore, an unattenuated digital loopback at unity reads back $+19\ \text{dB}$ higher than the written digital amplitude.
- **Reference Gain Equation**:
  $$\text{Expected Loopback Gain } G_{\text{expected}}\ (\text{dB}) = G_{\text{route}}\ (\text{dB}) + dBFS$$

#### 2.2.3 Online Measurement Verification
When CFTS measures levels online (e.g., DPOAE primaries $f_1, f_2$, or microphone PSD):
$$L_{\text{measured}}\ (\text{dB SPL}) = 20 \log_{10}\left(\frac{A_{\text{peak}}}{\sqrt{2}}\right) + S_{\text{mic}}(f) - dBFS - G_{\text{route}}$$
For unity input calibration ($S_{\text{mic}} = 0\ \text{dB re } 1\ \text{V}$):
$$L_{\text{psi\_expected}} = L_{\text{target}} - S_{\text{speaker}} + dBFS + G_{\text{route}}$$

---

## 3. The Five Core Verification Pillars

All hardware loopback tests must validate CFTS paradigms against five fundamental pillars:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                                   The Five Core Verification Pillars                                                    │
└────────────────────────────────────────────────────────────────────┬────────────────────────────────────────────────────────────────────┘
                                                                     │
         ┌─────────────────────────┬─────────────────────────┬───────┴─────────────────┬─────────────────────────┐
         ▼                         ▼                         ▼                         ▼                         ▼
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│ 1. Exact ITI &  │       │ 2. Waveform     │       │ 3. Polarity     │       │ 4. Spectral     │       │ 5. Output Level │
│    Timing       │       │    Shape        │       │    Cancellation │       │    Purity       │       │    Accuracy     │
├─────────────────┤       ├─────────────────┤       ├─────────────────┤       ├─────────────────┤       ├─────────────────┤
│• ITI exactly as │       │• Independent    │       │• Opposing signs │       │• THD ≤ 0.1%     │       │• Within 1 dB    │
│  requested      │       │  mathematical   │       │  cancel to 0    │       │• Harmonics      │       │  in analog cable│
│• Deterministic  │       │  synthesis      │       │• Single polarity│       │  ≤ -70 dBFS     │       │  loopback with  │
│  PRNG sequence  │       │• Validates full │       │  envelope has no│       │• No clipping,   │       │  in-situ cal    │
│• Zero sample    │       │  generation     │       │  shrinkage/fade │       │  DAC saturation,│       │• 0.00 dB in     │
│  cumulative lag │       │  chain          │       │• First & last   │       │  or spurious    │       │  pure digital   │
│• 0 sample drift │       │• Residual ≤-60dB│       │  waveforms match│       │  intermodulation│       │  loopback       │
└─────────────────┘       └─────────────────┘       └─────────────────┘       └─────────────────┘       └─────────────────┘
```

1. **Pillar 1: Trial & Stimulus Timing (Exact ITI & Zero Jitter)**
   - The Inter-Trial Interval (ITI) and Inter-Stimulus Interval (ISI) must be **exactly as requested**.
   - For deterministic repetition rates ($ITI = 1/\text{rate} - \text{duration}$) and pseudo-random jittered schedules, every interval between onsets in the acquired audio stream must match the scheduled sample count down to the exact sample ($0$ sample deviation).
2. **Pillar 2: Waveform Shape Fidelity (Independent Mathematical Synthesis)**
   - The physical waveform shape must be mathematically synthesized **independently from first principles**, rather than relying on the software's internal factories.
   - Validates that the entire stimulus generation chain (tokens, expressions, contexts, queue state machines, buffer slice callbacks, and DAC converters) accurately reproduces the intended theoretical carrier, envelope, rise/fall ramp, and phase.
   - The least-squares residual between the independently synthesized template and the recorded stimulus must remain $\le -60\ \text{dB}$ (analog) or $-\infty$ (digital).
3. **Pillar 3: Opposing Polarity Cancellation & Envelope Stability**
   - Opposing polarities ($+1$ and $-1$) of the waveform must **cancel perfectly to 0** when summed.
   - When averaging trials of the *same* polarity, the envelope must show **no amplitude shrinkage or smearing**, proving zero timing jitter.
   - The first waveform and the last waveform of a condition must match identically.
4. **Pillar 4: Spectral Purity (THD and Harmonics)**
   - The loopback signal must be pure without harmonic distortion, flat-top clipping, or spurious noise.
   - Total Harmonic Distortion ($\text{THD}$) must remain $\le 0.1\%$ ($-60\ \text{dB}$), with all individual spurious harmonics $\le -70\ \text{dBFS}$.
5. **Pillar 5: Accurate Output Level in $\text{dB SPL}$**
   - In an analog cable loopback using in-situ calibration, the delivered output level must be **accurate to within $1\ \text{dB}$** of the requested $\text{dB SPL}$.
   - In pure uncalibrated digital loopback, level reproduction must be mathematically exact ($0.00\ \text{dB}$ error).

---

## 4. Robust Timing & Jitter Identification (Avoiding Noisy Thresholding)

### 4.1 Why Amplitude Thresholding Fails
A common naive testing approach searches for the stimulus start by detecting when the recorded signal crosses an amplitude threshold (e.g., finding the first sample where $|x| > 0.01$). **This strategy is noisy and unreliable in practice**:
- Baseline fluctuations, electrical noise, minor DC offsets, or transducer rise-time cause threshold crossings to jitter back and forth by multiple samples.
- Thresholding can falsely flag non-existent timing jitter or miss the true start of a cosine-squared or linear ramp.

### 4.2 The Triad Method for Sample-Perfect Timing Verification
Instead of thresholding, test agents must verify timing using a clean, non-thresholding strategy based on **epoch extraction at expected sample times**:

```
[Full Recording Stream]
   │
   ├─► Slice at Expected Onset Samples (t0 * fs + Latency)
   │
   ▼
[Extracted Epochs Matrix: Trial x Time]
   │
   ├─► 1. Cross-Polarity Sum (+1 and -1) ──► Must cancel completely to 0 (Residual ≤ -60 dB)
   │
   ├─► 2. Single-Polarity Average (+1 only) ─► Peak amplitude must NOT shrink (No jitter smear)
   │
   └─► 3. First vs. Last Waveform Overlay ──► Trial #1 and Trial #N must match identically
```

1. **Extract Epochs at Expected Start Times**:
   Do not search for onsets. Cut the continuous recording directly at the sample indices where PSI logged that the stimuli should begin:
   $$n_{\text{start}}[k] = \text{round}\left(f_s \cdot t_0[k]\right) + \text{latency\_samples}$$
   Extract a window of length $N_{\text{epoch}} = \text{round}(f_s \cdot \text{duration})$.
2. **Opposing Polarities Cancel to Zero**:
   Average all positive ($+1$) trials and all negative ($-1$) trials separately:
   $$\text{Residual} = \frac{1}{2}\left(\bar{x}_{+} + \bar{x}_{-}\right)$$
   Because the two polarities are $180^\circ$ out of phase, if the stimuli were generated and extracted at the exact sample, they **cancel destructively to zero**:
   $$20 \log_{10}\left(\frac{\|\bar{x}_{+} + \bar{x}_{-}\|}{2\|\bar{x}_{+}\|}\right) \le -60\ \text{dB}$$
   If there were even a 1-sample timing mismatch or jitter between polarities, cancellation fails dramatically at higher frequencies.
3. **Single-Polarity Average: No Amplitude Shrinkage**:
   When averaging trials of the *same* polarity ($\bar{x}_{+}$), examine the peak amplitude of the envelope.
   - If timing is jitter-free, every trial aligns sample-for-sample, so the average peak amplitude equals the peak amplitude of an individual trial:
     $$\max\left(|\bar{x}_{+}|\right) = \max\left(|x_{+, \text{trial 1}}|\right)$$
   - If there is inter-trial timing jitter, averaging misaligned sine waves causes partial destructive phase interference, which **artificially attenuates ("shrinks") the peak amplitude** and smears the envelope. Preserving 100% of the individual trial envelope amplitude proves zero jitter.
4. **First vs. Last Waveform Match**:
   Compare the very first trial ($k=1$) and the very last trial ($k=N$) of a given condition (same frequency, level, and polarity).
   - Compute the difference: $e = x[k=1] - x[k=N]$.
   - The first and last waveforms must overlay identically down to the converter noise floor ($20 \log_{10}(\|e\| / \|x[1]\|) \le -60\ \text{dB}$).
   - Any divergence immediately reveals clock drift between DAQ cards, sample drops, or buffer slippage during the experiment.

---

## 5. Waveform Shape Fidelity via Independent Mathematical Synthesis

### 5.1 Why Independent Synthesis is Mandatory (Avoiding Circular Verification)
A unit test must **never** test the signal generation chain by simply calling the internal software factory that generated the signal (e.g., calling `psiaudio.stim.Cos2EnvelopeFactory` to test `Cos2EnvelopeFactory`). If a mathematical flaw exists in the factory—such as an off-by-one error in sample indexing, a truncated fall ramp, an incorrect normalization constant, or an unhandled phase wrap—both the software pipeline and the test template will contain the identical bug, resulting in a false-positive test pass.

To ensure the **entire signal generation chain is completely intact** (from Enaml token definitions, context parameter resolution, queue slicing, audio callbacks, down to the DAC buffer), the test agent must synthesize the ideal stimulus **independently from first principles** using pure mathematical equations.

### 5.2 First-Principles Synthesis Formulas

#### 5.2.1 Tone Burst with Cosine-Squared ($Cos^2$) Envelope
For carrier frequency $f$, duration $D$, rise time $t_{\text{rise}}$, target level $L$ ($\text{dB SPL}$), sensitivity $S(f)$, and polarity $p \in \{+1, -1\}$:
1. Target peak amplitude:
   $$A_{\text{peak}} = p \cdot \sqrt{2} \cdot 10^{\frac{L - S(f)}{20}}$$
2. Time vector: $t_n = n / f_s$ for $n = 0, 1, \dots, N-1$, where $N = \text{round}(D \cdot f_s)$.
3. Pure carrier sinusoid starting at phase $\phi_0 = 0$:
   $$c[n] = \cos\left(2\pi f t_n\right)$$
4. Cosine-squared window $w[n]$ with $n_{\text{rise}} = \text{round}(t_{\text{rise}} \cdot f_s)$:
   $$w[n] = \begin{cases} 
   \sin^2\left(\frac{\pi}{2} \frac{n}{n_{\text{rise}}}\right) = \frac{1 - \cos\left(\pi \frac{n}{n_{\text{rise}}}\right)}{2} & 0 \le n < n_{\text{rise}} \\
   1.0 & n_{\text{rise}} \le n < N - n_{\text{rise}} \\
   \cos^2\left(\frac{\pi}{2} \frac{n - (N - n_{\text{rise}})}{n_{\text{rise}}}\right) = \frac{1 + \cos\left(\pi \frac{n - (N - n_{\text{rise}})}{n_{\text{rise}}}\right)}{2} & N - n_{\text{rise}} \le n < N
   \end{cases}$$
5. Ideal synthesized tone burst:
   $$x_{\text{ideal}}[n] = A_{\text{peak}} \cdot c[n] \cdot w[n]$$

#### 5.2.2 Rectangular Click
For duration $D$, target level $L$, DC sensitivity $S(0)$, and polarity $p$:
$$x_{\text{click}}[n] = p \cdot 10^{\frac{L - S(0)}{20}} \quad \text{for } 0 \le n < \text{round}(D \cdot f_s)$$

#### 5.2.3 Sinusoidal Amplitude Modulated (SAM) Tone
For carrier $f_c$, modulation rate $f_m$, modulation depth $m$, and sideband calibrations $S(f_c), S(f_c \pm f_m)$:
1. Calculate equalized component amplitudes:
   $$A_c = \sqrt{2} \cdot 10^{\frac{L - S(f_c)}{20}}, \quad A_{sb-} = \frac{m}{2} \sqrt{2} \cdot 10^{\frac{L - S(f_c - f_m)}{20}}, \quad A_{sb+} = \frac{m}{2} \sqrt{2} \cdot 10^{\frac{L - S(f_c + f_m)}{20}}$$
2. Ideal multi-tone carrier:
   $$c_{\text{sam}}[n] = A_c \cos(2\pi f_c t_n) + A_{sb-} \cos(2\pi (f_c - f_m) t_n) + A_{sb+} \cos(2\pi (f_c + f_m) t_n)$$
3. Modulated burst:
   $$x_{\text{sam}}[n] = p \cdot c_{\text{sam}}[n] \cdot w[n]$$

#### 5.2.4 Rectangular Amplitude Modulated (RAM) Tone
Carrier sinusoid multiplied by an independent periodic square wave with duty cycle $\eta \in [0.1, 0.5]$ and transition smoothness factor $\alpha$:
$$x_{\text{ram}}[n] = p \cdot \sqrt{2} \cdot 10^{\frac{L - S(f_c)}{20}} \cdot \cos(2\pi f_c t_n) \cdot \text{sq}\left(2\pi f_m t_n, \eta, \alpha\right)$$

#### 5.2.5 Wideband Linear and Logarithmic Chirp
For sweep from $f_0$ to $f_1$ over duration $D$:
$$\text{Instantaneous Phase } \phi(t) = 2\pi \int_0^t f(\tau) d\tau$$
Linear chirp: $\phi(t) = 2\pi \left(f_0 t + \frac{f_1 - f_0}{2D} t^2\right)$.

---

### 5.3 Least-Squares Residual Energy Verification
Once the ideal template $x_{\text{ideal}}[n]$ is synthesized from first principles, it is fit against the recorded epoch $x_{\text{rec}}[n]$ using least-squares scaling:
$$\alpha = \frac{\sum_{n} x_{\text{rec}}[n] \cdot x_{\text{ideal}}[n]}{\sum_{n} x_{\text{ideal}}[n]^2}$$
The unexplained residual energy ratio is:
$$\text{Residual Energy (dB)} = 10 \log_{10}\left(\frac{\sum_{n} \left(x_{\text{rec}}[n] - \alpha x_{\text{ideal}}[n]\right)^2}{\sum_{n} \left(\alpha x_{\text{ideal}}[n]\right)^2}\right)$$
- **Acceptance Criterion**:
  - Digital Loopback: $\le -120\ \text{dB}$ (limited only by floating-point math).
  - Analog Cable Loopback: $\le -60\ \text{dB}$ (limited only by converter $\text{THD+N}$).
  - Any residual $> -40\ \text{dB}$ indicates an immediate software defect in waveform calculation or buffer boundary stasis.

---

## 6. In-Situ Calibration Validation Requirements

### 6.1 The Danger of Blindly Trusting In-Situ Calibration
Many CFTS experiments (ABR with in-ear calibration, DPOAE, MEMR, MOC, BIC) perform an **in-situ calibration** at the start of the session to measure the acoustic transfer function of the ear canal or coupler.

A test agent must **load and use this in-situ calibration** to determine the expected output levels. However, **the in-situ calibration itself must also be validated for accuracy**. If a bug in the calibration code corrupts the sensitivity curve $S(f)$ (e.g., an inverted sign, bad FFT bin lookup, or incorrect voltage-to-dB conversion), a test that blindly accepts the calibration object will report that the stimulus matches the calibration, while the animal receives an entirely wrong sound pressure level!

### 6.2 Two-Level Validation Protocol for Test Agents
Test agents must validate calibration in two distinct stages:

```
┌────────────────────────────────────────────────────────────────────────┐
│               In-Situ Calibration Two-Level Verification               │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
         ┌──────────────────────────┴──────────────────────────┐
         ▼                                                     ▼
┌─────────────────────────────────┐   ┌─────────────────────────────────┐
│ Level 1: Validate Calibration   │   │ Level 2: Validate Stimulus      │
│          Object Itself          │   │          Output Level           │
├─────────────────────────────────┤   ├─────────────────────────────────┤
│• Physical plausibility bounds   │   │• Synthesize expected waveform   │
│  (90 to 125 dB SPL / Vrms)      │   │  using verified calibration     │
│• Smoothness (no cliff jumps)    │   │• Measured loopback level must   │
│• Calibration SNR ≥ 15 dB        │   │  match target within 1 dB in    │
│• Deviation from coupler ref ≤ 6dB│  │  analog cable loopback          │
└─────────────────────────────────┘   └─────────────────────────────────┘
```

1. **Level 1: Validate the In-Situ Calibration Object Itself**:
   - **Physical Bound Check**: Transducer sensitivity $S(f)$ must fall within realistic physical limits for auditory probes. For Starship transducers, sensitivity must be between $90\ \text{dB SPL / V}_{\text{rms}}$ and $125\ \text{dB SPL / V}_{\text{rms}}$ across $1 - 40\ \text{kHz}$. A sensitivity $< 70\ \text{dB}$ or $> 140\ \text{dB}$ flags a powered-down amplifier, bad preamp gain, or math bug.
   - **Smoothness Check**: The frequency response curve must not contain discontinuous step jumps ($> 15\ \text{dB}$ difference between adjacent 1/6-octave bins) or NaN/Inf values.
   - **Measurement SNR Check**: In the raw calibration recording, verify that the calibration chirp/tones were at least $15\ \text{dB}$ above the background noise floor across the entire passband.
   - **Coupler Reference Comparison**: If a nominal baseline coupler calibration exists for that probe, verify that the in-situ curve does not deviate by more than $\pm 6\ \text{dB}$ across mid-frequencies ($2 - 16\ \text{kHz}$).
2. **Level 2: Validate Stimulus Level Using Verified Calibration**:
   - Synthesize the expected stimulus voltage using the verified in-situ calibration:
     $$V_{\text{target}}[n] = \text{factory}\left(f, L, S_{\text{in-situ}}(f)\right)[n]$$
   - The measured output level in an analog cable loopback must be **accurate to within $1\ \text{dB}$** of the target $\text{dB SPL}$. In pure digital loopback, it must be exact to within $0.00\ \text{dB}$.

---

## 7. Paradigm-Specific Specifications

### 7.1 Auditory Brainstem Response (ABR)

#### 7.1.1 Tone Burst ABR (`abr_io`, `abr_io_freefield`)
- **Signal Definition**: Tone bursts with cosine-squared envelope ($Cos^2$).
  - Durations: $1\ \text{ms} - 10\ \text{ms}$ (standard $5\ \text{ms}$).
  - Rise/fall times: $0.5\ \text{ms}$ ($10\% - 90\%$).
  - Frequencies: $500\ \text{Hz} - 32\ \text{kHz}$.
  - Levels: $10 - 90\ \text{dB SPL}$.
  - Polarity: Alternating ($+1, -1$) or fixed.
- **Queue Orderings**: `sequential`, `interleaved_plateau`, `interleaved_ramp`, `interleaved_random`.
- **Timing & ITI**:
  - Base repetition rates: $20 - 80\ \text{Hz}$.
  - ITI formula: $ITI = 1/\text{rate} - \text{duration}$.
  - Jittered rates: Uniform jitter drawn from `default_rng(seed=987654321)`.
  - Every interval between consecutive onsets must match the PRNG sequence sample-for-sample ($0$ samples error).
- **Polarity & Level**:
  - Sum across alternating polarities cancels to 0 ($\le -60\ \text{dB}$).
  - Single polarity envelope shows no amplitude shrinkage.
  - First and last trials match identically ($\le -60\ \text{dB}$).
  - Output level accurate within $1\ \text{dB}$ of target $\text{dB SPL}$ in analog loopback with verified in-situ calibration.

#### 7.1.2 Click ABR (`abr_io_click`, `abr_io_click_freefield`)
- **Signal Definition**: Rectangular DC pulse.
  - Duration: $100\ \mu\text{s}$ (sample-rounded: $9$ samples at $96\ \text{kHz} = 93.75\ \mu\text{s}$).
  - Polarities: Condensation ($+1$), Rarefaction ($-1$), Alternating.
- **Timing**: ITI compensated by the exact sample-rounded pulse duration.
- **Level**: Evaluated at $S_{\text{in-situ}}(0\ \text{Hz})$ without $\sqrt{2}$ crest factor multiplication; level accurate within $1\ \text{dB}$.

#### 7.1.3 ABR Adaptation (`abr_adaptation`, `abr_adaptation_click`)
- **Signal Definition**: Trains of $N$ pulses separated by intra-train gaps, followed by a long inter-train silence.
- **Verification**:
  - Pulse amplitudes within a train must be identical ($\le 0.02\ \text{dB}$ variance).
  - Zero cumulative intra-train drift ($0$ samples).
  - Train offset to next train onset must match the programmed pause to the exact sample.

---

### 7.2 Distortion Product Otoacoustic Emissions (DPOAE)

#### 7.2.1 Continuous Stimulus Duration & Termination Criteria
**DPOAE does not play a predetermined, fixed number of samples.** Unlike ABR epochs, DPOAE presents primaries $f_1, f_2$ **continuously** until online stopping criteria are satisfied:
1. **Continuous Generation**: Primaries play continuously without gaps, clicks, or dropouts while data is acquired.
2. **Online Averaging & Criteria Check**:
   - Audio is captured in continuous blocks of length `response_window` (e.g., $100\ \text{ms}$ or $250\ \text{ms}$).
   - Every `n_time` blocks are averaged in time, transformed via FFT, and evaluated for:
     - Primary levels: $f_1, f_2$
     - Distortion product level: $2f_1 - f_2$
     - Noise floor ($NF$): calculated from neighboring frequency bins
   - Acceptance Criterion: A block is accepted if $NF < \text{max\_noise\_floor}$ OR $L_{\text{dp}} > NF + \text{min\_snr}$.
   - The paradigm stays on the current $(f_1, f_2, L_1, L_2)$ setting, playing continuously, until $N_{\text{fft}}$ accepted blocks have accumulated.
3. **Accounting for Variable Duration in Testing**:
   - Test agents must read `dpoae_store.csv` to obtain the actual timestamps for each setting: `start = capture[k]` and `end = capture[k+1]`.
   - The test must verify continuous, unbroken pure-tone playback from `start` to `end`.
   - The total duration must equal the total number of blocks needed to meet criteria:
     $$\text{Duration} = \left(N_{\text{accepted\_fft}} \cdot N_{\text{time}} + N_{\text{rejected}}\right) \cdot \text{response\_window}$$
   - In clean loopback (no biological noise), $N_{\text{rejected}} = 0$, so the duration must equal exactly $N_{\text{fft}} \cdot N_{\text{time}} \cdot \text{response\_window}$.
   - When switching settings, the new frequencies must start seamlessly at the logged boundary without buffer stasis or phase discontinuity.

#### 7.2.2 DPOAE Levels and Linearity
- Primary levels $L_1, L_2$ accurate within $1\ \text{dB}$ re in-situ calibration.
- Verify $L_1 - L_2 = 10\ \text{dB}$.
- Tones start at phase $\phi_0 = 0$ (phase lag $\le 0.1\ \text{samples}$).
- **Absence of DP in Loopback**: In an electrical loopback (passive, linear system), no distortion product should exist:
  $$\frac{A(2f_1 - f_2)}{A(f_2)} \le -80\ \text{dBFS}$$

---

### 7.3 Envelope Following Response (EFR)

#### 7.3.1 SAM EFR (`efr_sam_epoch`)
- **Signal**: $s(t) = [1 + m \cos(2\pi f_m t)] \cos(2\pi f_c t)$ with $Cos^2$ ramp.
- **Harmonic Sideband Equalization**: Sidebands at $f_c \pm f_m$ must be independently scaled by $S_{\text{in-situ}}(f_c \pm f_m)$ to prevent transducer frequency response skewing.
- **Sample-Exact Gap Verification**: Silence gaps are drawn from `RandomState(seed=123456789).uniform(isi, isi + isi_jitter)`. Every interval between onsets must equal $N_{\text{token}} + \text{round}(gaps \cdot f_s)$ within $\le 1\ \text{sample}$.
- **Cancellation**: Opposing polarities cancel carrier to zero ($\le -60\ \text{dB}$).

#### 7.3.2 RAM EFR (`efr_ram_epoch`)
- **Signal**: Square-wave modulated tone with duty cycle $\eta \in [0.1, 0.5]$.
- Pulse width: $T_{\text{on}} = \eta / f_m \pm 0.5\ \text{sample}$.
- Peak amplitude during on-phase accurate within $1\ \text{dB}$ of target $\text{dB SPL}$.

---

### 7.4 Middle Ear Muscle Reflex (MEMR / WBR)

- **Paradigms**: `memr_interleaved_*`, `memr_simultaneous_*`, `memr_sweep_click`.
- **Dual Output Routing**: Probe output (Starship nontest) and elicitor output (Starship test) operate simultaneously.
- **Timing & Level Requirements**:
  - Probe pulses (clicks or chirps) must maintain sample-exact repetition rate ($0$ sample drift).
  - Activating the elicitor (noise burst or level sweep) must **not** cause probe timing shifts, buffer renegotiation, or sample drops.
  - Probe amplitude during elicitor-off windows must remain stable within $\pm 0.02\ \text{dB}$.
  - Elicitor level accurate within $1\ \text{dB}$ in analog loopback with in-situ calibration.

---

### 7.5 Medial Olivocochlear Reflex (MOC) (`moc_dpoae`)

- **Protocol**: Continuous primaries $f_1, f_2$ in probe ear; contralateral bandlimited noise elicitor in nontest ear.
- **Trial Structure**: Baseline ($1\ \text{s}$) $\to$ Elicitor ($1 - 3\ \text{s}$) $\to$ Recovery ($1 - 3\ \text{s}$).
- **Reseeded Elicitor Noise**: Each trial reseeds noise via `Seed = Seed_0 + trial_k`.
  - The test agent must regenerate the noise from `Seed_k` and verify it matches the recorded elicitor waveform sample-for-sample ($\le -60\ \text{dB}$ residual).
- **Synthetic DPOAE Suppression Check (`moc_synthetic.enaml`)**:
  - Inject a synthetic $3\ \text{dB}$ suppression during elicitor window.
  - Verify CFTS's `MOCAnalyzer` recovers the suppression within $\pm 0.1\ \text{dB}$.

---

### 7.6 Binaural Interaction Component (ABR BIC)

- **Paradigms**: `abr_bic` (tones), `abr_bic_click` (clicks).
- **Condition Matrix**: Left ($L$), Right ($R$), Binaural ($B$) across $ITD \in [\pm 1000, \pm 500, 125, 0]\ \mu\text{s}$.
- **Linked Queues**: Left and right queues locked sample-for-sample.
- **Zero BIC in Loopback**: In an electrical loopback where both primary outputs sum linearly into the EEG input:
  $$BIC(t) = x_{\text{binaural}}(t) - \left[x_{\text{left}}(t) + x_{\text{right}}(t - ITD)\right] = 0$$
  Verification requirement: $\|BIC\| / \|x_{\text{binaural}}\| \le -60\ \text{dB}$.

---

### 7.7 Binaural Crosstalk (`binaural_crosstalk`)

- High-level log chirp ($90\ \text{dB SPL}$, $4 - 40\ \text{kHz}$) presented alternately to Left and Right ear.
- Interaural attenuation $IA(f) \ge 80\ \text{dB}$ in loopback without crosstalk routing.
- Exactly $N_{\text{averages}}$ chirps per ear with zero extra frames.

---

### 7.8 In-Ear Calibration (IEC) (`inear_speaker_calibration_chirp`)

- Validates the calibration engine itself.
- Plays wideband log chirp ($1 - 40\ \text{kHz}$), computes transfer function, and updates speaker calibration.
- Post-calibration validation tones must achieve target $\text{dB SPL}$ within $\pm 0.5\ \text{dB}$ across $1 - 40\ \text{kHz}$.

---

## 8. Comprehensive Test Specification Matrix

| Paradigm | Stimulus Type | Frequency Range | Target Levels | Repetition / Timing | Latency Tolerance | Level Tolerance (re verified in-situ cal) | Waveform Cancellation / Residual |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`abr_io`** | Tone burst ($Cos^2$) | $2 - 32\ \text{kHz}$ | $20 - 80\ \text{dB SPL}$ | $20 - 80\ \text{Hz}$ ($\pm 2\ \text{ms}$ jitter) | $0 \pm 1\ \text{sample}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | Cancels to $0$ ($\le -60\ \text{dB}$); residual $\le -60\ \text{dB}$ |
| **`abr_io_click`** | Rectangular Pulse | DC ($0\ \text{Hz}$) | $40 - 80\ \text{dB peSPL}$ | $20 - 80\ \text{Hz}$ ($\pm 2\ \text{ms}$ jitter) | $0 \pm 1\ \text{sample}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | Cancels to $0$ ($\le -60\ \text{dB}$); residual $\le -60\ \text{dB}$ |
| **`abr_adaptation`** | Burst / Click Train | $4 - 16\ \text{kHz}$ | $60 - 80\ \text{dB SPL}$ | Trains of $4 - 8$; $1\ \text{s}$ pause | $0 \pm 1\ \text{sample}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | Cancels to $0$ ($\le -60\ \text{dB}$); residual $\le -60\ \text{dB}$ |
| **`mlr_llr_io`** | Tone / Click | $1 - 8\ \text{kHz}$ | $40 - 80\ \text{dB SPL}$ | $5 - 10\ \text{Hz}$; $200\ \text{ms}$ epoch | $0 \pm 1\ \text{sample}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | Cancels to $0$ ($\le -60\ \text{dB}$); residual $\le -60\ \text{dB}$ |
| **`dpoae_io`** | Two Tones ($f_1, f_2$) | $2 - 16\ \text{kHz}$ | $L_1: 40-70, L_2: 30-60$ | Continuous until criteria met | Phase $\le 0.1\ \text{sm}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | $\text{DP} \le -80\ \text{dBFS}$; residual $\le -60\ \text{dB}$ |
| **`dpgram`** | Stepped $f_1, f_2$ | $1 - 32\ \text{kHz}$ | $L_1=65, L_2=55\ \text{dB}$ | Continuous until criteria met | Phase $\le 0.1\ \text{sm}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | $\text{DP} \le -80\ \text{dBFS}$; residual $\le -60\ \text{dB}$ |
| **`dual_dpoae_io`**| 4 Tones (L/R) | $2 - 16\ \text{kHz}$ | Independent L/R | Continuous until criteria met | Phase $\le 0.1\ \text{sm}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | Cross-bleed $\le -80\ \text{dBFS}$ |
| **`efr_sam_epoch`**| SAM Tone | $f_c=8\ \text{k}, f_m=110$ | $60 - 80\ \text{dB SPL}$ | $100\ \text{ms} \pm 20\ \text{ms}$ ISI | $0 \pm 1\ \text{sample}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | Carrier cancels $\le -60\ \text{dB}$; residual $\le -60\ \text{dB}$ |
| **`efr_ram_epoch`**| RAM Tone | $f_c=8\ \text{k}, f_m=110$ | $60 - 80\ \text{dB SPL}$ | $100\ \text{ms} \pm 20\ \text{ms}$ ISI | $0 \pm 1\ \text{sample}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | Carrier cancels $\le -60\ \text{dB}$; residual $\le -60\ \text{dB}$ |
| **`memr_interleaved`**| Click/Chirp + Noise| Noise: $4-32\ \text{kHz}$ | $50 - 85\ \text{dB SPL}$ | Interleaved $ITI$ | Sync $\le 1\ \text{sample}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | Residual $\le -60\ \text{dB}$ |
| **`memr_simultaneous`**| Click/Chirp + Noise| Noise: $4-32\ \text{kHz}$ | $50 - 85\ \text{dB SPL}$ | Continuous probe + gated | Sync $\le 1\ \text{sample}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | Probe stable $\pm 0.02\ \text{dB}$ |
| **`memr_sweep_click`**| Click + Swept Noise| Noise: $4-32\ \text{kHz}$ | $60 \to 85\ \text{dB SPL}$ | Continuous probe + ramp | Sync $\le 1\ \text{sample}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | Continuous ramp slope |
| **`moc_dpoae`** | Primaries + Noise | $f_2=8\ \text{k}, 16\ \text{k}$ | $L_1=60, L_2=50, L_e=75$| Baseline/Elicitor/Recov | Sync $\le 1\ \text{sample}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | Seeded noise fit $\le -60\ \text{dB}$ |
| **`binaural_crosstalk`**| Wideband Chirp | $4 - 40\ \text{kHz}$ | $90\ \text{dB SPL}$ | $20\ \text{Hz}$ rate; $32$ avgs | $0 \pm 1\ \text{sample}$ | Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | Isolation $\ge 80\ \text{dB}$ |
| **`abr_bic`** | Tone / Click | $2 - 8\ \text{kHz}$ | $60 - 80\ \text{dB SPL}$ | $ITD \in [-1\ \text{ms}, +1\ \text{ms}]$| Inter-ear $\le 0.1\ \text{sm}$| Within $1\ \text{dB}$ (analog); $0.00\ \text{dB}$ (dig) | $BIC \le -60\ \text{dB}$ |
| **`inear_speaker_cal`**| Log Chirp | $1 - 40\ \text{kHz}$ | $60 - 80\ \text{dB SPL}$ | Single sweep + validate | $0 \pm 1\ \text{sample}$ | Within $0.5\ \text{dB}$ | Validation $\Delta \le 0.5\ \text{dB}$ |

---

## 9. Implementation Pattern for Test Agents

The following reference implementation shows how an automated test agent executes an ABR loopback test, validates the in-situ calibration, synthesizes the mathematical stimulus independently from first principles, extracts epochs directly without thresholding, checks for zero cross-polarity residual, confirms no envelope shrinkage, verifies first/last trial matching, and enforces the $1\ \text{dB}$ level tolerance:

```python
import numpy as np
import pytest
from runner import (
    find_starship, measure_run_latency, require_paradigm,
    run_paradigm, starship_env, eeg_env
)
from psi.loopback.fit import fit_stimuli, gain_db
from rig import INPUT_DBFS


def synthesize_ideal_tone_burst(fs, freq, level, duration, rise_time, polarity, calibration):
    '''
    Independent first-principles mathematical synthesis of a tone burst.
    Does NOT use internal CFTS / psiaudio factories to ensure the signal
    generation chain itself is independently validated.
    '''
    n = int(round(duration * fs))
    t = np.arange(n) / fs
    
    # 1. Physical level to target peak voltage from calibration
    vrms = 10 ** ((level - calibration.get_sens(freq)) / 20)
    vpeak = np.sqrt(2) * vrms * polarity
    
    # 2. Pure sine carrier starting at phase 0
    carrier = vpeak * np.cos(2 * np.pi * freq * t)
    
    # 3. Independent cosine-squared window
    n_rise = int(round(rise_time * fs))
    window = np.ones(n)
    ramp_up = np.sin(np.pi / 2 * np.arange(n_rise) / n_rise) ** 2
    window[:n_rise] = ramp_up
    window[-n_rise:] = ramp_up[::-1]
    
    return carrier * window


def test_abr_hardware_loopback(routing, results_dir):
    paradigm_name = 'abr_io'
    require_paradigm(paradigm_name)

    # 1. Identify Starship routed to input and measure hardware round-trip delay
    starship = find_starship(routing, 'eeg')
    output = f'starship_{starship}_primary'
    latency = measure_run_latency(output, 'eeg')

    # 2. Configure experiment settings with calibrated latency
    settings = {
        'engine': {'latency_samples': latency},
        'parameters': {
            'target_tone_frequency': 4000,
            'target_tone_level': 70,
            'rate': 40,
            'rate_jitter_ms': 2,
            'averages': 16,
            'ordering': 'sequential',
            'alternate_polarity': True,
        }
    }

    # 3. Run paradigm in subprocess
    path = results_dir / 'test_run' / 'data'
    run = run_paradigm(paradigm_name, path, settings,
                       env={**starship_env(starship), **eeg_env()})
    assert run.completed, run.describe()

    # 4. Load acquired data, trial metadata, and the IN-SITU calibration
    data, md, signal = load_data(path)
    fs = signal.fs
    x = np.asarray(signal[:])[0]

    # --- LEVEL 1: CHECK IN-SITU CALIBRATION FOR ACCURACY ---
    calibration = data.get_calibration(output)
    freqs = np.array([1000, 2000, 4000, 8000, 16000, 32000])
    sens = calibration.get_sens(freqs)
    # Check physical plausibility bounds
    assert np.all(sens >= 90) and np.all(sens <= 125), f"In-situ calibration out of physical bounds: {sens}"
    # Check smoothness across octave steps
    assert np.all(np.abs(np.diff(sens)) < 15), "Discontinuous cliff in calibration sensitivity curve"

    # --- PILLAR 1: VERIFY EXACT ITI & JITTER SEQUENCE ---
    onsets_sample = np.round(md.t0.values * fs).astype(int)
    intervals_sample = np.diff(onsets_sample)

    rng = np.random.default_rng(seed=987654321)
    tone_duration = 5e-3
    rate = 40
    rate_jitter = 2e-3
    min_iti = 1 / rate - tone_duration - rate_jitter
    max_iti = 1 / rate - tone_duration + rate_jitter
    expected_itis = [rng.uniform(min_iti, max_iti) for _ in range(len(md) - 1)]
    expected_intervals = np.round((tone_duration + np.array(expected_itis)) * fs).astype(int)

    timing_error = np.abs(intervals_sample - expected_intervals)
    assert np.max(timing_error) <= 1, f"ITI timing jitter error: {np.max(timing_error)} samples"

    # --- PILLAR 2: EXTRACT EPOCHS DIRECTLY (NO NOISY THRESHOLDING) ---
    epoch_n = int(round(tone_duration * fs))
    pos_epochs = []
    neg_epochs = []

    for row in md.itertuples():
        s0 = int(round(row.t0 * fs)) + latency
        segment = x[s0:s0 + epoch_n]
        if row.target_tone_polarity == 1:
            pos_epochs.append(segment)
        else:
            neg_epochs.append(segment)

    pos_epochs = np.stack(pos_epochs)
    neg_epochs = np.stack(neg_epochs)

    # 1. Opposing polarities cancel to 0
    mean_pos = pos_epochs.mean(axis=0)
    mean_neg = neg_epochs.mean(axis=0)
    cancellation_residual_db = 20 * np.log10(np.std(mean_pos + mean_neg) / np.std(mean_pos))
    assert cancellation_residual_db <= -60.0, f"Polarities failed to cancel: {cancellation_residual_db:.1f} dB"

    # 2. Single-polarity envelope has no amplitude shrinkage (proves zero timing jitter)
    individual_peak = np.max(np.abs(pos_epochs), axis=1).mean()
    averaged_peak = np.max(np.abs(mean_pos))
    amplitude_ratio = averaged_peak / individual_peak
    assert amplitude_ratio >= 0.99, f"Timing jitter detected: envelope amplitude shrunk by {100*(1-amplitude_ratio):.2f}%"

    # 3. First and last waveform match
    first_last_error_db = 20 * np.log10(np.std(pos_epochs[0] - pos_epochs[-1]) / np.std(pos_epochs[0]))
    assert first_last_error_db <= -60.0, f"First and last waveform diverged: {first_last_error_db:.1f} dB"

    # --- PILLAR 3: SPECTRAL PURITY (THD & HARMONICS) ---
    fft_spec = np.abs(np.fft.rfft(mean_pos))
    fft_freqs = np.fft.rfftfreq(epoch_n, 1 / fs)
    fundamental_bin = np.argmin(np.abs(fft_freqs - 4000))
    harmonic_bin = np.argmin(np.abs(fft_freqs - 8000))
    thd = fft_spec[harmonic_bin] / fft_spec[fundamental_bin]
    assert thd <= 0.001, f"Total harmonic distortion too high: {thd * 100:.3f}%"

    # --- PILLAR 4 & 5: WAVEFORM SHAPE FIDELITY & OUTPUT LEVEL ACCURACY ---
    # Synthesize templates independently from first principles
    templates = [
        synthesize_ideal_tone_burst(fs, row.target_tone_frequency, row.target_tone_level,
                                    tone_duration, 0.5e-3, row.target_tone_polarity, calibration)
        for row in md.itertuples()
    ]

    fit = fit_stimuli(x, fs, md.t0.values, templates, latency=latency)
    route_gain_db = routing.get(output, 'eeg').gain_db
    expected_gain_db = route_gain_db + INPUT_DBFS

    # Waveform Shape Fidelity: Unexplained residual energy <= -60 dB (analog)
    assert np.nanmax(fit.epochs.residual_db) <= -60.0, f"Waveform residual failed: {np.nanmax(fit.epochs.residual_db):.1f} dB"

    # Output Level Accuracy: In analog loopback with in-situ cal, error must be <= 1.0 dB
    level_errors = gain_db(fit.epochs.gain.values) - expected_gain_db
    assert np.nanmax(np.abs(level_errors)) <= 1.0, f"Delivered level exceeded 1 dB tolerance: {np.nanmax(np.abs(level_errors)):.2f} dB"
```

---

## 10. Troubleshooting and Failure Mode Diagnosis

| Observed Symptom | Primary Suspect | Remediation / Verification Action |
| :--- | :--- | :--- |
| **Waveform residual fails ($> -60\ \text{dB}$)** | Discontinuity, truncation, or internal factory formula error | Compare factory output directly against first-principles numpy synthesis; check buffer boundaries. |
| **Level error is between $1.0\ \text{dB}$ and $3.0\ \text{dB}$** | Transducer coupler placement shift or in-situ calibration drift | Check Level 1 calibration plausibility; re-run in-situ calibration. |
| **Level is off by exactly $+19\ \text{dB}$ or $-19\ \text{dB}$** | Missing `INPUT_DBFS` correction in loopback gain formula | Check `SoundcardHardwareAIChannel.dBFS` in manifest and ensure analysis adds `INPUT_DBFS`. |
| **Level is off by $+3.01\ \text{dB}$ or $-3.01\ \text{dB}$** | Crest factor confusion ($\sqrt{2}$ peak vs RMS) | Verify whether stimulus factory computes RMS or peak amplitude. Tones require $\sqrt{2}$; clicks do not. |
| **Polarity residual fails ($> -60\ \text{dB}$)** | Phase offset, DC baseline shift, or timing jitter between polarities | Ensure hardware latency is compensated; check for ground loops or DC offset drift. |
| **Single-polarity average shows amplitude shrinkage** | Inter-trial timing jitter | Inspect buffer alignment; ensure DAQ channels share identical sample clock. |
| **First and last waveforms do not match** | Clock drift or buffer slippage across time | Check for soundcard xruns (`_logged_status_counts`); verify Word Clock synchronization. |
| **DPOAE terminates prematurely or hangs** | Stopping criteria not properly parameterized | Verify `max_dpoae_noise_floor` and `min_snr`; check that continuous duration matches $N_{\text{fft}}$ blocks. |
| **Distortion product present in passive loopback** | Analog input pre-amp saturation or mixer overdrive | Attenuate TotalMix loopback fader or reduce stimulus level below $+10\ \text{dBu}$. |

---

## 11. Summary for Future Agents

When developing tests or reviewing acquired datasets in CFTS:
1. **Independently synthesize the ideal stimulus from first principles**: Do not rely on internal software factories. Comparing the loopback recording to pure mathematical waveforms confirms that the entire signal generation chain is intact.
2. **Never use noisy thresholding** to find onsets. Extract epochs directly at scheduled timestamps and verify sample-accurate timing through **opposing polarity cancellation to 0** and **absence of single-polarity amplitude shrinkage**.
3. **Always validate the in-situ calibration object first** for physical plausibility before using it to calculate stimulus expectations.
4. **Enforce the $1\ \text{dB}$ level accuracy tolerance** for analog cable loopback with in-situ calibration ($0.00\ \text{dB}$ for pure digital loopback).
5. **Account for DPOAE's dynamic continuous duration**, which runs without interruption until online stopping criteria are met.
