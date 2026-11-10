# Hammer test: modal identification of a mass-spring-damper

Estimating the natural frequency and damping ratio of a single-degree-of-
freedom mechanical system from a simulated impact-hammer test, using FFT
peak detection, the logarithmic decrement and the half-power bandwidth
method, and validating the estimates against theory.

**Interactive showcase:** https://m0hit-tvm.github.io/fir-noise-filter/hammer-test/
(plain-language walkthrough with live charts; source in `docs/`).

![Result](plots/modal_id.png)

## Overview

| | |
|---|---|
| Model | `m x'' + c x' + k x = F(t)` with m = 2 kg, k = 8000 N/m, c = 6 N·s/m |
| Theory | f_n = 10.07 Hz, ζ = 0.0237, Q = 1/(2ζ) ≈ 21 |
| Excitation | 2 ms half-sine hammer pulse, 50 N peak |
| Measurement | Acceleration at 2000 Hz with 10 % (of ring-down amplitude) white noise |
| Estimates | f_n from FFT: 10.07 Hz. ζ from log decrement: 0.0235. ζ from half-power: 0.0238 |

All estimates fall within about 1 % of the true values.

## Run it

```bash
pip install -r requirements.txt
python hammer_test_modal_id.py
```

The script prints the theoretical parameters, each estimate with the data it
was derived from, a true-versus-estimated summary and the FRF amplification,
and saves `plots/modal_id.png`.

## Method

1. **Theory.** `ω_n = sqrt(k/m)`, `ζ = c / (2 sqrt(k m))`,
   `ω_d = ω_n sqrt(1 − ζ²)`.
2. **Simulation.** The equation of motion is written as a first-order state
   `[x, v]` and integrated with `solve_ivp` using a small maximum step so the
   2 ms pulse is resolved. Acceleration is recovered from the equation of
   motion and sensor noise is added, scaled to the ring-down amplitude rather
   than the much larger impact spike.
3. **Natural frequency.** The ring-down is zero-padded 8x and its FFT peak is
   located. No window is applied, because a decaying signal is already its
   own window and a Hann window would widen the peak and bias the damping
   estimate.
4. **Damping, logarithmic decrement.** The signal is smoothed with a
   zero-phase Butterworth low-pass, peaks are detected with a minimum spacing
   of 80 % of the expected period, and `ln(peak)` is fitted against peak
   number by least squares over the contiguous run of peaks that sit above
   the noise floor. `δ = −slope`, `ζ = δ / sqrt(4π² + δ²)`.
5. **Damping, half-power bandwidth.** `ζ = (f₂ − f₁) / (2 f_n)` where f₁ and
   f₂ are the −3 dB points of the FFT peak, found by linear interpolation
   between bins.
6. **Frequency response.** The receptance `H(f) = 1 / (k − m ω² + j c ω)` is
   evaluated analytically and its resonant amplification is compared with
   `Q = 1/(2ζ)`.

## Design notes

* **Why an impact test.** A short pulse has a flat spectrum over a wide
  band, so a single hit excites every mode at once and the free-decay
  response carries the modal parameters directly.
* **Natural versus damped frequency.** Damping lowers the free-oscillation
  frequency by `sqrt(1 − ζ²)`. At 2 % damping the difference is below
  0.03 %, so the FFT peak is a valid estimate of f_n.
* **Record length and resolution.** Frequency resolution is `1/T`. The
  half-power bandwidth is `2 ζ f_n ≈ 0.48 Hz`; a 2 s record gives 0.5 Hz
  bins, too coarse to resolve it, so the record is 6 s. Zero padding
  interpolates the spectrum but adds no resolution; only a longer record
  does.
* **Limits of the half-power method.** It assumes light damping (`ζ ≪ 1`),
  well-separated modes and a record long enough for the decay to complete.
* **Robust peak picking.** Noise creates false local maxima. The zero-phase
  pre-filter removes them without shifting peaks in time, the spacing
  constraint is derived from the FFT estimate rather than hard-coded, and a
  least-squares fit over many peaks averages out the remaining noise. The
  run of peaks is cut at the first one that falls below 20 % of the initial
  peak so the fit never includes noise-dominated samples.
* **Sample rate.** 2000 Hz is far above what the 10 Hz response needs; it
  was chosen to resolve the 2 ms pulse. For the ring-down alone a few hundred
  hertz, with an anti-alias filter, would suffice.
* **From acceleration to displacement.** Divide the spectrum by `−(2π f)²`,
  or integrate twice in time after high-pass filtering to remove drift.
* **Measured FRFs in practice.** On real hardware the FRF is estimated as
  `S_xf / S_ff` (the H1 estimator) with averaging over several hits, and a
  coherence function near 1 confirms the measurement quality.

## Companion project

[fir-noise-filter](https://github.com/m0hit-tvm/fir-noise-filter): FIR
low-pass filtering of a noisy sensor signal, and the host of the interactive
showcase page.
