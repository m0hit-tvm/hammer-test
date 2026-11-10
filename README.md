# Hammer test: mechanical vibration + DSP interview problem

A complete, self-contained Python solution to an entry-level DSP / mechanical interview problem, written to be read aloud in an interview with the key formulas in comments.

## Setup and run

```bash
pip install -r requirements.txt
python hammer_test_modal_id.py
```

The script prints the results and saves a plot to `plots/modal_id.png`.

## Problem: Modal identification of a mass-spring-damper from a hammer test

### Statement

A machine part behaves as a single-degree-of-freedom system

```
m x'' + c x' + k x = F(t),     m = 2 kg,  k = 8000 N/m,  c = 6 N s/m
```

It is hit with an impact hammer (2 ms half-sine pulse, 50 N peak) and the
acceleration is recorded at `fs = 2000 Hz` with sensor noise.

1. Compute the theoretical natural frequency `f_n`, damping ratio `zeta`
   and damped frequency `f_d`.
2. Simulate the measured acceleration by numerically integrating the ODE and
   adding noise.
3. Estimate `f_n` from the FFT of the ring-down.
4. Estimate `zeta` by (a) logarithmic decrement and (b) half-power bandwidth.
5. Compute the analytical receptance FRF `X/F` and relate its resonant
   amplification to `Q = 1/(2 zeta)`.

### How the program solves it

* Theory: `omega_n = sqrt(k/m)`, `zeta = c / (2 sqrt(k m))`,
  `omega_d = omega_n sqrt(1 - zeta^2)`. Numerically: `f_n = 10.07 Hz`,
  `zeta = 0.0237`.
* The ODE is written as a first-order state `[x, v]` and integrated with
  `solve_ivp` using a small max step so the short hammer pulse is resolved.
  Acceleration is recovered from the equation of motion.
* FFT: the record is zero-padded 8x to interpolate the peak. No window is
  applied because a ring-down decays to zero by itself; a Hann window would
  widen the peak and bias the half-power estimate.
* Log decrement: the signal is smoothed with a zero-phase Butterworth
  low-pass, peaks are found with a minimum spacing of 80 % of the expected
  period, and `ln(peak)` is fitted against peak number by least squares.
  `delta = -slope`, `zeta = delta / sqrt(4 pi^2 + delta^2)`.
* Half-power: `zeta = (f2 - f1) / (2 f_n)` where f1 and f2 are the -3 dB
  points of the FFT peak, found with linear interpolation between bins.
* Both estimates land within about 1-2 % of the true damping ratio.

### Questions an interviewer may ask (and short answers)

1. **What is the natural frequency and why does it matter?** The frequency
   at which the undamped system oscillates freely, `sqrt(k/m)`. Forcing the
   system near it causes resonance: the response is amplified by about
   `Q = 1/(2 zeta)`, which is 21x in this example.
2. **Difference between `f_n` and `f_d`?** Damping lowers the free
   oscillation frequency by `sqrt(1 - zeta^2)`. For light damping (2 %) the
   difference is negligible, which is why the FFT peak is a good `f_n`
   estimate.
3. **Why is a hammer impact a good excitation?** A short pulse has a flat
   spectrum over a wide band, so it excites all modes at once and the
   free-decay response contains the modal information directly.
4. **Why was the record length increased to 6 s?** Frequency resolution is
   `1/T`. The half-power bandwidth is `2 zeta f_n = 0.48 Hz`; a 2 s record
   gives 0.5 Hz bins, too coarse to resolve it. Zero padding interpolates
   the spectrum but does not add resolution; only a longer record does.
5. **When does the half-power method fail?** When damping is high (the
   formula assumes `zeta << 1`), when modes are close together so their
   peaks overlap, or when the record is too short.
6. **Why smooth before picking peaks for the log decrement?** Noise creates
   false local maxima. A zero-phase low-pass removes them without shifting
   the peaks in time, and fitting all peaks instead of using only the first
   and last averages the remaining noise.
7. **Why is `fs = 2000 Hz` more than enough?** The response is at 10 Hz. The
   high rate was chosen to resolve the 2 ms pulse; for the ring-down alone a
   few hundred Hz would be fine. Always keep at least a factor of 2.5 over
   the highest frequency of interest after the anti-alias filter.
8. **How would you convert acceleration to displacement?** Divide the
   spectrum by `-(2 pi f)^2`, or integrate twice in time after high-pass
   filtering to remove drift from DC offset and low-frequency noise.
9. **What is the FRF and how is it measured?** `H(f) = X(f)/F(f)`, the
   ratio of response spectrum to force spectrum. In a test it is estimated
   as `S_xf / S_ff` (the H1 estimator) with averaging, and a coherence
   function close to 1 confirms a good measurement.
