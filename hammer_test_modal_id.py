#!/usr/bin/env python3
"""
Problem 2 (Mechanical + DSP): Identify a mass-spring-damper from a hammer test.

Scenario
--------
A machine component is modelled as a single-degree-of-freedom (SDOF)
mass-spring-damper:

        m * x'' + c * x' + k * x = F(t)

    m = 2.0 kg,   k = 8000 N/m,   c = 6.0 N*s/m

The component is struck with an impact hammer (short half-sine pulse) and its
acceleration is recorded by an accelerometer at fs = 2000 Hz with 10 % (of ring-down amplitude) noise.

Tasks
-----
1. Compute the theoretical natural frequency f_n and damping ratio zeta.
2. Simulate the measured acceleration response by integrating the ODE
   numerically (scipy.integrate.solve_ivp) and adding sensor noise.
3. Estimate f_n from the FFT of the ring-down (zero-padded for resolution).
4. Estimate zeta two ways:
     a) logarithmic decrement from successive peaks of the ring-down,
     b) half-power (-3 dB) bandwidth of the FFT peak.
5. Compute the frequency response function (FRF) |X/F|(f) analytically and
   check resonance amplification Q = 1/(2*zeta).
6. Plot everything to plots/modal_id.png.

Run:  python hammer_test_modal_id.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from scipy.integrate import solve_ivp

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUT_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# 1. Theory
# --------------------------------------------------------------------------
def sdof_parameters(m, k, c):
    """Return (omega_n [rad/s], f_n [Hz], zeta, f_d [Hz])."""
    wn = np.sqrt(k / m)
    zeta = c / (2.0 * np.sqrt(k * m))
    wd = wn * np.sqrt(1.0 - zeta ** 2)        # damped natural frequency
    return wn, wn / (2 * np.pi), zeta, wd / (2 * np.pi)


# --------------------------------------------------------------------------
# 2. Simulation of the hammer test
# --------------------------------------------------------------------------
def hammer_force(t, peak=50.0, width=0.002):
    """Half-sine impulse of duration 'width' seconds starting at t = 0."""
    return np.where(t < width, peak * np.sin(np.pi * t / width), 0.0)


def simulate_impact(m, k, c, fs, duration, noise_pct=0.10, seed=1):
    """Integrate m x'' + c x' + k x = F(t); return t, displacement, acceleration."""
    t = np.arange(0, duration, 1.0 / fs)

    def rhs(tt, y):
        x, v = y
        a = (hammer_force(np.array(tt)) - c * v - k * x) / m
        return [v, float(a)]

    # Use small max_step so the 2 ms pulse is resolved by the integrator.
    sol = solve_ivp(rhs, (0, duration), [0.0, 0.0], t_eval=t,
                    method="RK45", max_step=1e-4, rtol=1e-8, atol=1e-10)
    x, v = sol.y
    acc = (hammer_force(t) - c * v - k * x) / m

    # Noise scaled to the ring-down amplitude (not the much larger hammer
    # spike), so it represents the accelerometer noise floor realistically.
    rng = np.random.default_rng(seed)
    ringdown_amp = np.max(np.abs(acc[t > 0.02]))
    acc_meas = acc + noise_pct * ringdown_amp * rng.standard_normal(t.size)
    return t, x, acc, acc_meas


# --------------------------------------------------------------------------
# 3./4. Identification from the measured signal
# --------------------------------------------------------------------------
def fft_peak(x, fs, zero_pad_factor=8, window=None):
    """
    Return (freqs, magnitude, f_peak). Zero padding interpolates the spectrum.
    No window by default: a ring-down decays to ~0 on its own, and a Hann
    window would artificially widen the peak and bias the half-power method.
    """
    n = x.size
    w = signal.get_window(window, n) if window else np.ones(n)
    nfft = int(2 ** np.ceil(np.log2(n * zero_pad_factor)))
    X = np.abs(np.fft.rfft(x * w, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    i_pk = np.argmax(X[1:]) + 1              # skip DC
    return freqs, X, float(freqs[i_pk])


def log_decrement_zeta(x, fs, f_est, skip_time=0.05, n_peaks=20,
                       min_rel_amp=0.2):
    """
    Logarithmic decrement: delta = (1/N) ln(x_i / x_{i+N}),
    zeta = delta / sqrt(4 pi^2 + delta^2).
    Implemented as a least-squares fit of ln(peak) vs. peak number.

    Noise would create false local maxima, so the signal is first smoothed
    with a zero-phase low-pass (filtfilt, cutoff 3*f_est) and peaks closer
    than 80 % of the expected period are rejected. f_est comes from the FFT.
    Peaks before 'skip_time' are ignored (the hammer pulse itself).
    Also returns the damped frequency estimated from the peak spacing.
    """
    sos = signal.butter(4, 2.0 * f_est, btype="low", fs=fs, output="sos")
    xs = signal.sosfiltfilt(sos, x)
    start = int(skip_time * fs)
    seg = xs[start:]
    idx, _ = signal.find_peaks(seg, distance=int(0.8 * fs / f_est))
    idx = idx[: n_peaks + 1]
    # Stop at the first peak that has decayed into the noise floor, keeping a
    # contiguous run so the peak numbering stays consecutive.
    below = np.flatnonzero(seg[idx] < min_rel_amp * seg[idx[0]])
    if below.size:
        idx = idx[: below[0]]
    if len(idx) < 2:
        raise RuntimeError("Not enough peaks for log decrement.")
    peaks = seg[idx]
    # Least-squares fit of ln(peak) vs. peak number averages out the noise
    # instead of relying on just the first and last peak.
    n = np.arange(len(peaks))
    slope, _ = np.polyfit(n, np.log(peaks), 1)
    delta = -slope
    zeta = delta / np.sqrt(4 * np.pi ** 2 + delta ** 2)
    period, _ = np.polyfit(n, idx / fs, 1)        # fit of peak time vs. number
    return zeta, 1.0 / period, (idx + start, peaks)


def half_power_zeta(freqs, mag, f_peak):
    """
    Half-power bandwidth: zeta ~= (f2 - f1) / (2 f_n), where f1, f2 are the
    frequencies at which |X| drops to |X|max / sqrt(2) (-3 dB). Valid for
    light damping (zeta << 1).
    """
    i_pk = np.argmin(np.abs(freqs - f_peak))
    level = mag[i_pk] / np.sqrt(2.0)
    i1 = i_pk
    while i1 > 0 and mag[i1] > level:
        i1 -= 1
    i2 = i_pk
    while i2 < len(mag) - 1 and mag[i2] > level:
        i2 += 1
    # linear interpolation for sub-bin accuracy
    f1 = np.interp(level, [mag[i1], mag[i1 + 1]], [freqs[i1], freqs[i1 + 1]])
    f2 = np.interp(level, [mag[i2], mag[i2 - 1]], [freqs[i2], freqs[i2 - 1]])
    return (f2 - f1) / (2.0 * f_peak), f1, f2


# --------------------------------------------------------------------------
# 5. Frequency response function
# --------------------------------------------------------------------------
def receptance_frf(f, m, k, c):
    """H(f) = X/F = 1 / (k - m w^2 + j c w)  [m/N]."""
    w = 2 * np.pi * f
    return 1.0 / (k - m * w ** 2 + 1j * c * w)


def main():
    m, k, c = 2.0, 8000.0, 6.0
    fs, duration = 2000.0, 6.0   # long enough for the ring-down to die out

    wn, fn, zeta, fd = sdof_parameters(m, k, c)
    print("Theoretical SDOF parameters")
    print(f"   omega_n = {wn:8.3f} rad/s   f_n = {fn:7.3f} Hz")
    print(f"   zeta    = {zeta:8.5f}         f_d = {fd:7.3f} Hz")
    print(f"   Q = 1/(2 zeta) = {1 / (2 * zeta):.1f},  "
          f"time to decay to 1% ~ {-np.log(0.01) / (zeta * wn):.2f} s")

    t, x, acc, acc_meas = simulate_impact(m, k, c, fs, duration)
    print(f"\nSimulated {duration} s at fs = {fs:.0f} Hz "
          f"(Nyquist {fs / 2:.0f} Hz, {fs / fn:.0f} samples per cycle)")

    # ---- FFT peak
    freqs, mag, f_fft = fft_peak(acc_meas, fs)
    df_raw = fs / acc_meas.size
    print(f"\nFFT estimate: f_n = {f_fft:.3f} Hz "
          f"(raw bin spacing {df_raw:.3f} Hz, zero-padded to "
          f"{freqs[1] - freqs[0]:.4f} Hz)")

    # ---- log decrement
    zeta_ld, f_ld, (pk_idx, pk_val) = log_decrement_zeta(acc_meas, fs, f_fft)
    print(f"Log-decrement estimate: zeta = {zeta_ld:.5f}, f_d = {f_ld:.3f} Hz "
          f"(from {len(pk_idx)} peaks)")

    # ---- half-power
    zeta_hp, f1, f2 = half_power_zeta(freqs, mag, f_fft)
    print(f"Half-power estimate:    zeta = {zeta_hp:.5f} "
          f"(f1 = {f1:.3f} Hz, f2 = {f2:.3f} Hz)")

    print("\nSummary (true vs. estimated)")
    print(f"   f_n  : {fn:.3f} Hz  |  FFT {f_fft:.3f} Hz  |  peaks {f_ld:.3f} Hz")
    print(f"   zeta : {zeta:.5f}    |  log-dec {zeta_ld:.5f}  |  half-power {zeta_hp:.5f}")

    # ---- FRF
    f_frf = np.linspace(0.1, 3 * fn, 2000)
    H = receptance_frf(f_frf, m, k, c)
    static = 1.0 / k
    print(f"\nFRF: static compliance 1/k = {static:.3e} m/N, "
          f"peak |H| = {np.max(np.abs(H)):.3e} m/N "
          f"(amplification {np.max(np.abs(H)) / static:.1f}, Q = {1 / (2 * zeta):.1f})")

    # ---- plots
    fig, ax = plt.subplots(3, 1, figsize=(10, 11))
    ax[0].plot(t, acc_meas, lw=0.6, label="measured acceleration (noisy)")
    ax[0].plot(t, acc, lw=1.0, alpha=0.8, label="true acceleration")
    ax[0].plot(pk_idx / fs, pk_val, "ro", ms=4, label="peaks used for log decrement")
    ax[0].set_xlim(0, 1.5)
    ax[0].set_ylim(-2.5 * np.max(pk_val), 2.5 * np.max(pk_val))  # hide the hammer spike
    ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("accel [m/s^2]")
    ax[0].set_title("Impact ring-down"); ax[0].legend(loc="upper right")

    ax[1].plot(freqs, 20 * np.log10(mag / mag.max() + 1e-12))
    ax[1].axvline(fn, color="k", ls="--", lw=0.8, label=f"true f_n = {fn:.2f} Hz")
    ax[1].axhline(-3, color="r", ls=":", lw=0.8, label="-3 dB (half power)")
    ax[1].set_xlim(fn - 5, fn + 5); ax[1].set_ylim(-40, 2)
    ax[1].set_xlabel("frequency [Hz]"); ax[1].set_ylabel("|A(f)| [dB rel. peak]")
    ax[1].set_title("Zero-padded FFT of the measured response"); ax[1].legend()

    ax[2].semilogy(f_frf, np.abs(H), label="|X/F| receptance")
    ax[2].axhline(static, color="gray", ls="--", lw=0.8, label="static 1/k")
    ax[2].axvline(fn, color="k", ls="--", lw=0.8)
    ax[2].set_xlabel("frequency [Hz]"); ax[2].set_ylabel("|H| [m/N]")
    ax[2].set_title("Analytical frequency response function"); ax[2].legend()
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "modal_id.png")
    fig.savefig(path, dpi=130)
    print(f"\nPlot saved to {path}")


if __name__ == "__main__":
    main()
