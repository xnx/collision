"""Run the BrownianSimulation of brownian.py for a long time, and compare the
motion of the disc with the predictions of the Langevin equation and of
kinetic theory."""

import matplotlib.pyplot as plt
import numpy as np

from brownian import BrownianSimulation


def run(sim, t_max, dt=0.005, sample=4):
    """Advance sim to the time t_max, recording the disc's track and velocity
    every sample steps; return the times, the track and the velocities."""
    n_samples = round(t_max / (dt * sample))
    track, velocity = np.empty((2, n_samples + 1, 2))
    for k in range(n_samples + 1):
        if k:
            for _ in range(sample):
                sim.advance(dt)
        track[k], velocity[k] = sim.track, sim.V
    return np.arange(n_samples + 1) * dt * sample, track, velocity


def msd(track, lags):
    """The mean squared displacement of the track (positions at equal
    intervals) over each of the lags (numbers of intervals), averaged over
    every starting position."""
    return np.array([np.mean(np.sum((track[k:] - track[:-k])**2, axis=1))
                     for k in lags])


def autocorrelation(velocity):
    """The velocity autocorrelation <V(0).V(t)> at every lag, averaged over
    every starting time, calculated with fast Fourier transforms."""
    n = len(velocity)
    f = np.fft.rfft(velocity, 2 * n, axis=0)
    c = np.fft.irfft(f * f.conj(), axis=0)[:n].sum(axis=1)
    return c / np.arange(n, 0, -1)


def langevin_msd(t, D, tau):
    """The mean squared displacement in two dimensions after the time t, for
    a particle with diffusion coefficient D and velocity relaxation time
    tau, according to the Langevin equation."""
    return 4 * D * (t - tau * (1 - np.exp(-t / tau)))


def diffusion_coefficient(track, interval, t_min, t_max, n_segments=10):
    """Estimate the diffusion coefficient from the slope of the mean squared
    displacement, 4D, between the lag times t_min and t_max, in each of
    n_segments parts of the track; return their mean and its standard
    error."""
    lags = np.arange(round(t_min / interval), round(t_max / interval) + 1)
    estimates = [np.polyfit(lags * interval, msd(segment, lags), 1)[0] / 4
                 for segment in np.array_split(track, n_segments)]
    return np.mean(estimates), np.std(estimates, ddof=1) / np.sqrt(n_segments)


if __name__ == "__main__":
    sim = BrownianSimulation(seed=1)
    t, track, velocity = run(sim, t_max=20000)
    interval = t[1] - t[0]
    gamma = sim.drag_coefficient()
    D, tau = sim.kT / gamma, sim.M / gamma
    print(f"Kinetic theory: gamma = {gamma:.2f}, D = kT/gamma = {D:.3e},"
          f" tau = M/gamma = {tau:.3f}")
    energy = sim.M * np.mean(np.sum(velocity**2, axis=1)) / 2
    print(f"Mean kinetic energy of the disc: {energy / sim.kT:.3f} kT")
    C = autocorrelation(velocity)
    initial = np.arange(round(0.5 * tau / interval) + 1)
    slope = np.polyfit(initial * interval, np.log(C[initial] / C[0]), 1)[0]
    print("Initial decay of the velocity autocorrelation:"
          f" tau = {-1 / slope:.3f}")
    D_fit, D_err = diffusion_coefficient(track[::5], 5 * interval, 5 * tau,
                                         20 * tau)
    print(f"Simulation: D = {D_fit:.3e} ± {D_err:.1e}"
          f" ({D_fit / D:.3f} ± {D_err / D:.3f} of kinetic theory)")

    lags = np.unique(np.geomspace(1, len(t) // 100, 60).astype(int))
    lag_t = lags * interval
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5),
                                   layout="constrained")
    ax1.plot(*track[t <= 400].T, lw=0.8)
    ax1.set(aspect="equal", xlabel="$x$", ylabel="$y$")
    ax2.loglog(lag_t, msd(track, lags), "o", ms=3, label="Simulation")
    ax2.loglog(lag_t, langevin_msd(lag_t, D, tau), label="Langevin")
    ax2.loglog(lag_t, 2 * sim.kT / sim.M * lag_t**2, "--", label="$2kTt^2/M$")
    ax2.loglog(lag_t, 4 * D * lag_t, ":", label="$4Dt$")
    ax2.set(xlabel="$t$", ylabel="Mean squared displacement")
    ax2.legend()
    plt.show()
