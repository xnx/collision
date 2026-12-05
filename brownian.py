"""Brownian motion: a heavy disc in a two-dimensional ideal gas of light point
molecules, in a periodic box, animated with Matplotlib."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle


class BrownianSimulation:
    """A disc of radius R and mass M among n point molecules of mass m, in
    the box 0 <= x < 1, 0 <= y < 1 with periodic boundaries, at the
    temperature T (kT is in units of energy). The molecules collide
    elastically with the disc but not with each other: they are an ideal
    gas."""

    def __init__(self, n=1000, R=0.05, M=25, m=1, kT=0.04, seed=None):
        rng = np.random.default_rng(seed)
        self.R, self.M, self.m, self.kT = R, M, m, kT
        # The disc's position in the box, and its track: the same position,
        # but not brought back into the box when the disc leaves it.
        self.X = np.array((0.5, 0.5))
        self.track = self.X.copy()
        # The molecules are placed at random outside the disc. Each component
        # of each velocity, the disc's included, is drawn from a normal
        # distribution of variance kT/mass (the Maxwell-Boltzmann
        # distribution).
        self.r = rng.uniform(0, 1, (n, 2))
        while (inside := self.separations()[1] < R).any():
            self.r[inside] = rng.uniform(0, 1, (inside.sum(), 2))
        self.V = rng.normal(0, np.sqrt(kT / M), 2)
        self.v = rng.normal(0, np.sqrt(kT / m), (n, 2))
        # Make the total momentum zero: the periodic box conserves it, and
        # otherwise the whole system, disc included, would drift. Then scale
        # the velocities so that the temperature is exactly T: the n + 1
        # particles have 2n degrees of freedom once the momentum is fixed,
        # each with a mean kinetic energy of kT/2.
        self.v -= (m * self.v.sum(axis=0) + M * self.V) / (n * m)
        energy = (m * np.sum(self.v**2) + M * (self.V @ self.V)) / 2
        scale = np.sqrt(n * kT / energy)
        self.v *= scale
        self.V *= scale

    def separations(self):
        """The vectors from the disc's centre to the nearest periodic image
        of each molecule, and their lengths."""
        d = self.r - self.X
        d -= np.round(d)
        return d, np.hypot(d[:, 0], d[:, 1])

    def advance(self, dt):
        """Advance the simulation by the time dt; return the number of
        collisions."""
        self.r = (self.r + self.v * dt) % 1
        self.X = (self.X + self.V * dt) % 1
        self.track += self.V * dt
        d, dist = self.separations()
        mu = self.m * self.M / (self.m + self.M)    # the reduced mass
        n_collisions = 0
        for i in np.flatnonzero(dist < self.R):
            n = d[i] / dist[i]      # the unit vector from disc to molecule
            approach = (self.v[i] - self.V) @ n
            if approach < 0:
                # An elastic collision, as in "Two-dimensional collisions".
                impulse = 2 * mu * approach
                self.v[i] -= impulse / self.m * n
                self.V += impulse / self.M * n
                n_collisions += 1
        return n_collisions

    def drag_coefficient(self):
        """The drag coefficient of the disc from kinetic theory, to first
        order in its velocity and in m/M."""
        n = len(self.r)     # the number density, since the box has area 1
        return 2 * n * self.R * np.sqrt(2 * np.pi * self.m * self.kT)


def animate(sim, dt=0.005, steps_per_frame=20, frames=1000, trail=400):
    """A Matplotlib animation of the BrownianSimulation sim, with
    steps_per_frame steps of dt between frames and the last trail positions
    of the disc's centre drawn behind it."""
    fig, ax = plt.subplots(layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[], yticks=[])
    molecules, = ax.plot(*sim.r.T, ".", c="0.5", ms=2)
    path, = ax.plot([], [], c="C1", lw=1)
    # The disc and its periodic images, so that it appears on the opposite
    # side of the box as it crosses an edge.
    offsets = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    discs = [ax.add_patch(Circle(sim.X, sim.R, fc="C0")) for _ in offsets]
    centres = [sim.X.copy()]

    def update(frame):
        for _ in range(steps_per_frame):
            sim.advance(dt)
        centres.append(sim.X.copy())
        del centres[:-trail]
        # Break the path where the disc crosses an edge of the box.
        xy = np.array(centres)
        jumps = np.flatnonzero(np.abs(np.diff(xy, axis=0)).max(axis=1) > 0.5)
        path.set_data(*np.insert(xy, jumps + 1, np.nan, axis=0).T)
        molecules.set_data(*sim.r.T)
        for disc, offset in zip(discs, offsets):
            disc.set_center(sim.X + offset)
        return molecules, path, *discs

    return FuncAnimation(fig, update, frames=frames,
                         interval=1000 * dt * steps_per_frame, blit=True)


if __name__ == "__main__":
    sim = BrownianSimulation(seed=1)
    anim = animate(sim)
    # To save the animation instead: anim.save("brownian.gif", fps=10)
    plt.show()
