"""Discs of different sizes moving in a box, colliding elastically with its
walls and with each other, animated with Matplotlib."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle


class Particle:
    """A disc at position r, moving with velocity v, whose mass is
    proportional to its area."""

    def __init__(self, r, v, radius):
        self.r = np.array(r, dtype=float)
        self.v = np.array(v, dtype=float)
        self.radius = radius
        # A density of 1/pi, so that the mass is the square of the radius.
        self.mass = radius**2

    def overlaps(self, other):
        """Does this Particle overlap the Particle other?"""
        return np.hypot(*(self.r - other.r)) < self.radius + other.radius

    def advance(self, dt):
        """Move the Particle for the time dt, and reflect it off the walls of
        the box 0 <= x <= 1, 0 <= y <= 1."""
        self.r += self.v * dt
        for k in (0, 1):    # the x and y components
            # Reverse the velocity of a Particle that has reached a wall only
            # if it is moving into the wall; one that is already moving away
            # from it must be left to leave.
            if ((self.r[k] < self.radius and self.v[k] < 0)
                    or (self.r[k] > 1 - self.radius and self.v[k] > 0)):
                self.v[k] = -self.v[k]

    def kinetic_energy(self):
        return 0.5 * self.mass * (self.v @ self.v)


def collide(p1, p2):
    """Change the velocities of the overlapping Particles p1 and p2 in an
    elastic collision, if they are approaching each other; return True if
    they collided."""
    d = p1.r - p2.r
    n = d / np.hypot(*d)    # the unit vector along the line of centres
    approach = (p1.v - p2.v) @ n
    if approach >= 0:
        # Moving apart: they have already collided, at an earlier step.
        return False
    impulse = 2 * p1.mass * p2.mass / (p1.mass + p2.mass) * approach
    p1.v -= impulse / p1.mass * n
    p2.v += impulse / p2.mass * n
    return True


class Simulation:
    """Particles moving in the box 0 <= x <= 1, 0 <= y <= 1."""

    def __init__(self, radii, speeds=(0.2, 0.5), seed=None, max_tries=10000):
        """Place a Particle of each of the radii at a random position at
        which it overlaps none of those already placed, moving in a random
        direction at a speed drawn uniformly from the range speeds."""
        rng = np.random.default_rng(seed)
        self.particles = []
        for radius in radii:
            for _ in range(max_tries):
                p = Particle(rng.uniform(radius, 1 - radius, 2), (0, 0),
                             radius)
                if not any(p.overlaps(q) for q in self.particles):
                    break
            else:
                raise ValueError("no room for a Particle of radius"
                                 f" {radius} after {max_tries} tries")
            speed, phi = rng.uniform(*speeds), rng.uniform(0, 2 * np.pi)
            p.v = speed * np.array((np.cos(phi), np.sin(phi)))
            self.particles.append(p)

    def advance(self, dt):
        """Advance the simulation by the time dt; return the pairs of
        Particles that collided."""
        for p in self.particles:
            p.advance(dt)
        # Test every pair of Particles: n(n - 1)/2 pairs for n Particles.
        return [(p1, p2) for p1, p2 in combinations(self.particles, 2)
                if p1.overlaps(p2) and collide(p1, p2)]

    def kinetic_energy(self):
        return sum(p.kinetic_energy() for p in self.particles)


def animate(sim, dt=0.0025, steps_per_frame=20, frames=2000):
    """A Matplotlib animation of the Simulation sim, with steps_per_frame
    steps of dt between frames, shown in real time."""
    fig, ax = plt.subplots(layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[], yticks=[])
    circles = [ax.add_patch(Circle(p.r, p.radius, fill=False, ec="C0",
                                   lw=1.5)) for p in sim.particles]

    def update(frame):
        for _ in range(steps_per_frame):
            sim.advance(dt)
        for circle, p in zip(circles, sim.particles):
            circle.set_center(p.r.copy())
        return circles

    return FuncAnimation(fig, update, frames=frames,
                         interval=1000 * dt * steps_per_frame, blit=True)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    sim = Simulation(radii=rng.uniform(0.02, 0.05, 50), seed=42)
    energy = sim.kinetic_energy()
    anim = animate(sim)
    # To save the animation instead: anim.save("collision.gif", fps=20)
    plt.show()
    print("Relative change in the kinetic energy:"
          f" {sim.kinetic_energy() / energy - 1:.1e}")
