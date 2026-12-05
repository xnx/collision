# collision

Simulations of discs moving in two dimensions and colliding elastically, described in two posts on scipython.com:

- `collision.py`: discs of different sizes in a box, colliding with its walls and with each other. See [Two-dimensional collisions](https://scipython.com/blog/two-dimensional-collisions/), which derives the velocities after a collision.
- `brownian.py`: the Brownian motion of a heavy disc in an ideal gas of light point molecules, in a box with periodic boundaries. `brownian_msd.py` runs it for a long time and compares the disc's mean squared displacement with the predictions of the Langevin equation and of kinetic theory. See [Brownian motion in two dimensions](https://scipython.com/blog/a-simple-two-dimensional-brownian-motion-animation/).

Each program shows a Matplotlib animation or figure when run:

```bash
python collision.py
python brownian.py
python brownian_msd.py      # takes about a minute
```

They need NumPy and Matplotlib, and were tested with Python 3.15, NumPy 2.5 and Matplotlib 3.11.

<div style="text-align:center">
<img src="collision-img.gif" width="420" height="420" alt="Fifty discs of different sizes bouncing off each other and the walls of a square box"/>
<img src="brownian.gif" width="420" height="420" alt="A heavy disc wandering among a thousand light molecules, leaving a path behind it"/>
</div>
