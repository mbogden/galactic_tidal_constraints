# Encounter analysis (`encounter_analysis.py`)

A helper for looking at one encounter from any moment and in any frame. It sits beside `simr`, not in
it: it imports `simr.simulation` only, `tng.py` imports it, and `simr` never does. The
characterization experiments use it first.

```python
from galactic_tidal_constraints import encounter_analysis as ea
from galactic_tidal_constraints.simr import simulation as sim

config = sim.SimulatorConfig()
moca = ea.find_moca(model, config)                  # {"t": -2.914, "distance": 5.42, "speed": 7.45}
at_moca = ea.model_at(model, moca["t"], config)     # the same encounter, with its t = 0 at the moca
R = ea.orbit_frame_rotation(at_moca[:3], at_moca[3:6])
in_orbit_frame = ea.rotate_model(at_moca, R)        # secondary on +x, moving along +y
```

## Terms

| Term | Meaning |
|---|---|
| model | Any 14 inputs for SPAM (`sim.PARAM_NAMES`). A model sets its own clock: t = 0 is the moment its inputs describe |
| pass | One flyby (`sim.find_passes`) |
| moca | The moment of closest approach of a pass; here the most recent one before t = 0 |
| model at time t | The same encounter with the clock moved so that t becomes 0. Same frame, same galaxies, same disks |
| orbit frame | x toward the secondary, z along the orbit's axis (position × velocity), y completing them, taken at one moment |

A model has a clock zero and a frame. The functions change one at a time.

## Functions

| Function | Returns |
|---|---|
| `orbit_frame_rotation(relative_position, relative_velocity)` | `(3, 3)` rotation `R` into the orbit frame at that moment. Rows are the new axes; apply with `vectors @ R.T`. A head-on pair has no orbit plane: `ValueError` |
| `rotate_model(model, rotation)` | The same model in another frame, `(14,)`: position, velocity and both disks' spins turned. `rotation.T` turns it back |
| `spin_direction(phi, theta)` | `(3,)` unit vector along a disk's spin, from SPAM's two disk angles |
| `disk_angles(spin)` | `(phi, theta)` in degrees from a spin direction: the inverse. `tng.disk_angles` is this function |
| `model_at(model, t, config)` | The model at time t, `(14,)`, for t from −30 to 30 |
| `find_moca(model, config)` | `{"t", "distance", "speed"}` of the most recent pass's closest approach. No pass back to t = −30: `ValueError` |

Every function that moves along the orbit takes the `SimulatorConfig`. The path depends on the mass
model, `lnl`, `far_force` and the start, so a moment on it means something only with those settings.

## Frames
- **`rotate_model` keeps the encounter.** The centers of the turned model follow the same path, turned
  (tested to 1e-9), and each disk SPAM lays down has its spin turned the same way.
- **Not particle for particle.** SPAM lays a disk down from its two angles, so the same disk described
  in a turned frame comes out turned about its own spin. Pictures match; particle lists don't.
- **Angles come back in SPAM's ranges:** theta 0 to 180, phi 0 up to 360. A model written with angles
  outside them (some Galaxy Zoo: Mergers models have theta past 180) comes back with the same spins
  and different numbers.
- **A disk whose spin lands exactly on z has no phi;** it is written as 0.

## Clocks
`model_at` changes only the secondary's position and velocity. The disk angles say how each disk is
laid down at the start of a run, so they are the same at every time.

Where the centers come from:

| t | Source |
|---|---|
| before 0 | The path SPAM traces backward from the model (`sim.search_orbit`). The result traces back along that same path, bit for bit, so it has the same earlier history |
| after 0 | A run of the centers from the config's start, forward through the model's own moment and on (`sim.simulate_orbit` with `until`) |

- **t is moved to the nearest step** (0.001 apart).
- **There and back returns the model closely, not exactly.** Without friction, SPAM's forward run
  retraces its backward path to about 1e-13. With friction, a close pass between the two times leaves
  a gap (measured on the two CHAR-1 targets' top Galaxy Zoo: Mergers models, largest difference among
  the 14 inputs):

  | Pass | `lnl` | Gap |
  |---|---|---|
  | wide, distance 9.3 | 0.1 or 0.001 | 1e-13 |
  | close, distance 0.78 | 0.001 | 3e-7 |
  | close, distance 1.36 | 0.1 | 2e-5 |
  | close | 0 | 1e-12 or less |
- **Steps are counted from the model's own row, not from SPAM's clock.** A run starts on a row of the
  backward path, but SPAM labels it with the start time it was asked for, which can sit a part of a
  step off. So the times in `sim.simulate_orbit`'s last column can differ from the model's clock by
  up to a step; `model_at` finds the row that holds the model and counts from there.
- **A full run ends one step past the model's moment** (measured with each kind of start), which is
  why `sim.simulate_particles`' center row is close to the model's position and not equal to it.

`find_moca` reads the backward path, so its time is good to half a step, 0.0005. At that row the
velocity is square to the separation only to within a step's turn.
