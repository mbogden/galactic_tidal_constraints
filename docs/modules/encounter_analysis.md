# Encounter analysis (`encounter_analysis.py`)

A helper for looking at one encounter from any moment and in any frame. It sits beside `simr`, not in
it: it imports `simr.simulation` only, `tng.py` imports it, and of `simr` only the Metrics stage does. The
characterization experiments use it first.

```python
from galactic_tidal_constraints import encounter_analysis as ea
from galactic_tidal_constraints.simr import simulation as sim

config = sim.SimulatorConfig()
moca = ea.find_moca(model, config)                  # {"t": -2.914, "distance": 5.42, "speed": 7.45}
at_moca = ea.model_at(model, moca["t"], config)     # the same encounter, with its t = 0 at the moca
R = ea.orbit_frame_rotation(at_moca[:3], at_moca[3:6])
in_orbit_frame = ea.rotate_model(at_moca, R)        # secondary on +x, moving along +y

moca, R, t_moca = ea.to_moca_model(model, config)   # the four lines above, in one call
ea.moca_values(moca)                                # {"moca_distance": 5.42, "moca_speed": 7.45, ..., "tilt1": ...}
back = ea.from_moca_model(moca, R, -t_moca, config) # the model again

speed = ea.parabolic_speed(1.5, 2.0, 2.0, config)   # needs far_force="inverse_square"
ideal = ea.moca_model(1.5, speed, 2.0, 2.0, 0.75, 0.75)   # two flat disks, a parabolic pass
```

## Terms

| Term | Meaning |
|---|---|
| model | Any 14 inputs for SPAM (`sim.PARAM_NAMES`). A model sets its own clock: t = 0 is the moment its inputs describe |
| pass | One flyby (`sim.find_passes`) |
| moca | The moment of closest approach of a pass; here the most recent one before t = 0 |
| model at time t | The same encounter with the clock moved so that t becomes 0. Same frame, same galaxies, same disks |
| orbit frame | x toward the secondary, z along the orbit's axis (position × velocity), y completing them, taken at one moment |
| moca model | The model at its moca, written in the orbit frame there: t = 0 is the moca, the secondary is on +x and moves along +y |
| viewpoint | The rotation from a moca model's frame to the frame a model was given in (the sky's, for a target) |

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
| `to_moca_model(model, config)` | `(moca_model, rotation, t_moca)`: the model's moca model `(14,)`, the `(3, 3)` rotation applied, and the moca's time on the model's clock |
| `from_moca_model(moca_model, rotation, t, config)` | The way back, `(14,)`: the moca model at time t, turned by the rotation's transpose |
| `moca_model(moca_distance, moca_speed, mass1, mass2, rout1, rout2, tilt1=0, turn1=0, tilt2=0, turn2=0)` | A moca model `(14,)` built from its ten numbers, checked |
| `moca_values(moca_model)` | The ten numbers by name (`MOCA_NAMES`), plus `"radial_speed"`. Not a moca model: `ValueError` |
| `viewpoint_rotation(view_tilt, view_longitude, roll)` | `(3, 3)` rotation from a moca model's frame to the seen frame |
| `viewpoint_angles(rotation)` | `(view_tilt, view_longitude, roll)` in degrees: the inverse |
| `parabolic_speed(distance, mass1, mass2, config)` | The speed of a pass that would just escape, a number. Needs `far_force="inverse_square"` |
| `with_lead(model, config, lead_factor=10)` | `(config, info)`: the config with a fixed start one lead before the model's moca, and a dict saying where that is |
| `fit_view(particles, model, size=128, hold=99.6, margin=1.08, shift_left=0.08)` | `(centers, limits)`: the two center pixels for `ImageConfig` so that every moment fits, and the part of the frame shown |
| `rotation_speed(r, mass, config, galaxy=1)` | The speed of a circular orbit at each distance r from one galaxy's center |
| `turning_rate(r, mass, config, galaxy=1)` | Radians per unit time on that orbit: the rotation speed / r |
| `escape_speed(r, mass, config, galaxy=1)` | The speed needed at r to leave the galaxy for good. Always with the 1/r² force past the edge |
| `mass_inside(r, mass, config, galaxy=1)` | The galaxy's mass within r |
| `predictors(moca_model, config)` | Every tidal predictor: a dict for the orbit and one for each disk, all plain numbers |
| `sweep_time(moca_model, config)` | The time the companion takes to turn one radian about the galaxy, around the moca |
| `through_disk(moca_model, config)` | `{"disk1", "disk2"}`: where the companion crosses each disk's plane, and whether that is inside the disk |
| `turns_since_moca(moca_model, time, config)` | `(turns1, turns2)`: a time after the moca, counted in turns of each disk's edge |
| `viewing_angles(moca_model, viewpoint)` | `{"orbit", "disk1", "disk2"}` in degrees, 0 (face-on) to 90 (edge-on): the line of sight against the orbit's axis and each disk's axis |
| `tidal_strength(...)`, `timing_ratio(...)`, `plain_impulse(...)` | The formulas on their own, from plain numbers |
| `THRESHOLDS` | The published values the predictors are read against, with their sources |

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
| after 0 | A run of the centers forward from the model (`sim.simulate_orbit` with `until`). It starts a few steps before the model, whatever the config's start setting, so the result is the model's own path carried on |

- **t is moved to the nearest step** (0.001 apart).
- **There and back returns the model closely, not exactly.** Without friction, SPAM's forward run
  retraces its backward path to about 1e-13. With friction, a close pass between the two times leaves
  a gap (measured on the two CHAR-2 targets' top Galaxy Zoo: Mergers models, largest difference among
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

## The moca model
In the orbit frame at the moca the secondary sits on the x axis and moves along y, so four of a model's
14 inputs are zero and ten are free:

| SPAM input | In a moca model |
|---|---|
| `x, y, z` | moca distance, 0, 0 |
| `vx, vy, vz` | 0 (nearly, for a found one), moca speed, 0 |
| `mass1, mass2, rout1, rout2` | as in any model |
| `theta1, theta2` | each disk's **tilt**: the angle between its spin and the orbit's axis. 0 is flat and turning with the orbit, 180 flat and against it |
| `phi1, phi2` | each disk's **turn**: the direction of the spin's part in the orbit plane, from x toward y |

- **A found moca model keeps a small `vx`** (`moca_values`' `"radial_speed"`). The moca is found on
  SPAM's steps, where the velocity is only nearly square to the separation. Keeping it is what lets
  `from_moca_model` return the model. A built one has exactly 0.
- **Every moca model's t = 0 is its moca,** so one list of snapshot times means the same thing for
  each of them.
- **Running one needs a fixed start.** Its pass is at t = 0, the edge of the simulator's search, so
  `start="pass"` finds no pass there (or finds an earlier one). `with_lead` gives the start.
- **The return trip** (`to_moca_model` then `from_moca_model`) gives the model back to the same gap as
  `model_at`'s there and back: about 1e-13 for a wide pass, 2e-9 for the close CHAR-2 target with
  `lnl` = 0.001. Disk angles come back in SPAM's ranges.

## The viewpoint
Three angles place the viewer relative to the orbit:

| Angle | Meaning |
|---|---|
| view tilt | Between the line of sight and the orbit's axis, 0 to 180. 0 looks down on the orbit, which then turns counter-clockwise; 90 sees it edge-on |
| view longitude | The direction of the line of sight's part in the orbit plane, from x toward y |
| roll | The turn of the picture about the line of sight |

`viewpoint_rotation` turns them into the rotation from the moca frame to the seen frame; its third row
is the line of sight, (sin tilt cos longitude, sin tilt sin longitude, cos tilt). For a model turned
with `to_moca_model`, the viewpoint is the returned rotation's transpose. `from_moca_model` with
`viewpoint_rotation(...).T` gives the same encounter seen from any other side, at any time.

## The parabolic speed
`parabolic_speed` sums SPAM's own pull between the two centers from the given distance outward
(`sim.force`, both galaxies), so it follows the mass model, the sizes and the far force. With `lnl` = 0,
SPAM's orbit keeps exactly this speed at every distance (tested to 1 part in 10,000 out to r = 24).
With friction it holds only where it is set: the pair arrives faster and leaves slower. With Wallin's
far force the pull never falls past r = 10 and nothing escapes, so the function refuses it.

## Running a model: `with_lead`
```python
led, info = ea.with_lead(moca, config)       # config with start = info["start"]
info   # {"t_moca": 0.0, "moca_distance": 1.545, "moca_speed": 2.328, "lead": 3.318, "start": -3.318,
       #  "guard": False, "separation": 5.25, "separation_rout1": 6.80, "separation_rout2": 6.80}
request = {"simulator": {**dataclasses.asdict(led), "n1": 4000, "n2": 4000},
           "snapshots": {"times": [info["start"], 0.0, 2.0]}, ...}
```

- **The lead** is `lead_factor` × `rout1` / moca speed: the time to cover that many disk radii at the
  moca speed. It is the simulator's own rule for `start="pass"`, and on an ordinary model `with_lead`
  gives the same start, to within a step.
- **A moca model's moca is found at t = 0.** A model that is at its closest approach, by the rule
  `sim.find_passes` uses, has its moca now. Otherwise it is the most recent pass.
- **The guard.** Going back from the moca, the start stops at the farthest point since the pass before,
  so a bound pair's earlier flyby stays out of the run. It also stops at the end of the backward trace,
  t = −30. `info["guard"]` says when either moved the start.
- **The same moment for every clock.** A model and its moca model get starts that differ by exactly
  the moca's time, so both runs begin at the same place.
- **The lead uses `rout1` only.** `info["separation_rout1"]` and `"separation_rout2"` give the distance
  at the start in units of each disk's radius, so a short lead for a large secondary can be seen.
- **One start per model.** `simr` gives every model the same simulator entries, so models with
  different leads need separate runs, or one shared start: the earliest of theirs.

## Picturing a run: `fit_view`
`simr` sizes an image by where the secondary is at t = 0, which for a moca model is the moca distance:
a close pass would fill the picture. `fit_view` picks `ImageConfig`'s two center pixels so that every
moment of a run fits instead.

```python
quick, _ = sim.simulate_snapshots(moca, times, replace(led, n1=400, n2=400))   # few particles are enough
centers, limits = ea.fit_view(quick[:, :-1], moca)                             # leave the center row out
image = {"width": 128, "height": 128, **centers}                               # a request's image section
```

- **Nothing is turned.** The model's x stays to the right and its y up, so a moca model is drawn in the
  moca frame: both centers level at the moca, the orbit turning counter-clockwise.
- **The primary is on the middle row,** so the view reaches as far up as down and every model's x axis
  is at the same height. That costs some zoom when the particles spread more to one side.
- **Across,** the view is centered on the particles and then moved so they are drawn `shift_left` of
  the width left of that (8% by default).
- **`hold`** is the percentage of the particles' x and y values the view holds (99.6 by default); the
  farthest tail particles fall outside. `margin` widens the view around them.
- `limits` is `(x_low, x_high, y_low, y_high)`: the image's edges in the model's frame, for drawing
  the same view with another tool.

## One galaxy, at one radius
Four small functions for a single galaxy, the ingredients of the tidal predictors. Each takes distances
of any shape and returns values of the same shape.

```python
config = sim.SimulatorConfig(far_force="inverse_square")
r = np.array([0.5, 1.0, 5.0])
ea.rotation_speed(r, 1.0, config)   # [1.028, 0.923, 0.447]
ea.turning_rate(r, 1.0, config)     # [2.056, 0.923, 0.089]
ea.escape_speed(r, 1.0, config)     # [1.814, 1.393, 0.632]
ea.mass_inside(r, 1.0, config)      # [0.530, 0.853, 1.000]
```

- **They read SPAM's own force** (`sim.force`) and mass table (`sim.mass_profile`), so they follow the
  mass model settings and each galaxy's size (`galaxy=1` uses `r_half1`, `galaxy=2` uses `r_half2`)
  with no special handling. The rotation speed inside the disk is the speed SPAM starts that galaxy's
  disk particles with.
- **The escape speed always takes the force as 1/r² past the galaxy's edge,** whatever the config's
  `far_force`. With `"wallin"` the force stops falling at r = 10, the sum from r outward has no end and
  nothing escapes. Inside r = 10 the two settings agree to 0.08%, so this is the escape speed the
  galaxy would have on its own. The rotation speed does follow `far_force`.
- **Far outside,** the rotation speed is √(M / r), the escape speed √(2M / r) and their ratio √2
  (tested to 1 part in 100,000). Under Wallin's normalization M is about 0.5% short of `mass`.
- **Inside,** the pull is the mass inside over r² to within the table's steps: 2% at r = 0.1, 0.1% at
  the edge.
- **The two escape speeds make the parabolic speed:** `parabolic_speed(d, m1, m2)`² is
  `escape_speed(d, m1, galaxy=1)`² + `escape_speed(d, m2, galaxy=2)`².

## The tidal predictors
What the literature says should decide a disk's tidal features, computed from the two centers' orbit
and SPAM's force law. No particles are run, so one call takes well under a second.

```python
found = ea.predictors(ideal, config)     # a moca model; any other model goes through to_moca_model first
found["orbit"]   # {"moca_distance": 1.545, "moca_speed": 2.328, "mass_ratio": 1.0, "orbit_shape": 1.0,
                 #  "sweep_time": 0.693, "parabolic_speed": 2.328}
found["disk1"]   # {"tilt": 0.0, "turn": 0.0, "P": 0.170, "S": 0.216, "alpha": 1.216, "signed_alpha": 1.216,
                 #  "impulse": 0.586, "impulse_over_rotation": 0.414, "binding_depth": 1.896, "reach": 2.0,
                 #  "rotation_speed": 1.416, "turning_rate": 1.832, "escape_speed": 2.248, "mass_inside": 1.551,
                 #  "felt_mass": 1.359, "speed_match": 0.608, "in_plane_share": 1.0}
found["disk2"]   # the same names, with the primary as the companion
```

Each disk has its own numbers, with the other galaxy as its companion. For a disk of radius R (its
`rout`) in a galaxy of mass M, a companion of mass M_c, moca distance d and moca speed V:

| Name | Formula | Published reading |
|---|---|---|
| `P`, tidal strength | (M_c / M inside R) × (R / d)³ | Tails above about 0.05; looser than `S` |
| `sweep_time` (orbit) | The time the line between the centers takes to turn one radian, centered on the moca | An ingredient of `S` |
| `S`, impulse strength | `P` × `sweep_time` × the turning rate at R | No tails at 0.070 and below, tails at 0.081 and above |
| `alpha`, timing ratio | The turning rate at R × d / V | Strongest response near 1, for a disk turning with the orbit |
| `signed_alpha` | `alpha` for a tilt below 90°, −`alpha` above, 0 at 90° | With the orbit: 2 to 3 times the plain impulse near 1. Against: suppressed |
| `impulse` | 2 M_c R / (d² V), a speed | The limit of a disk that doesn't turn during the pass |
| `impulse_over_rotation` | `impulse` / the rotation speed at R | The kick beside the disk's own motion |
| `orbit_shape` (orbit) | V / the parabolic speed at d | 1 parabolic, above 1 never returns, below 1 bound |
| `binding_depth` | Escape speed / rotation speed at R / 2 | Long tails below about 2.5, none above about 2.8 |
| `reach` | d / R | Below 1 the pass goes through the disk, where `S` isn't trusted |
| `felt_mass` | M_c / M inside R | None of its own. `P` is `felt_mass` / `reach`³ |
| `parabolic_speed` (orbit) | The speed of a pass that would just escape, at d | None of its own. `orbit_shape` is V over it |
| `speed_match` | The rotation speed at R / `parabolic_speed` | None of its own. `alpha` is `reach` × `speed_match` / `orbit_shape` |
| `in_plane_share` | 1 − sin²(tilt) cos²(turn) | The share of the pull that stretches the disk in its own plane; a tilted disk with turn near 0° or 180° loses most of it (CHAR-0) |

- **Two more numbers need more than the moca model,** so they are functions of their own.
  `turns_since_moca` needs a time: a disk's features grow on its own clock, so the time since the moca
  is counted in turns of that disk's edge (time × the turning rate at R / 2π). `viewing_angles` needs
  the viewpoint: it says how nearly face-on the orbit plane and each disk are seen, which decides what
  shows and not what forms.
- **As a `simr` metric:** `pass_predictors` ([metrics.md](metrics.md#the-methods)) gives all of this for any
  model, so a run records it in its catalog. It takes `"inputs": ["sim.model"]` and runs no particles.
- **Through the disk:** `reach` says how close the centers come, not where the companion is against the
  disk. `through_disk` follows the companion from the moca both ways, until the centers next start to
  close, and gives `crossing` (where it crosses the disk's plane, nearest the galaxy, over R), `crosses`,
  `through` (`crossing` below 1), `height` (its height above that plane at the moca, over R) and
  `strength_at_pass` (M_c / M inside d). `crossing` is never below `reach`. With no crossing it is
  `NO_CROSSING`, 1e6, which includes every flat disk. It runs the orbit out to t = 30, so it is apart
  from `predictors`; as a metric, `through_disk`.
- **`THRESHOLDS`** holds the published values as rows of `predictor`, `value`, `below`, `above` and
  `source`. They are guides: the papers used other galaxy models, and every strength threshold was
  measured for a flat disk turning with the orbit.
- **The sweep time is the orbit's, not a disk's:** seen from either galaxy the other turns through the
  same angle. It is read off SPAM's orbit, half a radian each side of the moca. In units of d / V it is
  1.093 for a straight line, 1.044 for a parabola between point masses, and less for a bound pass.
- **`S` is `P` × `alpha` × (`sweep_time` × V / d),** so the two differ by that last factor only: about
  1.04.
- **The signed timing takes the sign only.** A disk tilted 80° counts as fully with the orbit; the tilt
  is beside it for the reader.
- **Everything at the disk's edge** (the turning rate, the rotation speed, the mass inside) is one
  number standing for the whole disk; an inner star turns faster.
- **M_c is the companion's whole mass.** When the pass goes through the companion's own halo that
  overstates its pull; `reach` says how close the pass is.
- **`orbit_shape` and the escape speed take the force as 1/r² past each galaxy's edge,** so
  `predictors` also works with Wallin's far force.
- **`S` for tilted disks is reported as it stands.** No paper measured it off the orbit plane.

## Tour
[`encounter_tour.ipynb`](../../examples/notebooks/encounter_tour.ipynb) rebuilds the encounter figures with this module, `simr` and `image_creator`: the moca frame, the pass diagram, the sweeps over reach, orbit, mass and tilt, the filter maps, and passes through the disk. It is trimmed to run in about 7 minutes. Each section says what to change to expand it and what that costs. The filter maps need the data folder; the rest do not.

## Sources
The formulas and thresholds of the tidal predictors come from these papers; `THRESHOLDS` names the source
of each value.

| Paper | What it gives here |
|---|---|
| Toomre & Toomre 1972, ApJ 178, 623 | Tidal bridges and tails, and the tilt limits for bridges |
| Oh, Kim, Lee & Kim 2008, [doi:10.1086/588184](https://doi.org/10.1086/588184) | `S`, the impulse strength, and its thresholds |
| Oh, Kim & Lee 2015, ApJ 807, 73, [arXiv:1505.04857](https://arxiv.org/abs/1505.04857) | `P`, the tidal strength, and its threshold |
| D'Onghia et al. 2010, ApJ 725, 353, [arXiv:1009.3927](https://arxiv.org/abs/1009.3927) | `alpha`, the timing ratio, and `impulse` |
| Dubinski, Mihos & Hernquist 1999, ApJ 526, 607, [doi:10.1086/308024](https://doi.org/10.1086/308024) | `binding_depth`'s upper limit for tails |
| Springel & White 1999, [arXiv:astro-ph/9807320](https://arxiv.org/abs/astro-ph/9807320) | `binding_depth`'s two thresholds, and that close passes fall off the `S` relation |
| Lynds & Toomre 1976, ApJ 209, 382, [doi:10.1086/154730](https://doi.org/10.1086/154730) | Rings from a companion through a disk near its center, the reason for `through_disk` |
| Appleton & Struck-Marcell 1996, Fund. Cosmic Phys. 16, 111 | A review of ring galaxies, including off-center passes |
