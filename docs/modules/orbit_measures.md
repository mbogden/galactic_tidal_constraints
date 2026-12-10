# Orbit measures (`orbit_measures.py`)

What happens to the two centers over a whole run, pass by pass: the energy and angular momentum each pass
costs, and whether the pair merges, stays bound or escapes. A helper beside `simr`, like
[`encounter_analysis`](encounter_analysis.md); it imports `simr.simulation` and `encounter_analysis` only.
Orbits only, no particles: about 0.07 s to run an orbit to t = 30 and as long to measure it, so sweeps can
run thousands. Built for the CHAR-1 sweeps of friction and the mass profile.

```python
from galactic_tidal_constraints import orbit_measures as om
from galactic_tidal_constraints.simr import simulation as sim

config = sim.SimulatorConfig(far_force="inverse_square", friction="overlap")
orbit = sim.simulate_orbit(model, config, until=30.0)
result = om.measure(orbit, model, config, apocenters=True)
result["fate"], result["t_merge"], result["passes_to_merge"], result["friction_acted"]
# ("merged", 14.45, 1, True): JSPAM's CLOSE model (archive line 3), ln Λ = 1; it spirals in after its first pass
result["passes"][0]
# {"pass": 1, "t": -5.80, "distance": 1.149, "speed": 1.186, "E_before": 0.067, "E_after": -0.210,
#  "L_before": 1.485, "L_after": 1.142, "dE": -0.278, "dL_fraction": -0.231,
#  "apocenter": {"t": 3.82, "distance": 3.210, "speed": 0.356, "E": -0.210, "L": 1.142}, "a": 2.180, "e": 0.473}

results = om.sweep({"close": model}, {"overlap": config, "wallin": wallin_config}, workers=8)
results[("close", "overlap")]["fate"]               # "merged"

curves = om.track(orbit, model, config)             # one value per row: t, r, speed, v_radial, E, L, ...
```

`far_force` must be `"inverse_square"`: with `"wallin"` the force stops falling at r = 10, so the energy has
no zero and nothing escapes (a ValueError, as in `encounter_analysis.parabolic_speed`).

## Terms

| Term | Meaning |
|---|---|
| orbit | The secondary's center relative to the fixed primary, row by row: x, y, z, vx, vy, vz, t (`sim.simulate_orbit`) |
| E | Energy per unit reduced mass, $v^2/2 + \Phi(r)$. $\Phi$ is the pull between the centers ($m_1 F_1 + m_2 F_2$, `sim.force`) summed from r outward. Constant without friction (to about 3.5e-5 over a run, the force being read row by row); friction only lowers it |
| L | Angular momentum per unit reduced mass, $\lvert \vec r \times \vec v \rvert$ |
| pass | A pericenter: a minimum of the distance. It counts only once the distance has risen from it by more than `MIN_SWING` (0.1%) of its value and more than `MIN_SWING_DISTANCE` (0.001, one table row at the default size). So a near-circular orbit's table-row wiggles (about 1e-5 every few steps) aren't passes, nor is the jitter of a pair that has sunk to the center (r about 1e-5 and less) |
| apocenter | A maximum of the distance between passes, with the same rule |
| a, e | From a pericenter $r_p$ and the next apocenter $r_a$: $a = (r_p + r_a)/2$, $e = (r_a - r_p)/(r_a + r_p)$. SPAM's potential isn't Kepler's, so they describe the orbit's range, not exact Kepler elements. Over the passes they show whether friction shrinks the orbit, rounds it, or both |

## Fates

| Fate | Meaning |
|---|---|
| `merged` | Trapped: inside the merge limit and too slow to climb back out to it, $v < \sqrt{2[\Phi(\text{limit}) - \Phi(r)]}$, which is the same as $E < \Phi(\text{limit})$. Friction only lowers E, so a trapped pair stays trapped, and the orbit is measured only up to then: what a run does once the centers have sunk together (loops, jitter, the integrator's stiffness at the center) doesn't matter. The limit is k × the primary's disk radius (`merge_limit="disk"`, `rout1`; the default, k = 1) or k × its half-mass radius (`"half_mass"`). A pair on a tight orbit wholly inside the limit counts as merged too, even without friction: it's confined there for good |
| `bound` | E < 0 at the run's end, not merged: it returns, or still circles |
| `escaped` | E > 0 after the last pass, moving apart |
| `undecided` | None of these at the run's end: no pass at all, or E > 0 but still approaching |

Beside the fate:
- **`t_merge`:** when it became trapped, the first row with $E < \Phi(\text{limit})$
- **`passes_to_merge`:** the passes before `t_merge`
- **`friction_acted`:** whether E fell by more than `FRICTION_ACTED_TOLERANCE` (3e-4, 10 × the friction-free drift). False for a pass that stays outside friction's reach (Wallin's r = 2, Chandrasekhar's edges, the overlap's sum of the edges), whatever its fate

## The pass cap

`measure`'s `"passes"` is a rough predictor for sweeps, not a full history: the passes before `t_merge` if it
merged, and at most `max_passes` (`MAX_PASSES` = 20) of them; `"truncated"` says whether the cap cut the list.
The fate, `t_merge`, `passes_to_merge` and `friction_acted` don't depend on the cap. `passes` itself lists
every pass of the orbit it's given.

## Earlier passes

A run starts at the config's `start` (by default a little before the most recent close pass). To see earlier passes,
set `start` earlier, as a time such as −30 or, with `start="pass"`, as `start_pass` = 2. They're listed with the rest, each with
its `t`, so `t < 0` picks those before the model's moment. Everything before that moment is SPAM's
reconstruction: the orbit run back from the model with friction reversed. With strong friction the pair
looks less and less bound going back, so earlier passes show what the friction implies about the approach,
not a separate history.

## `track`: the whole orbit

`passes` sees only the extremes. `track` gives curves at every row, so friction's work shows even on a
spiral, which has none:

| Key | What |
|---|---|
| `t`, `r`, `speed` | The run's time, the distance, the speed |
| `v_radial` | The speed along the line between the centers (negative: approaching) |
| `E`, `L` | As in `energy`, `angular_momentum` |
| `dE_dt`, `dlnL_dt` | Their rates, by differences between rows (`np.gradient`); `dlnL_dt` is NaN where L is 0 |
| `drag_fraction` | The drag as a share of the pull between the centers: $(-\dot E / v)$ ÷ the pull. Read from the orbit, so it's the same for every friction mode; NaN at rest |

The rates carry the table rows' small kicks: without friction `dE_dt` reaches about 8e-5 and
`drag_fraction` about 1.4e-4. Where friction acts, `drag_fraction` matches the formula's drag ÷ gravity to
0.1% (median), 1% (95% of rows).

A run ends at t = 30 (`simulate_orbit`'s limit). Very weak friction may not decide anything by then; that
shows as `bound` or `undecided`, with `friction_acted` saying whether friction played a part.

## Functions

| Function | In → out |
|---|---|
| `potential(r, model, config)` | $\Phi(r)$, any shape |
| `energy(orbit, model, config)`, `angular_momentum(orbit)` | One value per row |
| `passes(orbit, model, config, apocenters=False)` | One dict per pass, earliest first (above) |
| `fate(orbit, model, config, merge_limit="disk", k=1.0)` | `{"fate", "t_merge", "passes_to_merge", "friction_acted"}` |
| `measure(orbit, model, config, apocenters=False, merge_limit="disk", k=1.0, max_passes=20)` | `fate`'s dict plus `"passes"` (up to the merge, capped) and `"truncated"` |
| `track(orbit, model, config)` | A dict of arrays, one value per row (above) |
| `sweep(models, configs, workers=1, until=30.0, **measure_args)` | `{(model name, config name): measure(...)}` for every pair. `workers` > 1 runs in separate processes (never threads: the Fortran keeps settings such as the friction mode in global state); on Babbage, the node's cores |
