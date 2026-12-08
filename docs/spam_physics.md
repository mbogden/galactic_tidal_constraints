# SPAM physics notes

What SPAM's parameters and options actually do, worked out by reading the Fortran in
[JSPAM](https://github.com/mbogden/JSPAM) (`fortran/`, branch `simr-branch`) and checked by running it.

**Verified against JSPAM commit
[`9b11eae`](https://github.com/mbogden/JSPAM/tree/9b11eae44be38204510ed6af4d5111b3f564446f)**
(2026-11-17). If `pyproject.toml` pins a different commit, parts of this page may be out of date.
`far_force`, `r_half1` and `r_half2` were added in
[`4c99688`](https://github.com/mbogden/JSPAM/tree/4c99688680d7be53e29493db25e1a706925630dd) (2026-11-30),
which leaves everything else on this page as it was: with those three at their defaults, SPAM's
output is the same bit for bit.
`run_snapshots` (one run returned at several moments) was added in
[`b64f734`](https://github.com/mbogden/JSPAM/tree/b64f73444ebe5f0b78c526c6c1f05a7cd17b6b01) (2026-12-02); it changes no existing run.
`disk_power` (the disk particles' surface density as 1/r^`disk_power`) was added in
[`3856a78`](https://github.com/mbogden/JSPAM/tree/3856a788c7a7f9de710fa672be7ada20412ef7b6) (2026-12-03),
the commit `pyproject.toml` pins; at its default, 1, every run is the same bit for bit.
Routine names are given so they can be found again; line numbers drift, so only a few hard-coded
constants link to their lines at that commit. The fork's edits to Wallin's Fortran are listed in its
README, [Changes from the original](https://github.com/mbogden/JSPAM/tree/simr-branch#changes-from-the-original).

## What SPAM is
A restricted three-body code. The two galaxy centers are the only bodies with mass. Disk particles are
massless tracers that feel both centers but nothing else. It works in a frame centered on galaxy 1
(the primary), with G = 1, and integrates with RK4 at a fixed step of 0.001.

A run starts from the 22 parameters, which describe the pair **now**, as observed. SPAM integrates the
two centers backward to a start time before the encounter, places the disks there, then runs
everything forward to about now.

### Units
| Quantity | SPAM unit | Source |
|---|---|---|
| Length | 15 kpc | `parameters_module.f90` |
| Mass | 10¹¹ M☉ | `parameters_module.f90` |
| Time | ≈ 87 Myr | `parameters_module.f90` |

The Newtonian potentials are scale-free, so these only matter when comparing with real galaxies (and
for MOND, below). The mass-model tables use an **internal** length unit of 1/10 SPAM unit (1.5 kpc):
`df_index` reads a distance r from row `int(r × rs_internal / 100 × nnn) + 1`, with `rs_internal` = 10,
so internal radius = 10 × r. `r_scale`, `h_bulge` and `h_disk` are in internal units.

## Key facts at a glance
- **We run the `EXTENDED` potential.** Each galaxy is the same tabulated **unit galaxy** (halo, disk,
  bulge), scaled by its mass. [More](#the-extended-potential-what-we-run)
- **Only 14 of the 22 parameters do anything** in it: `epsilon1/2` and the six `rscale` values are
  never read. So a model in `sim` is 14 values, and `sim` appends fixed ones for SPAM.
  [More](#parameters-that-do-nothing)
- **Every galaxy has the same size**, whatever its mass, unless `r_half1` or `r_half2` gives it a
  half-mass radius. `rout` only sets how far out particles are placed. A unit galaxy (a shape) for each
  galaxy is a possible future option. [More](#r_half1-r_half2-each-galaxys-size)
- **Wallin's mass normalization makes the mass-model values change a galaxy's total mass.** `sim` uses
  `"total"` instead, so `mass1` and `mass2` are true totals. [More](#normalization-what-the-unit-galaxy-is-divided-by)
- **`r_scale` doesn't resize the galaxy**: it scales the force outside it by (10 / `r_scale`)², like
  a hidden mass factor. [More](#r_scale-the-halos-core-radius-which-acts-as-a-strength)
- **Dynamical friction only acts inside the primary's edge** (r = 2, unless `r_half1` moves it).
  Wallin's `lnl` = 0.001 makes it nearly nothing; `sim` uses 0.1.
  [More](#lnl-dynamical-friction)
- **The force stops falling at r = 10**, where the tables end, unless `far_force` is
  `"inverse_square"`. [More](#far_force-the-force-past-a-galaxys-edge)
- **Wallin's disk heat drifts** every heated disk toward +x, +y, +z. `sim` centers it.
  [More](#heat1-heat2-heat_mode-random-motion-in-each-disk)
- **Results are reliable up to about the first close pass** and the tails it makes.
  [More](#limits-shared-by-all-potentials)
- **SPAM's start-time search can miss the encounter.** It keeps the closest pass anywhere back to
  t = −30, and silently starts at −5 when its answer is earlier than −12, which can be after the pass.
  `sim` starts before the most recent pass instead (`start="pass"`). [More](#the-start-time)

## The extended potential (what we run)
`potential_type` 1, "NBI" (`diffeq_nbi`). Each galaxy has the same tabulated mass model, scaled by its
mass: a halo (Hernquist's 1993 form, truncated by a Gaussian), a disk (exponential, but spherically
averaged) and a Gaussian bulge, with masses 5.8 : 1 : 0.33 (81 : 14 : 5 %). So **the disk is about 14% of
`mass`**, and `mass` is the galaxy's total including its halo. `init_distribution` (df_module.f90)
builds the tables once per run, and forces are looked up from them.

Rotation speed of a mass-1 galaxy compared with a point mass with ε = 0.3, from the default tables:

| r | mass inside r | v, extended | v, point mass |
|---|---|---|---|
| 0.1 | 0.08 | 0.90 | 1.00 |
| 0.3 | 0.31 | 1.02 | 1.29 |
| 0.5 | 0.53 | 1.03 | 1.21 |
| 1.0 | 0.85 | 0.92 | 0.96 |
| 2.0 | 1.00 | 0.71 | 0.70 |
| 5.0 | 1.00 | 0.45 | 0.45 |

Inside the disk (r ≲ 1) the rotation curve is close to flat. Beyond r ≈ 2 all the mass is inside, and
the extended and point-mass potentials agree.

**Why it's the right default:**
- **A realistic disk:** a flat rotation curve, and mass spread through the galaxy, so a companion that
  passes inside it feels only the mass inside its orbit. Both shape how tails and bridges form.
- **Dynamical friction** (Chandrasekhar's formula): galaxy 1 slows galaxy 2, and galaxy 2's disk moves
  with it. The backward integration flips the friction's sign, so going back to the start time and
  forward again are consistent.
- **It's what Wallin's model strings were run with:** `custom_collision` sets type 1 whenever it's
  given a model string, and the Python version does the same. Galaxy Zoo: Mergers models are meant for
  this potential; in another one, the same parameters give a different collision.
- **About as fast as the point mass:** a table lookup per particle.

**Quirks:**
- **Every galaxy has the same size.** `df_index` takes `rout` but doesn't use it, so a small companion
  has the same mass profile, in length, as the primary.
- **The force stops falling at r = 10.** `df_index` caps at the last table row
  ([df_module.f90](https://github.com/mbogden/JSPAM/blob/9b11eae44be38204510ed6af4d5111b3f564446f/fortran/df_module.f90#L531-L533)), so beyond 10 SPAM units
  the pull is constant (M/100) instead of falling as 1/r². Inside r = 10, the force matches plain
  gravity from the enclosed mass to within 0.2%, except inside r = 0.05, where it's deliberately
  smoothed. A run starts before the last close pass, when the galaxies are far apart, so this reaches
  more models than those that are wide now: of the 100 top-ranked Galaxy Zoo: Mergers models of each
  of the 62 targets, 29% go past r = 10 during their run (measured 2026-11-30). The fix is
  [`far_force`](#far_force-the-force-past-a-galaxys-edge).
- **The halo, disk and bulge end at r = 2** (2 halo core radii): past it, the enclosed mass is constant
  and the density is 0.
- **The disk is spherical in the potential,** and forces come from the nearest table row with no
  interpolation. Rows are 0.001 apart, so this is fine.

## The start time
A run starts from the pair **now** (t = 0) and has to begin before their encounter, so the disks are
undisturbed when it happens. `sim.get_timing` reports the start, `sim.simulate_orbit` returns the
secondary's path from it, and `sim.search_orbit` and `sim.find_passes` show the path back to −30 and
every close pass on it. One time unit is about 87 Myr. How `sim` chooses the start is under
[`start`, `start_pass`](#start-start_pass-no_pass-when-the-run-starts); this section is SPAM's own way.

**Code:** `getTStart` (setup_module.f90), called from `create_collision` (init_module.f90):
1. Runs only the two centers **backward** from now in steps of 0.001, out to t = −30 (the window), and
   keeps the point where they were closest, over the whole window.
2. Picks a start: for a bound orbit, near the last apocenter it found (if any); otherwise the closest
   approach's time minus a **lead** of `10 × rout1 / speed at closest approach`.
3. `create_collision` overrides it: a start earlier than **−12**, or within one step of 0, becomes **−5**
   (reported as `start_fallback`;
   [init_module.f90](https://github.com/mbogden/JSPAM/blob/9b11eae44be38204510ed6af4d5111b3f564446f/fortran/init_module.f90#L161-L168)).

A run then takes `int(−t_start / 0.001) + 2` steps, ending 1 to 2 steps past now. The orbit uses the
same potential, mass model and dynamical friction as the particles, and doesn't depend on them, so
`simulate_orbit`'s last row is exactly where `simulate_particles` leaves the secondary.

**Unperturbed galaxies (`sim.unperturbed_particles`):** the setup only, with `t_start` = 0. Placement steps
the secondary back while `t_start < t`, so at 0 it takes no steps: the disks are built around today's
centers (the secondary exactly at the model's position) and returned before any step. With the same seed
they're the same disks a run starts with. Positions depend only on the 14 parameters and the seed; heat
and the mass model change only the starting velocities.

**Physics:** the lead is meant to give the secondary about 10 disk radii to approach. Measured on the
SDSS model 587722984435351614 (default config): closest approach at t = −2.91, distance 5.4, speed 7.4,
so the lead is 4.0 and the run starts at −6.91.

**Quirks:**
- **The lead is short.** It uses the speed at closest approach, the fastest point of the orbit, so the
  secondary starts nearer than 10 × `rout1` (a candidate for why TNG runs didn't start early enough).
- **The search can pick an older pass, almost at random.** It keeps the closest point in the whole
  window, not the most recent one. With dynamical friction this weak (and none outside r = 2), a bound
  orbit repeats: every pass has the same distance, to rounding. Which one wins comes down to rounding.
  For the SDSS model, the default finds the pass near −3 (another, equally close, is at −27.0), but
  `r_scale` = 9 makes it pick one at −23.4, and `r_scale` = 5 (four equal passes) one at −20.5.
- **The −5 fallback can start after the encounter.** Both of those starts are before −12, so the run
  starts at −5: after the pass the search chose, and too late to show it.
- **The window, the −12 cap, the −5 fallback and the 10 are fixed in the Fortran.** `sim` keeps the
  window and the 10 (`sim.LEAD_FACTOR`) and has no cap or fallback.
- **A run's times are labeled from `t_start`, not from the grid time it starts at.** Placement steps the
  secondary back in steps of 0.001 while `t_start < t`, so it stops on the first grid time at or before
  `t_start` (the `sim.search_orbit` row there, exactly), but `sim.orbit` labels that row `t_start`. Every
  later row keeps the offset, which is under one step (0.001, about 87 kyr): for the SDSS model the run
  starts at the grid time −6.915, labeled −6.914585, and ends truly 1 step past now, labeled 1.4 steps
  past. Too small to matter for any fit; only reading `sim.orbit`'s times as exact to better than 0.001
  would notice it. Unclear whether Wallin meant it.

## The settings we expose (`SimulatorConfig`)
Everything `sim.SimulatorConfig` can change, apart from the parameters. For each, what
it does in the code and what it means physically. `sim` passes each value through `jspam`, which sets it
in the Fortran before every run, so nothing carries over between runs.

`jspam`'s defaults reproduce Wallin's program. `sim`'s defaults are ours: they differ only where a fix
was chosen (`normalization`, `heat_mode`, `start`) or a value changed (`lnl`).

| Setting | `sim` default | Wallin's |
|---|---|---|
| `normalization` | `"total"` | `"wallin"` |
| `r_scale` | 10 | 10 |
| `m_halo`, `m_bulge` | 5.8, 0.3333 | 5.8, 0.3333 |
| `h_disk`, `h_bulge` | 1.0, 0.2 | 1.0, 0.2 |
| `lnl` | 0.1 | 0.001 |
| `far_force` | `"wallin"` | `"wallin"` |
| `r_half1`, `r_half2` | none: the unit galaxy's own | none |
| `heat1`, `heat2` | 0, 0 | 0, 0 |
| `heat_mode` | `"centered"` | `"wallin"` |
| `n1`, `n2` | 1000, 1000 | 1000, 1000 (`basic_run` with a model string; its built-in test collision uses 1000, 500) |
| `start`, `start_pass`, `no_pass` | `"pass"`, 1, −5 | `"wallin"` (SPAM's search) |
| `seed` | 0 | none: random every run |

### The mass model
These shape the unit galaxy, so they change every force in the run.

#### `normalization`: what the unit galaxy is divided by
- **Code:** at the end of `init_distribution`, every table (masses, densities, dispersions, forces) is
  divided by `norm`. `"wallin"`: `norm` = 7.13333, Wallin's sum of the default masses
  (5.8 + 1.0 + 0.3333). `"total"`: `norm` = the table's own total, `mass_total(nmax)`
  ([df_module.f90](https://github.com/mbogden/JSPAM/blob/9b11eae44be38204510ed6af4d5111b3f564446f/fortran/df_module.f90#L449-L451)).
- **Physics:** whether `mass1` and `mass2` are the galaxies' real total masses.
  - `"total"`: always. The unit galaxy has mass 1, and the five shape values only change how the mass
    is distributed.
  - `"wallin"`: only approximately. The true total at the defaults is 7.101 (the halo's tail past r = 2
    is cut off), so the unit galaxy is 0.9955, and changing a mass changes the total. For example,
    `m_halo` 11.6 gives 1.80, so the galaxy pulls 1.8× harder than `mass1` says.

#### `r_scale`: the halo's core radius, which acts as a strength
- **Code:** `rchalo` in `init_distribution`. It sets the halo's profile (core radius `rchalo`, truncated
  by a Gaussian) **and the radius grid of all the tables**: `rad(j) = x × rchalo`, with x from 0.001 to
  2. But `df_index` reads the tables as if the grid were fixed at the default, 10. So row j, which the
  integrator uses at distance r, holds the galaxy at radius r × r_scale / 10. Not to be confused with
  the 22 parameters' `rscale1/2`, which do nothing.
- **Physics:** despite its name, **not a size**. The table's grid and its read position stretch
  together, so the galaxy always ends at r = 2 (30 kpc), whatever `r_scale` is. Inside, the shape
  shifts a little, the other way from what a larger core suggests: the half-mass radius is 0.58 at
  `r_scale` 5, 0.47 at 10 and 0.40 at 20, because `h_disk` and `h_bulge` are in internal units and
  don't stretch with the grid. What it does change is the **strength**: outside the galaxy the force
  is (10 / `r_scale`)² times the mass's, so a·r² for a mass-1 galaxy is 4.000 at `r_scale` 5 and 0.250
  at 20. So it acts almost as a hidden mass factor, while `mass1` and `mass2` still report the
  unscaled mass (measured 2026-11-30 from `jspam.mass_profile`, `"total"` normalization).

#### `m_halo`: halo mass
- **Code:** `mhalo` multiplies the halo's profile (normalized to 1 over all space) in
  `init_distribution`. Only the part inside the table (r < 2) counts: 5.768 of the default 5.8.
- **Physics:** how much of the galaxy is dark matter, half of it inside about 8 kpc by default. With
  `"total"` it changes the halo's share (81% by default); with `"wallin"` it also adds to the galaxy's
  total mass.

#### `h_disk`: the disk in the potential
- **Code:** a density `exp(−r / h_disk) / (8π h_disk²)` in internal units, spherically averaged (added to
  the other components as a sphere, not a flat disk). It isn't rescaled, and its mass works out to
  exactly `h_disk`. So `h_disk` sets the disk's mass as well as its size.
- **Physics:** the disk's contribution to the galaxy's gravity: 14% by default, half of it inside about
  4 kpc (2.67 × `h_disk`). **This isn't the particle disk.** Particles are placed by `profile` (1/r, out
  to `rout`) whatever `h_disk` is; `h_disk` only changes the force they feel.

#### `m_bulge`, `h_bulge`: the bulge
- **Code:** a Gaussian density `exp(−r² / h_bulge²)` in internal units, integrated and then rescaled so
  its mass is exactly `m_bulge`.
- **Physics:** a compact central mass: 4.7% of the galaxy by default, half of it inside about 0.3 kpc
  (0.021 SPAM units). It mostly matters for particles and encounters close to the center.

#### `lnl`: dynamical friction
- **Code:** the Coulomb logarithm ln Λ in Chandrasekhar's formula, in `diffeq_nbi` (integrator.f90) and
  `diffq_nbi` (setup_module.f90):
  `a_df = 4π · m2 · lnl · ρ(r) / v² · [erf(X) − 2X/√π · e^(−X²)]`, with `X = v / σ(r)`, opposite the
  secondary's velocity v. m2 is the secondary's mass: the heavier the moving galaxy, the stronger its
  wake. ρ and σ² come from the primary's tables (`new_rho`, `new_vr2`) at the distance r between the
  centers. It acts on the secondary's center, and its disk particles get the same deceleration, so the
  disk moves with it. The primary isn't slowed.
- **Physics:** a massive body moving through a halo pulls a wake behind it, which drags on it, so orbits
  shrink and galaxies eventually merge. Real values of ln Λ are around 2 to 10. Wallin's 0.001 makes
  friction about 0.1% of gravity near r = 0.25 and about 22% just inside the edge, on a parabolic pass
  ([why](#why-spams-friction-isnt-the-standard-formula)). `sim` uses 0.1,
  100 times stronger: a provisional value, chosen so friction actually affects the orbit, until fits
  to TNG targets set a better default.
- **Quirk:** the density table is 0 past r = 2, so friction only acts while the secondary is inside
  r = 2. For wide encounters `lnl` has no effect at all.

#### Why SPAM's friction isn't the standard formula
`lnl` looks like the Coulomb logarithm in Chandrasekhar's formula, but the term doesn't behave like that
formula, and no single value of ln Λ translates it. Treat `lnl` as a tuning constant with meaning only
inside this code. It is kept as it is (decided 2026-11-12), because its values were calibrated with this
term.

**What the code reduces to.** Inside the primary's edge,

`a_df = 10⁴ / (r_scale · s) · lnl · m2 · F(r) / v² · B(X)`, with `B(X) = erf(X) − 2X/√π · e^(−X²)` and `X
= v / new_vr2_scaled(r)`,

opposite the relative velocity. F(r) is the unit galaxy's pull (`sim.force`) and s is the primary's size
scale. At Wallin's `r_scale` = 10 and s = 1 the first factor is 1000, so at `lnl` = 0.001 the whole
coefficient is 1. Past r = 2s it is exactly 0. This form matches the tables to 1 part in 10⁷, and the
full term predicts the angular momentum lost per step on real orbits (median ratio 1.00000, `"total"`
normalization).

**How it differs from the standard formula:**

- **The density is enclosed mass, not local density.** `new_rho = new_mass / (4π r² dr)`, the mass inside
  r over the volume of one table row's shell. `rho_total`, computed earlier in the same routine, uses the
  shell's own mass; `new_rho` doesn't. At r = 1 it is about 2100 times the true density, and the table's
  row width sets its size. Wallin et al. (2016) describe ρ as a density from concentric shells.
- **The speed is compared with σ², not σ.** `df_sigma` reads `new_vr2`, so X = v / σ²_table where the
  standard form is v / (√2 σ). This follows Wallin et al.'s Eq. 11 and 13, which set X = v/σ and σ =
  v_r², so here the code matches the paper and the paper departs from the standard form. The table is
  also built from the enclosed-mass density and converted with a factor of 100, where a squared speed in
  these units would take 10. At r = 1 the table gives 2.92 against a true σ² of 0.154.
- **The primary's mass doesn't enter.** ρ and σ² come from the unit galaxy, whatever `mass1` is. The drag
  scales with `mass2` alone and only the secondary is slowed, so swapping which galaxy is the primary
  changes the drag.
- **It stops all at once at the edge.** The density table is 0 past r = 2s. The drag is close to its
  largest there: on a parabolic pass (`m1` = 1, `m2` = 0.5) it peaks at r = 1.78 and is still 91% of that
  peak in the last row, then drops to 0 in one row.

**Strength by distance.** Reading from the force table does give the drag a dependence on distance, but
not the standard one. F(r) falls outward across most of the galaxy (about 2.3, 0.85 and 0.28 at r = 0.47,
1 and 1.9). The drag still rises outward at a fixed speed, because B is small until σ²_table falls toward
0 near the edge. At v = 1 the drag is 0.2, 0.34, 1, 4.5 and 11.2 times its value at r = 1, at r = 0.25,
0.5, 1, 1.5 and 1.9. So on that parabolic pass SPAM's drag grows about 15 times from r = 0.25 to r =
1.78, where the standard formula, with any fixed ln Λ, falls about 300 times over the same range and
keeps falling to the edge. The exception is the very center: SPAM's drag rises again inside about r =
0.1, and at high speed (v = 3) that inner rise is its maximum. A constant like `lnl` can set the overall
strength but not this shape.

**The drag itself, against the standard formula:**

| r | Speed v | B, code | SPAM, `lnl` = 0.001 | Standard, ln Λ = 1 |
|---:|---:|---:|---:|---:|
| 0.05 | 3.38 | 0.055 | 0.050 | 6.51 |
| 0.1 | 3.09 | 0.022 | 0.010 | 4.14 |
| 0.25 | 2.67 | 0.022 | 0.006 | 1.39 |
| 0.55 | 2.15 | 0.044 | 0.009 | 0.31 |
| 1 | 1.71 | 0.123 | 0.018 | 0.069 |
| 1.5 | 1.41 | 0.506 | 0.055 | 0.013 |
| 1.78 | 1.30 | 0.988 | **0.092** | 0.004 |
| 1.999 | 1.23 | 1.000 | 0.083 | 0.002 |

*Unit galaxy, `m1` = 1, `m2` = 0.5, on a parabolic pass. ln Λ only rescales the last column, so no value
of either constant makes the two columns match.*

**Why it peaks just inside the edge.** Past the center, B is what makes the drag rise, and B stops rising
once it reaches 1, at r ≈ 1.78 on this pass. From there the drag is proportional to F(r) / v², which
falls slowly outward, so the drag falls about 9% by the last row and then drops to 0. A faster pass
reaches B = 1 sooner, so the peak moves inward: at a fixed speed it is at r = 1.82, 1.71 and 1.59 for v =
1, 1.5 and 2. By v = 3 the inner rise is the largest value.

**The same pass, in more detail:**

| r | Speed v | `new_rho` ÷ true density | B, code | B, standard | Equivalent ln Λ | Drag ÷ gravity |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 3.09 | 102 | 0.022 | 0.999 | 0.002 | 0.08% |
| 0.25 | 2.67 | 202 | 0.022 | 0.999 | 0.004 | 0.10% |
| 0.5 | 2.22 | 566 | 0.039 | 0.999 | 0.02 | 0.26% |
| 1 | 1.71 | 2125 | 0.123 | 1.000 | 0.26 | 1.4% |
| 1.5 | 1.41 | 8475 | 0.508 | 1.000 | 4.3 | 8.5% |
| 1.9 | 1.26 | 33875 | 1.000 | 1.000 | 34 | 21% |
| 1.995 | 1.23 | 49156 | 1.000 | 1.000 | 49 | 22% |

*Unit galaxy, `m1` = 1, `m2` = 0.5, `lnl` = 0.001, at the parabolic speed for each distance. "Standard"
uses this galaxy's true density and Jeans dispersion. Equivalent ln Λ is what the standard formula would
need to match the drag. Drag and equivalent ln Λ scale with `lnl`; the standard formula grows with
`mass1` and this term doesn't, so the equivalent also depends on `mass1`.*

**Why 0.001.** Holincheck et al. (2016) state that ln Λ "is not a free parameter", that the value
"includes conversion factors between simulation units and physical units", and that 0.001 was adopted "to
produce a comparable amount of orbit decay in our code to match the typical behaviour of the N-body
simulations". So the overall strength was calibrated against N-body runs, presumably with this same term
in place. They also say the drag can match or exceed gravity for one or more time steps. It is not known
how well that calibration holds outside the cases it was made for, or how much the shape above changes
real orbits.

**Consequences:**
- `lnl` values can't be compared with ln Λ from the literature, or moved from this code to another.
- Changing `r_scale`, a mass, or the primary's size also changes friction at a fixed `lnl`.
- If a single `lnl` can't reproduce a target's orbit, the cause may be the term's shape, which no value
  of `lnl` can fix.

#### `far_force`: the force past a galaxy's edge
- **Code:** every table lookup goes through `df_force` (df_module.f90). `"wallin"`: the original, the
  table capped at its last row. `"inverse_square"`: past the edge row (`edge_row`, r = 2 for the unit
  galaxy), the edge's force times (edge / r)², at any distance.
- **Physics:** all of a galaxy's mass is inside its edge, so beyond it the pull should be mass / r².
  With `"wallin"` it is, up to r = 10, and then it stops falling. With `"inverse_square"` pull × r² is 1
  (to 1 part in 10⁷, the table's own rounding) from the edge outward, and circular orbits started at
  r = 12, 16 and 25 stay on their circle. Inside the edge nothing changes. Between the edge and r = 10
  the two differ by at most 0.08%: the table steps row by row and the formula doesn't.
- **Default:** `"wallin"` for now, so existing results don't move; to be revisited once TNG targets
  have been run with both.

#### `r_half1`, `r_half2`: each galaxy's size
- **Code:** a galaxy's size is a scale s = `r_half` / the unit galaxy's half-mass radius
  (`sim.half_mass_radius`, 0.468 by default, about 7 kpc). `df_force` reads the unit galaxy at r / s
  and divides by s², and `df_friction` does the same for friction's tables (density ÷ s³, the squared
  speed ÷ s). `None` is s = 1, the original. Giving either needs `far_force="inverse_square"`, so a
  stretched table is never cut off at a distance that depends on its size.
- **Physics:** the same profile stretched at the same total mass: M(<r) = M · m(r / s). Twice the
  half-mass radius puts the edge at r = 4, with less mass inside any radius within it. Three things
  follow each galaxy's size: its pull on everything, its own disk's starting speeds (circular orbits
  in its force), and, for the primary, how far out friction acts (its edge). It is the one setting
  that changes a galaxy's size; `r_scale` doesn't.
- **Limits:** it's one number per galaxy: the halo, disk and bulge keep their shares and relative
  scales. Friction's formula is unchanged (see `lnl`); only its reach and scaling follow the size.

### The start
#### `start`, `start_pass`, `no_pass`: when the run starts
- **Code:** with `"pass"`, `sim.find_passes` takes `search_orbit` (the path SPAM's search integrates,
  now back to −30, one row per step) and lists every local minimum of the distance between the centers,
  most recent first. `start_pass` picks one (1 = most recent), and the run starts
  `LEAD_FACTOR × rout1 / speed` before it (`LEAD_FACTOR` = 10, SPAM's own lead), passed to `jspam` as
  `t_start`. The Fortran then skips `getTStart`: `setup_run` sets the start and `perturber_position_vec`
  steps the secondary back to it along the same path. `"wallin"` runs SPAM's
  search ([The start time](#the-start-time)). A negative number starts exactly then.
- **Physics:** the disks should be built undisturbed, before the encounter that made the tails, so the
  run starts a little before the pass that matters, normally the most recent one. Older passes (2, 3)
  are there to try: the restricted three-body model is only reliable to about the first close pass, so
  a run starting before pass 2 shows two passes with that caveat. For pass 1 the start matches SPAM's
  when SPAM finds the same pass (within a step, −6.915 against −6.914 for the SDSS model).
- **Quirks:** the lead keeps SPAM's short-lead issue (it uses the pass's speed, the fastest point); a
  distance-based lead is a possible option. A start can be before −30 (pass 2 at −27 plus a lead of 4):
  that works, since placement doesn't need the search path, but `search_orbit` won't reach it. A pair
  still approaching now has no recent pass, so pass 1 is an older one, or there is none.
- **No pass (`no_pass`):** when the chosen pass doesn't exist back to −30 (a first approach, a pass older
  than −30, or fewer passes than `start_pass`), the run starts at `no_pass`, −5 by default, close to what
  SPAM ends up doing. `get_timing` reports `start` = `"fallback"` and the reason. So such a model still
  gets a run and a fitness score instead of failing, which gives an optimizer something to rank. For a first
  approach that run is physically right (the last few hundred Myr of the approach); for a pass older than
  −30 it misses the encounter, and should score badly. `no_pass="error"` raises a `ValueError` with the
  reason instead, before any particles are made.

### The disk particles
These change how the disks are sampled, not the forces.

#### `heat1`, `heat2`, `heat_mode`: random motion in each disk
- **Code:** at the end of `profile` (setup_module.f90), after the disk is rotated into the simulation's
  frame, each velocity component gets `(randm() - heat_offset) * heat`
  ([setup_module.f90](https://github.com/mbogden/JSPAM/blob/9b11eae44be38204510ed6af4d5111b3f564446f/fortran/setup_module.f90#L718-L720)). `heat_offset`
  (parameters_module.f90) is 0 for `"wallin"` and 0.5 for `"centered"`.
- **Physics:** a velocity dispersion, as in a real disk's stars: a heated disk is thicker and its tidal
  features are fuzzier. The kicks are uniform, not Gaussian, and their spread (width `heat`) is the
  same in both modes.
  - `"wallin"`: kicks in [0, heat), always positive, so every heated disk also gains a net velocity of
    heat/2 toward +x, +y and +z (the simulation's axes, whatever the disk's orientation) and drifts off
    its galaxy's center. That's a bug, not physics.
  - `"centered"`: kicks in [−heat/2, heat/2), with no drift.

#### `seed`: which random particles
- **Code:** all of SPAM's random numbers come from `randm()` (setup_module.f90), which calls Fortran's
  `random_number`. `profile` uses it to pick each particle's radius bin, radius and angle, and (with
  heat) its velocity kicks. `jspam` expands the seed into gfortran's seed array with numpy's
  `SeedSequence` and calls `set_seed`; with no seed it calls `seed_from_system`. `sim` always passes
  `config.seed` (0 by default), so runs repeat exactly.
- **The draws don't depend on the model.** Each particle takes a fixed number of draws in a fixed order
  (ring, radius, angle, three heat kicks, drawn even when heat is 0), galaxy 1 first. With the fixed disk
  option (`opt = 1`) radii are spread evenly between `rin` = 0.05 and `rout`, so with one seed every
  model gets the same pattern: each particle keeps its angle and its fractional radius, and `rout`,
  `theta`, `phi` and the masses only stretch, tilt and spin it up. Galaxy 2's draws depend on `n1` (how
  many galaxy 1 took first), not on any parameter.
- **Physics:** none. Different seeds give different, equally valid samples of the same disk. The orbit
  has no random numbers, so it's identical for every seed. Sharing one draw across models means metric
  differences come only from the parameters ("common random numbers"); the cost is that any quirk of
  that draw is in every model. Comparing a model across seeds measures it.

#### `n1`, `n2`: particles per disk
- **Code:** the number of rows `profile` fills for each disk. Particles are placed with surface density
  ∝ 1/r from `rin` = 0.05 to `rout` (`opt` = 1, see [rscale](#rscale-the-disks-starting-profile-switched-off)),
  on circular orbits at the speed `circular_velocity` gives, then tilted by `phi` and `theta`.
- **Physics:** resolution only. Particles are massless, so they don't change the orbit or each other;
  more particles trace the same tails and bridges more finely. Run time grows about linearly with
  n1 + n2.

## The 22 parameters
In SPAM's model-string order. Galaxy 1 is the primary, at the origin; galaxy 2 is the secondary.

| Values | What they set |
|---|---|
| `x, y, z, vx, vy, vz` | The secondary's position and velocity relative to the primary, now |
| `mass1`, `mass2` | Each galaxy's mass: the unit galaxy is scaled by it |
| `rout1`, `rout2` | How far out each disk's particles are placed. **Not** the galaxy's size in the potential |
| `phi1`, `phi2`, `theta1`, `theta2` | Each disk's orientation, in degrees |
| `epsilon1`, `epsilon2` | Unused with `EXTENDED` (below) |
| `rscale1_*`, `rscale2_*` | Unused (below) |

### Parameters that do nothing
With `EXTENDED`, **`epsilon1`, `epsilon2` and all six `rscale` values have no effect**: changing them
leaves the output bit-identical (tested for each, `tests/test_simulation.py`). SPAM still needs all 22, so a
model in `sim` is the first 14 (`sim.PARAM_NAMES`), and `sim` appends `sim.UNUSED_PARAMS`
(ε = 0.3, 0.3; rscale = 3.0 × 6) before calling `jspam`. `sim.parse_model_string` reads the first 14 of
any longer string.

#### epsilon: softening, used only by the point-mass and MOND potentials
In those potentials, each galaxy pulls with `a = M / (r² + ε²)`. ε sets the size of the galaxy's core:
the disk's rotation speed peaks at r = ε and falls off beyond it.

`EXTENDED` never reads it. Each place that does branches on `potential_type`, and the type 1 branch uses
the mass-model tables instead:
- particle forces: `diffeq_nbi` (integrator.f90)
- the two centers' orbit, used for the start time and the backward integration: `diffq_nbi`
  (setup_module.f90). It copies eps into unused variables only to stop a compiler warning.
- disk rotation speeds: `circular_velocity` (setup_module.f90)

`EXTENDED` gets its core from a fixed smoothing of the innermost table rows in `init_distribution`, which
isn't a parameter. `epsilon_halo` in that routine is set but never used.

#### rscale: the disk's starting profile, switched off
rscale only sets where the disk particles are placed in radius at the start (`distrb`,
setup_module.f90). It never changes a force. The disk option `opt` picks the profile:
- `opt = 1`: surface density ∝ 1/r. rscale isn't used.
- `opt = 2`: exponential disk with scale length `rscale(1)`.
- `opt = 3`: `exp(-rscale(1) r² - rscale(2) r - rscale(3))`, which is why there are three values.

`opt1` and `opt2` are fixed at 1 by `standard_galaxy1/2` (parameters_module.f90), and nothing in the
22-value path changes them. So every disk is the 1/r profile, from r = 0.05 (`rin`, also fixed) to
`rout`. Using rscale would mean changing `opt` in the Fortran.

The fork adds one choice inside `opt = 1`: `disk_power` (`SimulatorConfig.disk_power`), the exponent in
1/r^`disk_power`. 1 is the original 1/r, with as many particles in each ring of equal width; 0 is a
uniform disk; smaller values put more particles in the outer disk. Half the particles lie inside
((`rin`^k + `rout`^k) / 2)^(1/k), with k = 2 − `disk_power`: 0.50 `rout` at 1, 0.63 at 0.5, 0.71 at 0.
The particles are massless, so this changes where a run's resolution goes and what an image shows, and
nothing about the two centers.

## Open questions
SPAM behaviors that may be wrong for our science, found while rebuilding `sim` (2026-11-03 to 11-04),
left unchanged in the code, and to be decided while fitting TNG targets. A change would be a physics
option, with Wallin's behavior kept (`PLAN.md`, Physics fixes).

- **Should `far_force` default to `"inverse_square"`?** Past the tables' end (about 150 kpc), Wallin's
  pull is constant instead of falling as 1/r²: for a mass-1 galaxy, a·r² is 1.44 at r = 12, 4.0 at
  r = 20 and 25 at r = 50. The orbit between the centers feels `mass1 + mass2` times this, and disk
  particles use the same lookup. Wallin's SDSS example is at r = 18.9 now, so its pull at the end of a
  run is about 3.6× too strong. The fix exists ([`far_force`](#far_force-the-force-past-a-galaxys-edge));
  what's open is how much it changes results, and so `sim`'s default.
- **What sizes should galaxies have?** [`r_half1` and `r_half2`](#r_half1-r_half2-each-galaxys-size)
  can now set them, but nothing sets them yet: every galaxy is still 7 kpc at half mass by default,
  whatever its mass. Values for TNG galaxies, and whether one number each is enough, are to be measured.
- **Should `r_scale` be a size?** It doesn't resize the galaxy (it always ends at r = 2); it
  multiplies the force outside it by (10 / `r_scale`)², so it works as a strength knob that trades
  off against `mass1` and `mass2`. That matters wherever `r_scale` is read as "halo size": an
  optimizer exploring it, or bounds taken from TNG50 halos. For a size, use `r_half1` and `r_half2`.
  Details: [`r_scale`](#r_scale-the-halos-core-radius-which-acts-as-a-strength).

Decided (2026-11-12): dynamical friction keeps its enclosed-mass density (`new_rho`, see
[`lnl`](#lnl-dynamical-friction)), and runs from the old code aren't re-run; the bugs found there are
reported upstream instead.

## Limits shared by all potentials
Particles are massless, halos are rigid and don't respond, and the galaxies can't merge: there is no
self-gravity, so nothing but dynamical friction takes energy out of the orbit. Simulated features are
only reliable up to about the first close pass and the tails it makes.

## The other potentials
`potential_type` in the Fortran; the `jspam` package exposes `POINT_MASS` (0) and `EXTENDED` (1), and
`sim` always uses `EXTENDED`. In all three, the frame, the integrator and the massless particles are the
same. Only the force law, the disk's starting speeds and dynamical friction change.

### 0: point mass (`diffeq_spm`)
Each galaxy is a softened point mass, `a = M / (r² + ε²)`. This is the classic Toomre & Toomre setup.
- **Pros:** the simplest and fastest option. Easy to reason about. ε is the only shape parameter.
- **Cons:** no dark halo, so the rotation curve rises to a peak at r = ε and then falls off like
  Kepler's, with nothing flat. When the companion passes through the primary's disk, it feels the full
  point mass instead of only the mass inside its orbit, which overstates close encounters. There is no
  dynamical friction, so orbits never decay.
- **Bug, this path only:** `create_collision` (init_module.f90) passes `sqrt(eps)` (that is, ε) to
  `getTStart`, which expects ε², so the start-time search uses the wrong softening.

### 2: MOND (`diffeq_mond`)
The point mass (with ε), with each galaxy's pull boosted by MOND's standard interpolating function,
`a = a_N · sqrt((1 + sqrt(1 + (2 a₀ / a_N)²)) / 2)`. Not exposed by the `jspam` package.
- **Pros:** flat rotation curves without dark matter, so it can test MOND against a halo.
- **Cons:**
  - Each galaxy's boost is worked out on its own and then added. MOND isn't linear, so this isn't real
    MOND (it also leaves out the external field effect).
  - **It isn't scale-free.** a₀ has to be converted to SPAM units through the fixed physical units
    above, which gives a₀ ≈ 1.9. That's larger than typical accelerations in a run, so the boost is
    strong, and the result depends on the physical size assumed.
  - No halo and no dynamical friction.
