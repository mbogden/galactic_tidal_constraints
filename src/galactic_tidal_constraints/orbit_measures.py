"""Orbit measures: what happens to the two centers over a whole run, pass by pass (CHAR-1).

A helper beside `encounter_analysis`, for the characterization experiments and their sweeps. It imports
`simr.simulation` and `encounter_analysis` only. Orbits only: no particles, about 0.05 s per model.

Terms:
    orbit           the secondary's center relative to the fixed primary, row by row: x, y, z, vx, vy, vz, t
                    (`simulation.simulate_orbit`)
    pass            a pericenter: a minimum of the distance between the centers (as `simulation.find_passes`)
    apocenter       a maximum of the distance, between passes
    energy, E       v**2 / 2 + Phi(r) per unit reduced mass, Phi the pull between the centers summed from r
                    outward. Constant without friction; friction only lowers it
    L               the angular momentum |r x v| per unit reduced mass

Measures:
    potential, energy, angular_momentum
                            Phi(r), and E and L at every row of an orbit
    passes                  one dict per pass: where, when, and what it cost in E and L
    fate                    merged, bound, escaped or undecided (FATES), when it merged, on which pass
    measure                 all of it for one orbit, up to the merge, at most MAX_PASSES passes listed
    track                   curves along the whole orbit: distance, speeds, E, L, their rates, the drag
    sweep                   `measure` for every model with every config, in parallel processes

Every function takes the model and the `SimulatorConfig` the orbit was run with: the potential depends on
the masses, the mass model, the sizes and `far_force`, which must be "inverse_square" (with "wallin" the
force stops falling at r = 10, so the energy has no zero and nothing escapes).
"""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import numpy as np

from . import encounter_analysis as ea
from .simr import simulation as sim
from .simr.simulation import PARAM_INDEX, SimulatorConfig

# The fates `fate` gives, and what each means
FATES = {
    "merged": "trapped: inside the merge limit and too slow to climb back out to it (E < Phi at the limit)."
              " Friction only lowers E, so it stays trapped",
    "bound": "E < 0 at the run's end, not merged: it returns, or still circles",
    "escaped": "E > 0 after the last pass, moving apart",
    "undecided": "none of these at the run's end: no pass at all, or E > 0 but still approaching",
}
MERGE_LIMITS = ("disk", "half_mass")  # the merge limit: k x the primary's disk radius (rout1) or half-mass radius

# friction_acted: E fell by more than this over the run. Without friction the integrator alone moves E by
# up to about 3.5e-5 over a run to t = 30 (the force is read row by row from tables), so 10 times that.
FRICTION_ACTED_TOLERANCE = 3e-4

# A pass (or apocenter) counts only if the distance then moves away from it by more than MIN_SWING of its
# value and by more than MIN_SWING_DISTANCE. Without the first, a near-circular orbit's distance wiggles by
# about 1e-5 every few steps (the force's table rows), and every wiggle would be a pass. Without the second,
# a pair that has sunk to the center (r about 1e-5 and less) jitters, and each jitter would be a pass: 571
# for CLOSE with "overlap". The floor is one table row at the default size.
MIN_SWING = 1e-3
MIN_SWING_DISTANCE = 1e-3

# measure lists at most this many passes: a rough predictor for sweeps, not a full history
MAX_PASSES = 20

# The potential's grid: fine enough for the force, which is read in table rows of 0.001 x the galaxy's size
_GRID_STEP = 2.5e-4


def potential(r: np.ndarray | float, model: np.ndarray | list[float], config: SimulatorConfig) -> np.ndarray:
    """Phi(r) = -(the pull between the centers, summed from r to infinity), per unit reduced mass.

    The pull is mass1 x galaxy 1's unit force plus mass2 x galaxy 2's (`simulation.force`), exactly as the
    run computes it, so E = v**2 / 2 + Phi is constant along a friction-free orbit (to the integrator's error).
    """
    _check_config(config)
    model = ea._checked_model(model)
    r = np.asarray(r, dtype=np.float64)
    if not np.all(r > 0):
        raise ValueError("every r must be positive")
    pull = _pull(model, config)
    top = float(r.max())
    grid = np.linspace(float(r.min()), top, max(2, int(np.ceil((top - r.min()) / _GRID_STEP)) + 1))
    values = pull(grid)
    inward = np.r_[0.0, np.cumsum(((values[1:] + values[:-1]) / 2 * np.diff(grid))[::-1])][::-1]
    phi = -(inward + ea._summed_outward(pull, top))
    return np.interp(r, grid, phi)


def energy(orbit: np.ndarray, model: np.ndarray | list[float], config: SimulatorConfig) -> np.ndarray:
    """E = v**2 / 2 + Phi(r) at every row of an orbit, per unit reduced mass."""
    orbit = _checked_orbit(orbit)
    distance = np.linalg.norm(orbit[:, :3], axis=1)
    return 0.5 * np.sum(orbit[:, 3:6] ** 2, axis=1) + potential(distance, model, config)


def angular_momentum(orbit: np.ndarray) -> np.ndarray:
    """L = |r x v| at every row of an orbit, per unit reduced mass."""
    orbit = _checked_orbit(orbit)
    return np.linalg.norm(np.cross(orbit[:, :3], orbit[:, 3:6]), axis=1)


def passes(
    orbit: np.ndarray, model: np.ndarray | list[float], config: SimulatorConfig, apocenters: bool = False
) -> list[dict]:
    """One dict per pass, earliest first.

    Each has "pass" (1 is the first), "t", "distance" and "speed" at the pericenter; "E_before", "E_after",
    "L_before", "L_after", at the apocenters on either side (the run's start or end where there isn't one);
    "dE" (E_after - E_before), and "dL_fraction" ((L_after - L_before) / L_before, None if L_before is 0).
    Passes before the model's moment (t < 0, reached by an earlier `start`) are listed with the rest. With apocenters=True, also "apocenter": the next apocenter's "t", "distance",
    "speed", "E" and "L" (None after the last), and "a" = (r_p + r_a) / 2 and "e" = (r_a - r_p) / (r_a + r_p)
    from this pericenter and that apocenter (None without one): the orbit's size and shape. SPAM's potential
    isn't Kepler's, so these describe the orbit's range, not exact Kepler elements.
    """
    orbit = _checked_orbit(orbit)
    distance = np.linalg.norm(orbit[:, :3], axis=1)
    speed = np.linalg.norm(orbit[:, 3:6], axis=1)
    e_all = energy(orbit, model, config)
    l_all = angular_momentum(orbit)
    lows, highs = _extremes(distance)
    out = []
    for number, row in enumerate(lows, start=1):
        before = highs[highs < row]
        after = highs[highs > row]
        b = int(before[-1]) if before.size else 0
        a = int(after[0]) if after.size else len(orbit) - 1
        entry = {
            "pass": number,
            "t": float(orbit[row, 6]),
            "distance": float(distance[row]),
            "speed": float(speed[row]),
            "E_before": float(e_all[b]),
            "E_after": float(e_all[a]),
            "L_before": float(l_all[b]),
            "L_after": float(l_all[a]),
            "dE": float(e_all[a] - e_all[b]),
            "dL_fraction": float((l_all[a] - l_all[b]) / l_all[b]) if l_all[b] > 0 else None,
        }
        if apocenters:
            if after.size:
                ra = float(distance[a])
                entry["apocenter"] = {
                    "t": float(orbit[a, 6]), "distance": ra, "speed": float(speed[a]),
                    "E": float(e_all[a]), "L": float(l_all[a]),
                }
                entry["a"] = (entry["distance"] + ra) / 2
                entry["e"] = (ra - entry["distance"]) / (ra + entry["distance"])
            else:
                entry["apocenter"] = entry["a"] = entry["e"] = None
        out.append(entry)
    return out


def fate(
    orbit: np.ndarray,
    model: np.ndarray | list[float],
    config: SimulatorConfig,
    merge_limit: str = "disk",
    k: float = 1.0,
) -> dict:
    """What became of the pair by the orbit's end (FATES).

    Merged: trapped, at the first row where E < Phi(limit): inside the limit (E >= Phi(r), and Phi rises
    outward) with a speed under sqrt(2 (Phi(limit) - Phi(r))), too slow to climb back out to it. Friction
    only lowers E, so a trapped pair stays trapped, and nothing after that row is measured: what the run does
    once the centers have sunk together (loops, jitter, the integrator's stiffness at the center) doesn't
    matter. The limit is k x the primary's disk radius (merge_limit="disk", rout1 in the model) or k x its
    half-mass radius ("half_mass").

    Returns:
        "fate"; "t_merge", when it became trapped (None if not merged); "passes_to_merge", the passes
        before that (None if not merged); and "friction_acted", whether E fell over the run by more than
        FRICTION_ACTED_TOLERANCE.
    """
    orbit = _checked_orbit(orbit)
    model = ea._checked_model(model)
    if merge_limit not in MERGE_LIMITS:
        raise ValueError(f"merge_limit must be one of {list(MERGE_LIMITS)}: {merge_limit!r}")
    ea._all_positive(k=k)
    if merge_limit == "disk":
        limit = k * model[PARAM_INDEX["rout1"]]
    else:
        limit = k * (config.r_half1 if config.r_half1 is not None else sim.half_mass_radius(config))
    distance = np.linalg.norm(orbit[:, :3], axis=1)
    e_all = energy(orbit, model, config)
    result = {"fate": None, "t_merge": None, "passes_to_merge": None,
              "friction_acted": bool(e_all[0] - e_all.min() > FRICTION_ACTED_TOLERANCE)}

    trapped = np.flatnonzero(e_all < float(potential(np.array([limit]), model, config)[0]))
    if trapped.size:
        row = int(trapped[0])
        result.update(fate="merged", t_merge=float(orbit[row, 6]),
                      passes_to_merge=int(_extremes(distance[: row + 1])[0].size))
        return result

    moving_apart = float(np.dot(orbit[-1, :3], orbit[-1, 3:6])) > 0
    if e_all[-1] < 0:
        result["fate"] = "bound"
    elif _extremes(distance)[0].size and moving_apart:
        result["fate"] = "escaped"
    else:
        result["fate"] = "undecided"
    return result


def measure(
    orbit: np.ndarray,
    model: np.ndarray | list[float],
    config: SimulatorConfig,
    apocenters: bool = False,
    merge_limit: str = "disk",
    k: float = 1.0,
    max_passes: int = MAX_PASSES,
) -> dict:
    """`fate`'s dict for one orbit, plus "passes" (`passes`' dicts) and "truncated".

    The passes are those before t_merge, if it merged (the orbit is measured only up to then), and at most
    `max_passes` of them; "truncated" says whether `max_passes` cut the list. The fate, "t_merge",
    "passes_to_merge" and "friction_acted" don't depend on the cap.
    """
    if isinstance(max_passes, bool) or not isinstance(max_passes, int) or max_passes < 1:
        raise ValueError(f"max_passes must be a whole number of at least 1: {max_passes!r}")
    result = fate(orbit, model, config, merge_limit=merge_limit, k=k)
    orbit = _checked_orbit(orbit)
    if result["t_merge"] is not None:
        orbit = orbit[orbit[:, 6] <= result["t_merge"]]
    found = passes(orbit, model, config, apocenters=apocenters) if len(orbit) >= 3 else []
    result["truncated"] = len(found) > max_passes
    result["passes"] = found[:max_passes]
    return result


def track(orbit: np.ndarray, model: np.ndarray | list[float], config: SimulatorConfig) -> dict[str, np.ndarray]:
    """Curves along the whole orbit, one value per row: where friction does its work, even on a spiral.

    Returns a dict of arrays:
        "t", "r", "speed"   the run's time, the distance between the centers, the speed
        "v_radial"          the speed along the line between the centers (negative: approaching)
        "E", "L"            as in `energy`, `angular_momentum`
        "dE_dt", "dlnL_dt"  their rates, by differences between rows (np.gradient); dlnL_dt is NaN where L is 0
        "drag_fraction"     the drag as a share of the pull between the centers: (-dE_dt / speed) / the pull.
                            Read from the orbit, so it's the same for every friction mode; NaN at rest

    Noise: E moves by about 3.5e-5 over a friction-free run (the force is read row by row from tables), so
    the rates carry small kicks, and drag_fraction reads about 1e-4 where there's no friction.
    """
    orbit = _checked_orbit(orbit)
    model = ea._checked_model(model)
    t = orbit[:, 6]
    r = np.linalg.norm(orbit[:, :3], axis=1)
    speed = np.linalg.norm(orbit[:, 3:6], axis=1)
    e_all = energy(orbit, model, config)
    l_all = angular_momentum(orbit)
    de_dt = np.gradient(e_all, t)
    with np.errstate(divide="ignore", invalid="ignore"):
        v_radial = np.where(r > 0, np.sum(orbit[:, :3] * orbit[:, 3:6], axis=1) / r, 0.0)
        dlnl_dt = np.where(l_all > 0, np.gradient(l_all, t) / l_all, np.nan)
        drag = np.where(speed > 0, -de_dt / speed, np.nan) / _pull(model, config)(r)
    return {"t": t, "r": r, "speed": speed, "v_radial": v_radial, "E": e_all, "L": l_all,
            "dE_dt": de_dt, "dlnL_dt": dlnl_dt, "drag_fraction": drag}


def sweep(
    models: dict[str, np.ndarray | list[float]],
    configs: dict[str, SimulatorConfig],
    workers: int = 1,
    until: float = 30.0,
    **measure_args,
) -> dict[tuple[str, str], dict]:
    """`measure` for every model with every config, each orbit run to `until`.

    Args:
        models, configs: by name.
        workers: processes to run in. 1 runs here, one after another. More use separate processes (never
            threads: the Fortran keeps settings such as the friction mode in global state); on Babbage, the
            node's cores.
        until: where each orbit ends (`simulation.simulate_orbit`), 30 at most.
        measure_args: apocenters, merge_limit, k, max_passes, as in `measure`.

    Returns:
        {(model name, config name): `measure`'s dict}.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a whole number of at least 1: {workers!r}")
    for config in configs.values():
        _check_config(config)
    jobs = [((m, c), np.asarray(model, dtype=np.float64), config, until, measure_args)
            for m, model in models.items() for c, config in configs.items()]
    if workers == 1:
        return dict(_sweep_one(job) for job in jobs)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return dict(pool.map(_sweep_one, jobs, chunksize=max(1, len(jobs) // (4 * workers))))


def _sweep_one(job):
    key, model, config, until, measure_args = job
    orbit = sim.simulate_orbit(model, config, until=until)
    return key, measure(orbit, model, config, **measure_args)


def _extremes(distance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the distance's minima (passes) and maxima (apocenters), in time order.

    A minimum counts once the distance has risen from it by more than MIN_SWING of its value and more than
    MIN_SWING_DISTANCE, and a maximum once it has fallen by as much (a zigzag), so the table rows' wiggles on
    a near-circular orbit, and the jitter of a pair sunk to the center, don't count. The run's two ends aren't extremes. Real passes are the same rows `simulation.find_passes` finds.
    """
    lows, highs = [], []
    low = high = 0
    direction = 0  # 1 rising, -1 falling, 0 not yet known
    for i in range(1, len(distance)):
        x = distance[i]
        if direction >= 0 and x > distance[high]:
            high = i
        if direction <= 0 and x < distance[low]:
            low = i
        if direction >= 0 and x < distance[high] - max(distance[high] * MIN_SWING, MIN_SWING_DISTANCE):
            if direction == 1:
                highs.append(high)
            direction, low = -1, i
        elif direction <= 0 and x > distance[low] + max(distance[low] * MIN_SWING, MIN_SWING_DISTANCE):
            if direction == -1:
                lows.append(low)
            direction, high = 1, i
    return np.array(lows, dtype=int), np.array(highs, dtype=int)


def _pull(model: np.ndarray, config: SimulatorConfig):
    m1, m2 = model[PARAM_INDEX["mass1"]], model[PARAM_INDEX["mass2"]]
    return lambda r: m1 * sim.force(r, config, galaxy=1) + m2 * sim.force(r, config, galaxy=2)  # noqa: E731


def _check_config(config: SimulatorConfig) -> None:
    if config.far_force != "inverse_square":
        raise ValueError(
            'orbit measures need far_force="inverse_square": with "wallin" the force stops falling at r = 10,'
            " so the energy has no zero and nothing escapes"
        )


def _checked_orbit(orbit: np.ndarray) -> np.ndarray:
    orbit = np.asarray(orbit, dtype=np.float64)
    if orbit.ndim != 2 or orbit.shape[1] != 7 or len(orbit) < 3:
        raise ValueError(f"an orbit is rows of x, y, z, vx, vy, vz, t, at least 3; got shape {orbit.shape}")
    return orbit
