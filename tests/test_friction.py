"""Dynamical friction: Wallin's, Chandrasekhar's, the overlap and Wallin's intent (SimulatorConfig.friction),
CHAR-1 steps 2 and 2b.

The orbit tests measure friction from the orbit itself. With a force that depends only on distance, the
angular momentum L = |r x v| of the relative orbit changes only through the drag along -v, by exactly
dL/dt = -(drag1 + drag2) L / v. So the loss of L per step, divided by that formula computed here from
`mass_profile`'s tables, should be 1 wherever friction acts (CHAR-1 step 1's check, for the new mode).
"""

from dataclasses import asdict, replace
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
jspam = pytest.importorskip("jspam")

from galactic_tidal_constraints.simr import simr  # noqa: E402
from galactic_tidal_constraints.simr import simulation as sim  # noqa: E402
from galactic_tidal_constraints.simr.simulation import SimulatorConfig  # noqa: E402

# A close pass from JSPAM's archive/data.txt (line 3): inside r = 2 from about t = -7.5 to -3.2
CLOSE = np.array(
    [1.08119, -1.66798, -2.06826, -0.18438, -0.39693, -0.02919, 0.51654, 0.36192, 0.94043, 0.43877, 12.97415,
     135.11902, 97.54035, 305.01225]
)  # fmt: skip
MASS1, MASS2 = CLOSE[6], CLOSE[7]
CHANDRA = SimulatorConfig(friction="chandrasekhar", far_force="inverse_square", start=-8.0)


def _drags(r, v, config):
    """drag1 and drag2 as JSPAM computes them, from the tables, for arrays of distance and speed."""
    if config.friction == "overlap":
        return _overlap_drags(r, v, config)
    profile = sim.mass_profile(config)
    unit = sim.half_mass_radius(config)
    out = []
    for mass, other, r_half in ((MASS1, MASS2, config.r_half2), (MASS2, MASS1, config.r_half1)):
        scale = 1.0 if r_half is None else r_half / unit
        rows = np.minimum((r / scale * 1000).astype(int), len(profile["rho"]) - 1)
        rho = other * profile["rho"][rows] / scale**3  # the other galaxy's halo
        sigma2 = other * profile["sigma2"][rows] / scale
        x = v / np.sqrt(2 * np.where(sigma2 > 0, sigma2, 1.0))
        bracket = np.where(sigma2 > 0, _erf(x) - 2 * x / np.sqrt(np.pi) * np.exp(-x * x), 1.0)
        out.append(4 * np.pi * config.ln_lambda * mass * rho * bracket / v**2)
    if config.friction == "wallin_intent":
        out[0] = np.zeros_like(out[0])  # the secondary's term only
    return out  # [drag1 (the primary, in the secondary's halo), drag2]


def _overlap_drags(r, v, config):
    """overlap_drag: both terms 4 pi ln_lambda m1 m2 O(r) B / v**2, each B from that halo's overlap-weighted sigma**2."""
    table = jspam.overlap_profile(config.r_half1, config.r_half2, sim._mass_model(config), config.normalization)
    o = MASS1 * MASS2 * np.interp(r, table["radius"], table["overlap"], right=0.0)
    out = []
    for mass, key in ((MASS2, "sigma2_2"), (MASS1, "sigma2_1")):  # drag1 uses the secondary's halo
        sigma2 = mass * np.interp(r, table["radius"], table[key], right=0.0)
        x = v / np.sqrt(2 * np.where(sigma2 > 0, sigma2, 1.0))
        bracket = np.where(sigma2 > 0, _erf(x) - 2 * x / np.sqrt(np.pi) * np.exp(-x * x), 1.0)
        out.append(np.where(o > 0, 4 * np.pi * config.ln_lambda * o * bracket / v**2, 0.0))
    return out


def _erf(x):
    from math import erf

    return np.vectorize(erf)(x)


def _measured_and_expected(config):
    """Per step: distance, the measured d ln L / dt, and the formula's, at the step's middle."""
    orbit = sim.simulate_orbit(CLOSE, config)
    r_vec, v_vec, t = orbit[:, :3], orbit[:, 3:6], orbit[:, 6]
    angular = np.linalg.norm(np.cross(r_vec, v_vec), axis=1)
    measured = np.diff(np.log(angular)) / np.diff(t)
    middle = 0.5 * (orbit[1:] + orbit[:-1])
    r, v = np.linalg.norm(middle[:, :3], axis=1), np.linalg.norm(middle[:, 3:6], axis=1)
    drag1, drag2 = _drags(r, v, config)
    return r, measured, -(drag1 + drag2) / v


def test_angular_momentum_falls_as_the_two_term_formula_says():
    r, measured, expected = _measured_and_expected(CHANDRA)
    acting = expected < 0
    assert acting.sum() > 1000  # the pass spends thousands of steps inside the primary
    np.testing.assert_allclose(np.median(measured[acting] / expected[acting]), 1.0, atol=1e-3)
    outside = r > 2.01  # past both edges: no friction at all
    assert outside.sum() > 100
    assert np.abs(measured[outside]).max() < 1e-9


def test_each_term_ends_at_its_own_galaxys_edge():
    """A larger primary (edge 2.56) and a smaller secondary (edge 1.28): between the edges only the
    secondary's drag in the primary's halo acts; inside both, the sum."""
    config = replace(CHANDRA, r_half1=0.6, r_half2=0.3)
    unit = sim.half_mass_radius(config)
    edge1, edge2 = 2 * 0.6 / unit, 2 * 0.3 / unit
    r, measured, expected = _measured_and_expected(config)
    for region in (r < edge2 - 0.01, (r > edge2 + 0.01) & (r < edge1 - 0.01)):
        assert region.sum() > 200
        np.testing.assert_allclose(np.median(measured[region] / expected[region]), 1.0, atol=1e-3)
    assert np.abs(measured[r > edge1 + 0.01]).max() < 1e-9
    drag1, _ = _drags(r, np.ones_like(r), config)
    assert (drag1[(r > edge2 + 0.01)] == 0).all()  # the secondary's halo ends at its edge


@pytest.mark.parametrize("friction", ["chandrasekhar", "overlap", "wallin_intent"])
def test_ln_lambda_0_keeps_angular_momentum(friction):
    _, measured, _ = _measured_and_expected(replace(CHANDRA, friction=friction, ln_lambda=0.0))
    assert np.abs(measured).max() < 1e-9


@pytest.mark.parametrize("r_halfs", [(None, None), (0.6, 0.3)])
def test_overlap_angular_momentum_falls_as_its_formula_says(r_halfs):
    """The overlap reaches past each galaxy's own edge, out to the sum of the two."""
    config = replace(CHANDRA, friction="overlap", r_half1=r_halfs[0], r_half2=r_halfs[1])
    unit = sim.half_mass_radius(config)
    edge1, edge2 = [2 * (1.0 if h is None else h / unit) for h in r_halfs]
    r, measured, expected = _measured_and_expected(config)
    acting = expected < -1e-6
    assert acting.sum() > 1000
    np.testing.assert_allclose(np.median(measured[acting] / expected[acting]), 1.0, atol=1e-3)
    beyond = acting & (r > max(edge1, edge2) + 0.01)  # past both galaxies' own edges, still acting
    assert beyond.sum() > 100
    np.testing.assert_allclose(np.median(measured[beyond] / expected[beyond]), 1.0, atol=1e-3)


def test_wallin_intent_is_the_secondary_term_alone():
    config = replace(CHANDRA, friction="wallin_intent")
    r, measured, expected = _measured_and_expected(config)
    acting = expected < 0
    assert acting.sum() > 1000
    np.testing.assert_allclose(np.median(measured[acting] / expected[acting]), 1.0, atol=1e-3)  # drag1 = 0


def test_swapping_the_galaxies_gives_the_same_orbit_only_with_both_terms():
    """Same-shaped galaxies: gravity and the two-term drags are symmetric in m1 and m2. Wallin's drag and
    his intent go as the secondary's term only, so swapping the masses changes the orbit."""
    swapped = CLOSE.copy()
    swapped[[6, 7]] = CLOSE[[7, 6]]
    for config in (CHANDRA, replace(CHANDRA, friction="overlap")):
        np.testing.assert_allclose(sim.simulate_orbit(swapped, config), sim.simulate_orbit(CLOSE, config),
                                   rtol=1e-12, atol=1e-12)
    for config in (SimulatorConfig(lnl=0.5, far_force="inverse_square", start=-8.0),
                   replace(CHANDRA, friction="wallin_intent", ln_lambda=3.0)):
        assert not np.allclose(sim.simulate_orbit(swapped, config), sim.simulate_orbit(CLOSE, config))


def test_wallin_is_the_default_and_unchanged():
    default = sim.simulate_orbit(CLOSE, SimulatorConfig(start=-8.0))
    explicit = sim.simulate_orbit(CLOSE, SimulatorConfig(start=-8.0, friction="wallin", ln_lambda=jspam.LN_LAMBDA))
    np.testing.assert_array_equal(default, explicit)


@pytest.mark.parametrize("friction", ["chandrasekhar", "overlap"])
def test_new_frictions_reach_particle_runs(friction):
    small = replace(CHANDRA, friction=friction, n1=20, n2=20)
    on = sim.simulate_snapshots(CLOSE, [-4.0], small)
    off = sim.simulate_snapshots(CLOSE, [-4.0], replace(small, ln_lambda=0.0))
    assert np.abs(on[0][0, -1, :3] - off[0][0, -1, :3]).max() > 1e-3
    np.testing.assert_array_equal(on[0][0, -1], sim.simulate_orbit(CLOSE, small, until=-4.0)[-1, :6])


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"friction": "standard"}, "friction must be one of"),
        ({"friction": "chandrasekhar", "ln_lambda": -1.0}, "ln_lambda must be"),
        ({"friction": "chandrasekhar", "ln_lambda": float("inf")}, "ln_lambda must be"),
        ({"ln_lambda": 5.0}, 'only used with frictions other than "wallin"'),
        ({"friction": "chandrasekhar", "lnl": 0.01}, 'only used with friction="wallin"'),
        ({"friction": "chandrasekhar", "lnl": 0.0}, 'only used with friction="wallin"'),
        ({"friction": "overlap", "lnl": 0.01}, 'only used with friction="wallin"'),
        ({"friction": "wallin_intent", "lnl": 0.01}, 'only used with friction="wallin"'),
    ],
)
def test_rejects_bad_friction_settings(fields, message):
    with pytest.raises(ValueError, match=message):
        SimulatorConfig(**fields)


def test_simulations_saved_before_friction_existed_are_still_used(tmp_path):
    config = SimulatorConfig()
    old = simr._json_ready(asdict(config))
    del old["friction"], old["ln_lambda"]
    record = {"simulations": {"sim_00": {"config": old, "files": {}, "timing": {"t_start": -5.0}}}}
    stored, new, _ = simr._saved_data(Path(tmp_path), record, "sim_00", config)
    assert stored is not None and not new
    stored, _, _ = simr._saved_data(Path(tmp_path), record, "sim_00", replace(config, friction="chandrasekhar"))
    assert stored is None  # a different friction is a different config
