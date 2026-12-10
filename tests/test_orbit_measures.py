"""Orbit measures (orbit_measures.py), CHAR-1 steps 3 and 3b: energy, angular momentum, passes, fate, the pass
cap, track, sweep."""

from dataclasses import replace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("jspam")

from galactic_tidal_constraints import encounter_analysis as ea  # noqa: E402
from galactic_tidal_constraints import orbit_measures as om  # noqa: E402
from galactic_tidal_constraints.simr import simulation as sim  # noqa: E402
from galactic_tidal_constraints.simr.simulation import SimulatorConfig  # noqa: E402
from test_friction import CHANDRA, _drags  # noqa: E402  (the drag formula, from the tables)

# A close, bound pass from JSPAM's archive/data.txt (line 3); rout1 = 0.94
CLOSE = np.array(
    [1.08119, -1.66798, -2.06826, -0.18438, -0.39693, -0.02919, 0.51654, 0.36192, 0.94043, 0.43877, 12.97415,
     135.11902, 97.54035, 305.01225]
)  # fmt: skip
BASE = SimulatorConfig(far_force="inverse_square")
OFF = replace(BASE, lnl=0.0)


def _run(model, config):
    orbit = sim.simulate_orbit(model, config, until=30.0)
    return orbit, om.measure(orbit, model, config, apocenters=True)


def _with_speed(factor):
    """CLOSE with its speed set to factor x the parabolic speed at its distance."""
    model = CLOSE.copy()
    v = ea.parabolic_speed(np.linalg.norm(CLOSE[:3]), CLOSE[6], CLOSE[7], BASE)
    model[3:6] = CLOSE[3:6] / np.linalg.norm(CLOSE[3:6]) * v * factor
    return model


def test_without_friction_energy_and_angular_momentum_hold():
    orbit, result = _run(CLOSE, OFF)
    energy, angular = om.energy(orbit, CLOSE, OFF), om.angular_momentum(orbit)
    assert energy.max() - energy.min() < 1e-4  # the integrator alone, row-by-row force: about 3.5e-5
    assert angular.max() - angular.min() < 1e-10
    assert result["fate"] == "bound" and not result["friction_acted"]
    assert len(result["passes"]) == 2
    for p in result["passes"]:
        assert abs(p["dE"]) < 1e-4 and abs(p["dL_fraction"]) < 1e-10


def test_a_friction_free_orbit_keeps_its_size_and_shape():
    _, result = _run(CLOSE, OFF)
    first = result["passes"][0]
    assert first["apocenter"]["distance"] > first["distance"]
    np.testing.assert_allclose(first["a"], (first["distance"] + first["apocenter"]["distance"]) / 2)
    later = [p for p in result["passes"] if p["a"] is not None]
    np.testing.assert_allclose([p["a"] for p in later], first["a"], rtol=1e-4)
    np.testing.assert_allclose([p["e"] for p in later], first["e"], rtol=1e-4)


@pytest.mark.parametrize("factor, sign, fate", [(0.9, -1, "bound"), (1.0, 0, "escaped"), (1.3, 1, "escaped")])
def test_energy_is_0_at_the_parabolic_speed(factor, sign, fate):
    model = _with_speed(factor)
    orbit, result = _run(model, OFF)
    energy = om.energy(orbit, model, OFF)[-1]
    if sign == 0:
        assert abs(energy) < 1e-6
    else:
        assert np.sign(energy) == sign
    assert result["fate"] == fate


@pytest.mark.parametrize("friction", ["wallin", "chandrasekhar", "overlap", "wallin_intent"])
def test_friction_lowers_energy_at_the_first_pass(friction):
    _, result = _run(CLOSE, replace(BASE, friction=friction))
    first = result["passes"][0]
    assert first["dE"] < -0.05 and first["dL_fraction"] < 0
    assert result["friction_acted"]


@pytest.mark.parametrize("friction, to_merge", [("chandrasekhar", 1), ("overlap", 1), ("wallin_intent", 2)])
def test_close_pass_merges_when_trapped_and_is_measured_up_to_then(friction, to_merge):
    config = replace(BASE, friction=friction)
    orbit, result = _run(CLOSE, config)
    assert result["fate"] == "merged" and result["passes_to_merge"] == to_merge
    energy, t = om.energy(orbit, CLOSE, config), orbit[:, 6]
    phi_limit = om.potential(CLOSE[8], CLOSE, config)  # the limit: rout1
    assert energy[t < result["t_merge"]].min() >= phi_limit > energy[t >= result["t_merge"]].max()  # stays trapped
    assert np.linalg.norm(orbit[t >= result["t_merge"], :3], axis=1).max() < CLOSE[8]
    assert len(result["passes"]) == to_merge and all(p["t"] <= result["t_merge"] for p in result["passes"])


def test_wallins_friction_leaves_close_bound_and_both_limits_work():
    orbit, result = _run(CLOSE, BASE)
    assert result["fate"] == "bound" and result["friction_acted"]
    merged = om.fate(orbit, CLOSE, BASE, merge_limit="disk", k=3.0)
    assert merged["fate"] == "merged"  # its later apocenters (1.8, 1.67, 1.59) are under 3 x 0.94
    half = om.fate(orbit, CLOSE, BASE, merge_limit="half_mass", k=4.0)
    assert half["fate"] == "merged" and half["t_merge"] > merged["t_merge"]  # 4 x 0.47 = 1.87, a tighter limit
    assert om.fate(orbit, CLOSE, BASE, merge_limit="half_mass", k=1.0)["fate"] == "bound"


def _zigzag_orbit(turns, steps=400):
    """A made-up planar orbit whose distance goes through the given minima and maxima, in order."""
    distance = np.concatenate(
        [a + (b - a) * (1 - np.cos(np.linspace(0, np.pi, steps, endpoint=False))) / 2 for a, b in zip(turns, turns[1:])]
    )
    t = np.arange(len(distance)) * 0.01
    angle = t
    orbit = np.zeros((len(t), 7))
    orbit[:, 0], orbit[:, 1], orbit[:, 6] = distance * np.cos(angle), distance * np.sin(angle), t
    orbit[:, 3], orbit[:, 4] = np.gradient(orbit[:, 0], t), np.gradient(orbit[:, 1], t)
    return orbit


def test_max_passes_caps_the_list_but_not_the_fate():
    orbit, whole = _run(CLOSE, BASE)  # Wallin's: bound, 4 passes
    capped = om.measure(orbit, CLOSE, BASE, apocenters=True, max_passes=2)
    assert len(whole["passes"]) == 4 and not whole["truncated"]
    assert capped["passes"] == whole["passes"][:2] and capped["truncated"]
    assert {k: v for k, v in capped.items() if k not in ("passes", "truncated")} == {
        k: v for k, v in whole.items() if k not in ("passes", "truncated")
    }
    assert om.measure(orbit, CLOSE, BASE, max_passes=4)["truncated"] is False


def test_track_without_friction_stays_at_the_noise_floor():
    orbit = sim.simulate_orbit(CLOSE, OFF, until=30.0)
    curves = om.track(orbit, CLOSE, OFF)
    assert set(curves) == {"t", "r", "speed", "v_radial", "E", "L", "dE_dt", "dlnL_dt", "drag_fraction"}
    assert all(len(v) == len(orbit) for v in curves.values())
    np.testing.assert_allclose(curves["E"], om.energy(orbit, CLOSE, OFF))
    assert np.abs(curves["dE_dt"]).max() < 3e-4  # the table rows' kicks: about 8e-5
    assert np.abs(curves["dlnL_dt"]).max() < 1e-10
    assert np.abs(curves["drag_fraction"]).max() < 1e-3  # about 1.4e-4
    np.testing.assert_allclose(curves["speed"] ** 2, curves["v_radial"] ** 2 + (curves["L"] / curves["r"]) ** 2)


def test_track_drag_fraction_is_the_formulas_drag_over_gravity():
    orbit = sim.simulate_orbit(CLOSE, CHANDRA)
    curves = om.track(orbit, CLOSE, CHANDRA)
    drag1, drag2 = _drags(curves["r"], curves["speed"], CHANDRA)
    expected = (drag1 + drag2) / om._pull(CLOSE, CHANDRA)(curves["r"])
    acting = expected > 1e-2
    assert acting.sum() > 1000
    ratio = curves["drag_fraction"][acting] / expected[acting]
    assert abs(np.median(ratio) - 1) < 1e-3 and np.percentile(np.abs(ratio - 1), 95) < 1e-2
    assert (curves["dlnL_dt"][acting] < 0).all()


def test_a_pair_sunk_to_the_center_does_not_jitter_into_passes():
    orbit = _zigzag_orbit([3.0, 0.3, 3.0, 1e-5, 3e-5, 1e-6, 4e-5, 2e-6, 1e-5])
    assert len(om.passes(orbit, CLOSE, OFF)) == 1
    orbit = sim.simulate_orbit(CLOSE, replace(BASE, friction="overlap"), until=30.0)  # sinks to r = 5e-9
    assert len(om.passes(orbit, CLOSE, BASE)) == 1


def test_small_wiggles_are_not_passes():
    orbit = _zigzag_orbit([3.0, 1.0, 1.0001, 0.99995, 1.0001, 0.9999, 2.0, 1.5])
    assert len(om.passes(orbit, CLOSE, OFF)) == 1  # only the deep one, at 0.9999


def test_passes_match_find_passes():
    orbit, result = _run(CLOSE, OFF)
    searched = [p["t"] for p in sim.find_passes(CLOSE, OFF)]
    for p in result["passes"]:
        if p["t"] <= 0:
            assert min(abs(p["t"] - s) for s in searched) < 2.5e-3


def test_sweep_gives_the_same_results_in_parallel():
    models = {"close": CLOSE, "fast": _with_speed(1.3)}
    configs = {"off": OFF, "overlap": replace(BASE, friction="overlap")}
    serial = om.sweep(models, configs, workers=1)
    parallel = om.sweep(models, configs, workers=2)
    assert sorted(serial) == sorted(parallel) == [(m, c) for m in models for c in configs]
    for key in serial:
        assert serial[key]["fate"] == parallel[key]["fate"]
        assert serial[key]["passes"] == parallel[key]["passes"]
    assert serial[("fast", "off")]["fate"] == "escaped"


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: om.energy(np.zeros((5, 7)) + 1, CLOSE, SimulatorConfig()), "inverse_square"),
        (lambda: om.sweep({"m": CLOSE}, {"c": SimulatorConfig()}), "inverse_square"),
        (lambda: om.sweep({"m": CLOSE}, {"c": OFF}, workers=0), "workers"),
        (lambda: om.fate(_zigzag_orbit([3.0, 1.0, 2.0]), CLOSE, OFF, merge_limit="edge"), "merge_limit"),
        (lambda: om.passes(np.zeros((5, 6)), CLOSE, OFF), "rows of"),
        (lambda: om.measure(_zigzag_orbit([3.0, 1.0, 2.0]), CLOSE, OFF, max_passes=0), "max_passes"),
    ],
)
def test_rejects_bad_input(call, message):
    with pytest.raises(ValueError, match=message):
        call()
