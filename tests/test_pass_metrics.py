"""Tests for the tidal predictors as `simr` metrics (CHAR-0 steps 10c and 10c2). The math is tested in
test_encounter_analysis.py; here, that the metrics lay it out faithfully and that a run records them."""

import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
jspam = pytest.importorskip("jspam")

from galactic_tidal_constraints import encounter_analysis as ea  # noqa: E402
from galactic_tidal_constraints.simr import metrics, simr  # noqa: E402
from galactic_tidal_constraints.simr import simulation as sim  # noqa: E402
from galactic_tidal_constraints.simr.simulation import SimulatorConfig  # noqa: E402

# Model SDSS 587722984435351614 (as in test_simr.py), an ordinary bound pair, and one still on its first approach.
PARAMS = np.array(
    [-9.93853, -4.5805, 15.43348, -1.54025, -2.97899, 4.69234, 34.41671, 29.49607, 2.97913, 4.2501,
     301.0, 35.5, 310.80745, 321.98757]
)  # fmt: skip
NO_PASS = PARAMS.copy()
NO_PASS[3:6] *= -3
CONFIG = SimulatorConfig(lnl=0.001, normalization="wallin", heat_mode="wallin", far_force="inverse_square")
SIMULATOR = {"lnl": 0.001, "normalization": "wallin", "heat_mode": "wallin", "far_force": "inverse_square"}
PREDICTORS = {"method": "pass_predictors", "inputs": ["sim.model"]}


def test_every_value_is_the_encounter_analysis_one():
    found = metrics.compute("pass_predictors", [PARAMS], config=CONFIG)
    moca, rotation, t_moca = ea.to_moca_model(PARAMS, CONFIG)
    direct = ea.predictors(moca, CONFIG)
    for name, value in direct["orbit"].items():
        assert found[name] == value, name
    for n in (1, 2):
        for name, value in direct[f"disk{n}"].items():
            assert found[f"disk{n}_{name}"] == value, (n, name)
    turns = ea.turns_since_moca(moca, -t_moca, CONFIG)
    views = ea.viewing_angles(moca, rotation.T)
    assert found["time_since_moca"] == -t_moca > 0
    assert (found["disk1_turns"], found["disk2_turns"]) == turns
    assert (found["view_orbit"], found["disk1_view"], found["disk2_view"]) == (views["orbit"], views["disk1"], views["disk2"])


def test_the_declaration_covers_exactly_what_comes_back():
    method = metrics.METHODS["pass_predictors"]
    assert method.needs_config and method.inputs == ("model",)
    assert set(method.scalar_outputs) == set(method.outputs)  # every one can be selected


def test_the_disks_use_their_own_galaxy():
    found = metrics.compute("pass_predictors", [PARAMS], config=CONFIG)
    assert found["disk1_felt_mass"] == pytest.approx(PARAMS[7] / found["disk1_mass_inside"])
    assert found["disk2_felt_mass"] == pytest.approx(PARAMS[6] / found["disk2_mass_inside"])
    assert found["disk1_reach"] == pytest.approx(found["moca_distance"] / PARAMS[8])
    assert found["disk2_reach"] == pytest.approx(found["moca_distance"] / PARAMS[9])


def test_swapping_the_galaxies_swaps_the_disks():
    swapped = PARAMS.copy()
    swapped[:6] *= -1
    swapped[[6, 7, 8, 9, 10, 11, 12, 13]] = PARAMS[[7, 6, 9, 8, 11, 10, 13, 12]]
    found = metrics.compute("pass_predictors", [PARAMS], config=CONFIG)
    other = metrics.compute("pass_predictors", [swapped], config=CONFIG)
    for name in ("tilt", "P", "S", "reach", "felt_mass", "speed_match", "in_plane_share", "view", "turns"):
        assert other[f"disk1_{name}"] == pytest.approx(found[f"disk2_{name}"], rel=1e-4), name
        assert other[f"disk2_{name}"] == pytest.approx(found[f"disk1_{name}"], rel=1e-4), name
    assert other["moca_distance"] == pytest.approx(found["moca_distance"], rel=1e-4)


def test_in_plane_share_at_its_two_ends():
    speed = ea.parabolic_speed(1.545, 2.108, 2.108, CONFIG)
    flat = ea.predictors(ea.moca_model(1.545, speed, 2.108, 2.108, 0.77, 0.77), CONFIG)["disk1"]
    square = ea.predictors(ea.moca_model(1.545, speed, 2.108, 2.108, 0.77, 0.77, tilt1=90.0, turn1=0.0), CONFIG)["disk1"]
    assert flat["in_plane_share"] == 1.0 and square["in_plane_share"] == pytest.approx(0.0, abs=1e-12)


def test_a_run_records_them_and_load_metrics_gives_them_back(tmp_path):
    request = {"simulator": SIMULATOR, "sim_metrics": PREDICTORS}
    result = simr.run(PARAMS[None], request, output=tmp_path)
    assert result.status["sim_metrics"][0, 0, 0] == "ran"
    loaded = simr.load_metrics(tmp_path)["sim_metrics"][0, 0, 0]
    assert loaded == pytest.approx(metrics.compute("pass_predictors", [PARAMS], config=CONFIG))


def test_a_run_simulates_nothing_for_them(monkeypatch):
    for name in simr.SIM_DATA:
        monkeypatch.setitem(simr.SIM_DATA, name, lambda *args, **kwargs: pytest.fail("simulated"))
    assert simr.run(PARAMS[None], {"simulator": SIMULATOR, "sim_metrics": PREDICTORS}).sim_metrics[0, 0, 0]["disk1_P"] > 0


def test_select_can_feed_a_composite():
    entry = {**PREDICTORS, "select": "disk1_S"}
    result = simr.run(PARAMS[None], {"simulator": SIMULATOR, "sim_metrics": entry, "composite": {}})
    assert result.sim_metrics[0, 0, 0] == pytest.approx(result.composite[0])


def test_a_model_with_no_pass_is_a_failed_cell_and_the_run_carries_on():
    result = simr.run(np.stack([NO_PASS, PARAMS]), {"simulator": SIMULATOR, "sim_metrics": PREDICTORS})
    assert result.status["sim_metrics"][0, 0, 0] == "failed" and "no moca" in result.errors["sim_metrics"][0, 0, 0]
    assert result.status["sim_metrics"][1, 0, 0] == "ran" and result.sim_metrics[1, 0, 0]["disk2_P"] > 0


def test_importing_the_metrics_or_the_helper_first_makes_no_loop():
    for module in ("galactic_tidal_constraints.simr.metrics", "galactic_tidal_constraints.encounter_analysis",
                   "galactic_tidal_constraints.simr.simr", "galactic_tidal_constraints.tng"):
        done = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True)
        assert done.returncode == 0, (module, done.stderr)


def test_a_model_exactly_at_its_moca_is_a_failed_cell():
    """`find_moca` looks backward from the model's moment, and a moca model's pass is at that moment."""
    moca, _, _ = ea.to_moca_model(PARAMS, CONFIG)
    with pytest.raises(ValueError, match="no moca"):
        metrics.compute("pass_predictors", [moca], config=CONFIG)


# --- through_disk ------------------------------------------------------------------------------------------

MASS, RADIUS = 2.108, 0.7725
THROUGH = {"method": "through_disk", "inputs": ["sim.model"]}


def _ideal(tilt: float = 0.0, turn: float = 0.0, reach: float = 0.5) -> np.ndarray:
    """A parabolic pass of two equal galaxies, with only disk 1 possibly off the orbit plane."""
    d = reach * RADIUS
    return ea.moca_model(d, ea.parabolic_speed(d, MASS, MASS, CONFIG), MASS, MASS, RADIUS, RADIUS, tilt1=tilt, turn1=turn)


def test_a_square_disk_with_the_pass_going_through_it_crosses_at_the_moca():
    disk = ea.through_disk(_ideal(tilt=90.0, turn=90.0), CONFIG)["disk1"]
    assert disk["crossing"] == pytest.approx(0.5, abs=1e-3)
    assert disk["crosses"] == disk["through"] == 1.0
    assert disk["height"] == pytest.approx(0.0, abs=1e-12)


def test_a_square_disk_facing_the_companion_is_crossed_outside_it():
    disk = ea.through_disk(_ideal(tilt=90.0, turn=0.0), CONFIG)["disk1"]
    assert disk["crossing"] == pytest.approx(1.49, abs=0.01)  # step 7a's measured value
    assert disk["crosses"] == 1.0 and disk["through"] == 0.0  # so over the disk: reach 0.5, not through
    assert disk["height"] == pytest.approx(0.5, rel=1e-12)


def test_a_flat_disk_is_never_crossed():
    for tilt in (0.0, 180.0):
        disk = ea.through_disk(_ideal(tilt=tilt), CONFIG)["disk1"]
        assert disk["crossing"] == ea.NO_CROSSING
        assert disk["crosses"] == disk["through"] == 0.0 and disk["height"] == pytest.approx(0.0, abs=1e-12)


def test_crossing_is_never_inside_the_closest_approach():
    rng = np.random.default_rng(3)
    for _ in range(25):
        moca = _ideal(tilt=rng.uniform(1, 179), turn=rng.uniform(0, 360), reach=rng.uniform(0.2, 3))
        found = ea.through_disk(moca, CONFIG)["disk1"]
        reach = ea.moca_values(moca)["moca_distance"] / RADIUS
        assert found["crossing"] >= reach - 2e-3 and found["height"] <= reach + 1e-12


def test_strength_at_pass_uses_the_mass_inside_the_moca_distance():
    d = 0.5 * RADIUS
    found = ea.through_disk(_ideal(), CONFIG)["disk1"]
    assert found["strength_at_pass"] == pytest.approx(MASS / float(ea.mass_inside(d, MASS, CONFIG, 1)))


def test_the_metric_is_the_function_laid_out_flat():
    found = metrics.compute("through_disk", [PARAMS], config=CONFIG)
    direct = ea.through_disk(ea.to_moca_model(PARAMS, CONFIG)[0], CONFIG)
    assert found == {f"disk{n}_{name}": direct[f"disk{n}"][name] for n in (1, 2) for name in ea.THROUGH_DISK}
    assert set(found) == set(metrics.METHODS["through_disk"].outputs)


def test_through_a_run_and_back_with_no_crossing_as_a_number(tmp_path):
    flat = ea.to_moca_model(PARAMS, CONFIG)[0]
    flat[[10, 11, 12, 13]] = 0.0  # both disks flat in the orbit's plane, the model an observed moment after its moca
    flat = ea.model_at(flat, 1.0, CONFIG)
    result = simr.run(np.stack([PARAMS, flat]), {"simulator": SIMULATOR, "sim_metrics": THROUGH}, output=tmp_path)
    assert result.status["sim_metrics"][:, 0, 0].tolist() == ["ran", "ran"]
    loaded = simr.load_metrics(tmp_path)["sim_metrics"]
    assert loaded[0, 0, 0] == pytest.approx(metrics.compute("through_disk", [PARAMS], config=CONFIG))
    assert loaded[1, 0, 0]["disk1_crossing"] == ea.NO_CROSSING and loaded[1, 0, 0]["disk1_crosses"] == 0.0


def test_a_model_with_no_pass_is_a_failed_cell_here_too():
    result = simr.run(NO_PASS[None], {"simulator": SIMULATOR, "sim_metrics": THROUGH})
    assert result.status["sim_metrics"][0, 0, 0] == "failed"
