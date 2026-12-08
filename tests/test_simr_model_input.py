"""Tests for `sim.model` and `needs_config` (CHAR-0 step 10b): a metric that reads a simulation's 14 inputs
and its simulator settings, and so needs nothing simulated."""

import json
import multiprocessing

import pytest

np = pytest.importorskip("numpy")
jspam = pytest.importorskip("jspam")

from galactic_tidal_constraints.simr import metrics, simr  # noqa: E402
from galactic_tidal_constraints.simr import simulation as sim  # noqa: E402
from galactic_tidal_constraints.simr.simulation import SimulatorConfig  # noqa: E402

# Model SDSS 587722984435351614 (as in test_simr.py) and a second, heavier secondary.
PARAMS = np.array(
    [-9.93853, -4.5805, 15.43348, -1.54025, -2.97899, 4.69234, 34.41671, 29.49607, 2.97913, 4.2501,
     301.0, 35.5, 310.80745, 321.98757]
)  # fmt: skip
HEAVIER = PARAMS.copy()
HEAVIER[sim.PARAM_INDEX["mass2"]] *= 2
MODELS = np.stack([PARAMS, HEAVIER])
SIMULATORS = [{"n1": 20, "n2": 10, "lnl": 0.001}, {"n1": 20, "n2": 10, "lnl": 0.002}]


def _model_and_settings(model, config):
    """A test method: one number from the model and one from the settings."""
    return {"mass2": float(model[sim.PARAM_INDEX["mass2"]]), "lnl": float(config.lnl)}


def _model_only(model):
    """A test method that needs no settings."""
    return float(model[sim.PARAM_INDEX["mass1"]])


def _image_and_model(image, model):
    """A test method that reads an image and the model."""
    return float(model[sim.PARAM_INDEX["mass1"]])


@pytest.fixture(scope="module", autouse=True)
def _test_methods():
    """Register the test methods for this file only, so the metrics table stays the real one elsewhere."""
    metrics.metric("descriptive", ["model"], outputs={"mass2": (), "lnl": ()}, needs_config=True)(_model_and_settings)
    metrics.metric("scalar", ["model"], best="low", range=(0.0, np.inf))(_model_only)
    metrics.metric("scalar", ["image", "model"], best="low", range=(0.0, np.inf))(_image_and_model)
    yield
    for name in ("_model_and_settings", "_model_only", "_image_and_model"):
        del metrics.METHODS[name]


REQUEST = {"simulator": SIMULATORS, "sim_metrics": {"method": "_model_and_settings", "inputs": ["sim.model"]}}


def _fails_if_simulated(*args, **kwargs):
    raise AssertionError("simulated, for a metric that only reads the model")


def _check_cells(result):
    for m, mass2 in enumerate(MODELS[:, sim.PARAM_INDEX["mass2"]]):
        for s, simulator in enumerate(SIMULATORS):
            assert result.status["sim_metrics"][m, s, 0] == "ran"
            assert result.sim_metrics[m, s, 0] == {"mass2": pytest.approx(mass2), "lnl": pytest.approx(simulator["lnl"])}


def test_each_cell_gets_its_own_model_and_its_own_settings():
    _check_cells(simr.run(MODELS, REQUEST))


def test_a_pool_gets_them_too_with_one_task_per_simulation():
    with multiprocessing.get_context("fork").Pool(2) as pool:
        _check_cells(simr.run(MODELS, REQUEST, map=pool.map))


def test_a_saved_run_gets_them_too_with_one_task_per_model(tmp_path):
    request = {**REQUEST, "run": {"save": ["sim.search_orbit"]}}
    _check_cells(simr.run(MODELS, request, output=tmp_path))


def test_reading_the_model_simulates_nothing(monkeypatch):
    for name in simr.SIM_DATA:
        monkeypatch.setitem(simr.SIM_DATA, name, _fails_if_simulated)
    _check_cells(simr.run(MODELS, REQUEST))


def test_the_plan_counts_no_simulations_so_the_time_cap_passes_it():
    assert simr.plan(MODELS, REQUEST)["simulations"] == 0
    simr.run(MODELS, {**REQUEST, "run": {"max_hours": 1e-9}})


def test_the_values_reach_the_catalog_and_load_metrics(tmp_path):
    simr.run(MODELS, REQUEST, output=tmp_path)
    loaded = simr.load_metrics(tmp_path)["sim_metrics"]
    assert loaded[1, 1, 0]["mass2"] == pytest.approx(HEAVIER[sim.PARAM_INDEX["mass2"]])
    assert loaded[1, 1, 0]["lnl"] == pytest.approx(0.002)


def test_select_and_a_metric_without_settings():
    request = {"simulator": SIMULATORS[0], "sim_metrics": [
        {"method": "_model_and_settings", "inputs": ["sim.model"], "select": "lnl"},
        {"method": "_model_only", "inputs": ["sim.model"]},
    ]}
    result = simr.run(MODELS, request)
    assert result.sim_metrics[0, 0, 0] == pytest.approx(0.001)
    assert result.sim_metrics[0, 0, 1] == pytest.approx(PARAMS[sim.PARAM_INDEX["mass1"]])


def test_an_image_metric_can_read_the_model_beside_an_image():
    request = {"simulator": {"n1": 20, "n2": 10}, "image": {"height": 8, "width": 8},
               "img_metrics": {"method": "_image_and_model", "inputs": ["img.model", "sim.model"]}}
    assert simr.run(PARAMS[None], request).img_metrics[0, 0, 0, 0] == pytest.approx(PARAMS[sim.PARAM_INDEX["mass1"]])


@pytest.mark.parametrize("section", ["return", "save"])
def test_sim_model_is_not_something_to_return_or_save(section, tmp_path):
    with pytest.raises(ValueError, match="sim.model"):
        simr.run(MODELS, {"simulator": SIMULATORS[0], "run": {section: ["sim.model"]}}, output=tmp_path)


def test_a_method_that_takes_an_orbit_refuses_the_model():
    entry = {"method": "closest_approach", "inputs": ["sim.model"]}
    with pytest.raises(ValueError, match="takes a orbit here, but sim.model is a model"):
        simr.run(MODELS, {"simulator": SIMULATORS[0], "sim_metrics": entry})


def test_a_method_that_takes_the_model_refuses_an_orbit():
    entry = {"method": "_model_only", "inputs": ["sim.search_orbit"]}
    with pytest.raises(ValueError, match="takes a model here"):
        simr.run(MODELS, {"simulator": SIMULATORS[0], "sim_metrics": entry})


def test_compute_checks_the_shape_and_needs_the_config():
    with pytest.raises(ValueError, match="must be a 'model' array"):
        metrics.compute("_model_only", [np.zeros(13)])
    with pytest.raises(ValueError, match="needs the simulation's config"):
        metrics.compute("_model_and_settings", [PARAMS])
    found = metrics.compute("_model_and_settings", [PARAMS], config=SimulatorConfig(lnl=0.5))
    assert found["lnl"] == 0.5


def test_other_methods_ignore_a_config():
    assert metrics.compute("_model_only", [PARAMS], config=SimulatorConfig()) == PARAMS[sim.PARAM_INDEX["mass1"]]


def test_the_table_is_json_ready_and_says_who_needs_a_config():
    table = json.loads(json.dumps(metrics.table(), default=float))
    assert table["_model_and_settings"]["needs_config"] is True
    assert table["closest_approach"]["needs_config"] is False
    assert table["_model_and_settings"]["inputs"] == ["model"]
