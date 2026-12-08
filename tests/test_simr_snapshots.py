"""Tests for snapshots in the SIMR workflow: one run of each model, looked at several times
(`sim.snapshots`, `sim.snapshot_times`, `img.snapshots` and the request's `snapshots` section)."""

import json

import pytest

# Skipped where the dependencies aren't installed, such as native Windows.
np = pytest.importorskip("numpy")
jspam = pytest.importorskip("jspam")

from galactic_tidal_constraints.simr import image_creator as img  # noqa: E402
from galactic_tidal_constraints.simr import simr  # noqa: E402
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

SMALL = {"n1": 20, "n2": 10, "start": -3.0}  # a fixed start, so every model has the same one
TIMES = [-3.0, -1.5, 0.0, 0.5]
BOTH = ["sim.snapshots", "sim.snapshot_times"]


def request(returned=(), saved=(), times=TIMES, simulator=SMALL, **sections):
    return {"run": {"return": list(returned), "save": list(saved)}, "simulator": simulator,
            "snapshots": {"times": times}, **sections}


def _never(*args, **kwargs):
    raise AssertionError("nothing should be simulated here")


# --- What comes back ---------------------------------------------------------------------------------


def test_snapshots_come_back_per_model_and_simulator():
    result = simr.run(MODELS, request(BOTH, simulator=[SMALL, {**SMALL, "seed": 1}]))
    assert result.data["sim.snapshots"].shape == result.data["sim.snapshot_times"].shape == (2, 2)
    for m, params in enumerate(MODELS):
        for s, config in enumerate(result.simulators):
            particles, snapshot_times = sim.simulate_snapshots(params, TIMES, config)
            stack, times = result.data["sim.snapshots"][m, s], result.data["sim.snapshot_times"][m, s]
            assert stack.shape == (4, 31, 6) and stack.dtype == np.float32
            assert times.shape == (4,) and times.dtype == np.float32
            np.testing.assert_array_equal(stack, particles.astype(np.float32))
            np.testing.assert_array_equal(times, snapshot_times.astype(np.float32))
    assert result.status["sim"].tolist() == [["ran", "ran"], ["ran", "ran"]]


def test_the_moment_at_now_is_the_runs_own_particles():
    result = simr.run(PARAMS, request(["sim.snapshots", "sim.particles"]))
    np.testing.assert_array_equal(result.data["sim.snapshots"][0, 0][2], result.data["sim.particles"][0, 0])


def test_both_items_come_from_one_run(monkeypatch):
    calls = []
    stack = simr.SIM_DATA["sim.snapshots"]
    monkeypatch.setitem(simr.SIM_DATA, "sim.snapshots", lambda *args: calls.append(args) or stack(*args))
    monkeypatch.setitem(simr.SIM_DATA, "sim.snapshot_times", _never)
    result = simr.run(PARAMS, request(BOTH))
    assert len(calls) == 1
    assert result.data["sim.snapshot_times"][0, 0].shape == (4,)


def test_the_times_alone_run_no_particle_stack(monkeypatch):
    with_stack = simr.run(PARAMS, request(BOTH)).data["sim.snapshot_times"][0, 0]
    monkeypatch.setitem(simr.SIM_DATA, "sim.snapshots", _never)
    alone = simr.run(PARAMS, request(["sim.snapshot_times"])).data["sim.snapshot_times"][0, 0]
    np.testing.assert_array_equal(alone, with_stack)
    np.testing.assert_allclose(alone, TIMES, atol=0.0021)


def test_a_time_before_the_start_fails_that_simulation_only():
    result = simr.run(PARAMS, request(BOTH, times=[-2.0, 0.0], simulator=[SMALL, {**SMALL, "start": -1.0}]))
    assert result.status["sim"].tolist() == [["ran", "failed"]]
    assert result.data["sim.snapshots"][0, 0].shape == (2, 31, 6)
    assert result.data["sim.snapshots"][0, 1] is None
    assert "not before the run's start" in result.errors["sim"][0, 1]


def test_snapshots_run_in_a_local_pool():
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    req = request(BOTH, simulator=[SMALL, {**SMALL, "seed": 1}])
    solo = simr.run(MODELS, req)
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        pooled = simr.run(MODELS, req, map=pool.map)
    for index in np.ndindex(2, 2):
        for item in BOTH:
            np.testing.assert_array_equal(pooled.data[item][index], solo.data[item][index])


# --- The request -------------------------------------------------------------------------------------


def test_the_config_records_the_times_and_runs_again():
    result = simr.run(PARAMS, request(["sim.snapshot_times"], times=[-1, 0]))
    assert result.config["snapshots"] == {"times": [-1.0, 0.0]}
    again = simr.run(PARAMS, json.loads(json.dumps(result.config)))
    np.testing.assert_array_equal(again.data["sim.snapshot_times"][0, 0], result.data["sim.snapshot_times"][0, 0])
    assert simr.run(PARAMS, {"simulator": SMALL}).config["snapshots"] is None


def test_a_snapshot_item_needs_the_section():
    for key in ("return", "save"):
        with pytest.raises(ValueError, match=f"run.{key} names .*sim.snapshots.* add a snapshots section"):
            simr.run(PARAMS, {"run": {key: ["sim.snapshots"]}})
    with pytest.raises(ValueError, match="add a snapshots section"):
        simr.run(PARAMS, {"run": {"return": ["sim.snapshot_times"]}, "snapshots": None})


@pytest.mark.parametrize("section, match", [
    ({"times": []}, "at least one time"),
    ({}, "at least one time"),
    ({"times": 0.0}, "at least one time"),
    ({"times": [0.0, -1.0]}, "increasing order"),
    ({"times": [0.0, float("nan")]}, r"snapshots.times\[1\] must be a finite number"),
    ({"times": [True]}, r"snapshots.times\[0\] must be a finite number"),
    ({"times": ["0"]}, r"snapshots.times\[0\] must be a finite number"),
    ({"times": [0.0, 30.5]}, "can't be later than 30"),
    ({"times": [0.0], "count": 3}, "unknown keys in snapshots"),
    ([0.0, 1.0], "snapshots must be a dict"),
])
def test_bad_snapshot_sections_are_errors_before_anything_runs(section, match, monkeypatch):
    for item in simr.SIM_DATA:
        monkeypatch.setitem(simr.SIM_DATA, item, _never)
    with pytest.raises(ValueError, match=match):
        simr.run(PARAMS, {"run": {"return": ["sim.snapshots"]}, "snapshots": section})


def test_a_numpy_array_of_times_is_accepted():
    result = simr.run(PARAMS, request(["sim.snapshot_times"], times=np.linspace(-3.0, 0.0, 4)))
    assert result.config["snapshots"] == {"times": [-3.0, -2.0, -1.0, 0.0]}


def test_snapshot_items_are_not_metric_or_derived_inputs_yet():
    with pytest.raises(ValueError, match="sim.snapshots can't be a metric input yet"):
        simr.run(PARAMS, request(sim_metrics=[{"method": "pca_shape", "inputs": ["sim.snapshots"]}]))
    with pytest.raises(ValueError, match="sim.snapshot_times can't be a derived entry's input yet"):
        simr.run(PARAMS, request(derived=[{"name": "win", "method": "recent_approach_cosine_window",
                                           "inputs": ["sim.snapshot_times"]}]))


# --- Saving and reuse --------------------------------------------------------------------------------


def test_saved_snapshots_are_listed_with_their_times(tmp_path):
    result = simr.run(MODELS, request(BOTH, saved=BOTH), output=tmp_path)
    for m, model_id in enumerate(result.ids):
        folder = tmp_path / f"model_{model_id}"
        entry = simr.load_model(folder)["simulations"]["sim_00"]
        assert entry["snapshots"] == {"times": TIMES}
        assert entry["files"] == {"sim.snapshots": "simulations/sim_00_snapshots.npy",
                                  "sim.snapshot_times": "simulations/sim_00_snapshot_times.npy"}
        saved = simr.load_simulation(folder, "sim_00")
        for item in BOTH:
            np.testing.assert_array_equal(saved[item], result.data[item][m, 0])
    assert simr.load_catalog(tmp_path)["runs"][0]["snapshots"] == {"times": TIMES}


def test_saved_snapshots_are_loaded_instead_of_computed(tmp_path, monkeypatch):
    first = simr.run(MODELS, request(BOTH, saved=BOTH), output=tmp_path)
    for item in simr.SIM_DATA:
        monkeypatch.setitem(simr.SIM_DATA, item, _never)
    again = simr.run(MODELS, request(BOTH, saved=BOTH), output=tmp_path)
    assert again.status["sim"].tolist() == [["reused"], ["reused"]]
    for m in range(2):
        for item in BOTH:
            np.testing.assert_array_equal(again.data[item][m, 0], first.data[item][m, 0])


def test_a_missing_snapshot_item_is_added_at_the_same_times(tmp_path):
    simr.run(PARAMS, request(saved=["sim.snapshot_times"]), output=tmp_path)
    result = simr.run(PARAMS, request(saved=BOTH), output=tmp_path)
    entry = simr.load_model(tmp_path / f"model_{result.ids[0]}")["simulations"]["sim_00"]
    assert sorted(entry["files"]) == ["sim.snapshot_times", "sim.snapshots"]
    assert entry["snapshots"] == {"times": TIMES}


def test_snapshots_saved_at_other_times_are_not_used_or_changed(tmp_path, caplog):
    first = simr.run(PARAMS, request(BOTH, saved=[*BOTH, "sim.particles"]), output=tmp_path)
    folder = tmp_path / f"model_{first.ids[0]}"
    other = [-2.0, 0.0]
    with caplog.at_level("WARNING", logger="galactic_tidal_constraints.simr.simr"):
        second = simr.run(PARAMS, request([*BOTH, "sim.particles"], saved=BOTH, times=other), output=tmp_path)
    assert "has snapshots saved at other times; not used or changed" in caplog.text
    # This run's own times come back, computed
    assert second.data["sim.snapshots"][0, 0].shape == (2, 31, 6)
    np.testing.assert_allclose(second.data["sim.snapshot_times"][0, 0], other, atol=0.0021)
    # The saved ones are as they were, and the simulation's other arrays are still reused
    entry = simr.load_model(folder)["simulations"]["sim_00"]
    assert entry["snapshots"] == {"times": TIMES}
    saved = simr.load_simulation(folder, "sim_00")
    np.testing.assert_array_equal(saved["sim.snapshots"], first.data["sim.snapshots"][0, 0])
    np.testing.assert_array_equal(second.data["sim.particles"][0, 0], saved["sim.particles"])


def test_a_run_without_snapshots_leaves_saved_ones_alone(tmp_path, monkeypatch):
    first = simr.run(PARAMS, request(saved=[*BOTH, "sim.particles"]), output=tmp_path)
    for item in simr.SIM_DATA:
        monkeypatch.setitem(simr.SIM_DATA, item, _never)
    plain = {"run": {"return": ["sim.particles"]}, "simulator": SMALL}
    again = simr.run(PARAMS, plain, output=tmp_path)
    assert again.status["sim"].tolist() == [["reused"]]
    entry = simr.load_model(tmp_path / f"model_{first.ids[0]}")["simulations"]["sim_00"]
    assert entry["snapshots"] == {"times": TIMES} and "sim.snapshots" in entry["files"]


# --- Planning ----------------------------------------------------------------------------------------


def test_a_plan_counts_the_stacks_exactly(monkeypatch):
    for item in simr.SIM_DATA:
        monkeypatch.setitem(simr.SIM_DATA, item, _never)
    plan = simr.plan(MODELS, request(BOTH, saved=["sim.snapshots"], simulator=[SMALL, {**SMALL, "n1": 50}]))
    assert plan["snapshot_times"] == TIMES
    assert plan["sim_items"] == BOTH
    items = plan["return"]["items"]
    assert items["sim.snapshots"] == {"arrays": 4, "bytes": 2 * 4 * (31 + 61) * 6 * 4, "upper_bound": False}
    assert items["sim.snapshot_times"] == {"arrays": 4, "bytes": 4 * 4 * 4, "upper_bound": False}
    assert plan["save"]["bytes"] == items["sim.snapshots"]["bytes"]
    assert simr.plan(MODELS, {"simulator": SMALL})["snapshot_times"] is None


def test_the_sizes_match_what_a_run_returns():
    req = request(BOTH)
    plan, result = simr.plan(MODELS, req), simr.run(MODELS, req)
    for item in BOTH:
        assert plan["return"]["items"][item]["bytes"] == sum(cell.nbytes for cell in result.data[item].flat)


def test_the_time_counts_a_snapshot_run_to_its_last_time():
    speed = {"seconds_per_particle_step": 1e-7, "seconds_per_orbit": 0.0}
    particles = 31

    def steps(req, how="worst"):
        return simr.plan(MODELS, req, time=how, speed=speed)["time"]["particle_steps"]

    # A fixed start at -3: 3000 steps to now, and 500 more to the last time
    assert steps(request(["sim.snapshots"])) == 2 * particles * 3500
    assert steps(request(["sim.snapshots", "sim.particles"])) == 2 * particles * (3500 + 3000)
    assert steps(request(["sim.snapshots"], times=[-2.0, -1.0])) == 2 * particles * 2000
    assert steps(request(["sim.snapshot_times"])) == 0  # the times alone run no particles worth counting
    # A start that depends on the model: the worst case is from -30, the exact one from its real start
    found = request(["sim.snapshots"], simulator={"n1": 20, "n2": 10})
    assert steps(found) == 2 * particles * 30_502
    exact = sum(round((0.5 - sim.get_timing(params, SimulatorConfig(n1=20, n2=10))["t_start"]) / 0.001)
                for params in MODELS)
    assert steps(found, "exact") == particles * exact


# --- Images of each moment ---------------------------------------------------------------------------

IMAGES = [{"width": 48, "height": 32, "primary_center": [12, 16], "secondary_center": [36, 16]},
          {"width": 24, "height": 24, "primary_center": [6, 12], "secondary_center": [18, 12], "blur_sigma": 1.0}]


def test_an_image_per_moment_comes_back_per_image_entry():
    result = simr.run(MODELS, request(["img.snapshots", "sim.snapshots"], image=IMAGES))
    assert result.data["img.snapshots"].shape == (2, 1, 2)
    for m, params in enumerate(MODELS):
        for i, image_config in enumerate(result.images):
            images = result.data["img.snapshots"][m, 0, i]
            assert images.shape == (4, image_config.height, image_config.width) and images.dtype == np.float32
            expected = img.create_snapshot_images(result.data["sim.snapshots"][m, 0], params, 20, 10, image_config)
            np.testing.assert_array_equal(images, expected)
            assert images.max() == 1.0 and images.min() >= 0.0
    assert (result.status["img"] == "ran").all()


def test_the_image_at_now_is_the_model_image():
    result = simr.run(PARAMS, request(["img.snapshots", "img.model"], image=IMAGES))
    for i in range(2):
        np.testing.assert_array_equal(result.data["img.snapshots"][0, 0, i][2], result.data["img.model"][0, 0, i])


def test_images_alone_are_saved_without_the_particles(tmp_path, monkeypatch):
    first = simr.run(MODELS, request(["img.snapshots"], saved=["img.snapshots"], image=IMAGES), output=tmp_path)
    for m, model_id in enumerate(first.ids):
        folder = tmp_path / f"model_{model_id}"
        assert sorted(p.name for p in folder.rglob("*.npy")) == ["sim_00_img_0000_snapshots.npy",
                                                                 "sim_00_img_0001_snapshots.npy"]
        record = simr.load_model(folder)
        assert record["simulations"]["sim_00"]["files"] == {}
        assert record["simulations"]["sim_00"]["snapshots"] == {"times": TIMES}
        assert record["images"]["img_0001"]["files"] == {
            "sim_00": {"img.snapshots": "images/sim_00_img_0001_snapshots.npy"}}
        saved = simr.load_images(folder, items="img.snapshots")
        for i in range(2):
            np.testing.assert_array_equal(saved["sim_00", f"img_000{i}", "img.snapshots"],
                                          first.data["img.snapshots"][m, 0, i])
    # The same request again loads the images: no simulation runs to make them
    for item in simr.SIM_DATA:
        monkeypatch.setitem(simr.SIM_DATA, item, _never)
    again = simr.run(MODELS, request(["img.snapshots"], saved=["img.snapshots"], image=IMAGES), output=tmp_path)
    assert (again.status["img"] == "reused").all() and (again.status["sim"] == "reused").all()
    np.testing.assert_array_equal(again.data["img.snapshots"][1, 0, 1], first.data["img.snapshots"][1, 0, 1])


def test_saved_snapshots_make_the_images_without_a_new_run(tmp_path, monkeypatch):
    simr.run(PARAMS, request(saved=["sim.snapshots"]), output=tmp_path)
    for item in simr.SIM_DATA:
        monkeypatch.setitem(simr.SIM_DATA, item, _never)
    result = simr.run(PARAMS, request(["img.snapshots"], saved=["img.snapshots"], image=IMAGES[0]), output=tmp_path)
    assert result.status["img"].tolist() == [[["ran"]]] and result.status["sim"].tolist() == [["reused"]]
    assert result.data["img.snapshots"][0, 0, 0].shape == (4, 32, 48)


def test_images_saved_at_other_times_are_not_used_or_changed(tmp_path, caplog):
    first = simr.run(PARAMS, request(["img.snapshots"], saved=["img.snapshots", "img.model"], image=IMAGES[0]),
                     output=tmp_path)
    folder = tmp_path / f"model_{first.ids[0]}"
    with caplog.at_level("WARNING", logger="galactic_tidal_constraints.simr.simr"):
        second = simr.run(PARAMS, request(["img.snapshots", "img.model"], saved=["img.snapshots"], times=[-2.0, 0.0],
                                          image=IMAGES[0]), output=tmp_path)
    assert "has snapshots saved at other times; not used or changed" in caplog.text
    assert second.data["img.snapshots"][0, 0, 0].shape == (2, 32, 48)  # this run's own, computed
    saved = simr.load_images(folder)
    np.testing.assert_array_equal(saved["sim_00", "img_0000", "img.snapshots"], first.data["img.snapshots"][0, 0, 0])
    np.testing.assert_array_equal(second.data["img.model"][0, 0, 0], saved["sim_00", "img_0000", "img.model"])
    assert simr.load_model(folder)["simulations"]["sim_00"]["snapshots"] == {"times": TIMES}


def test_the_image_stack_needs_the_section_and_is_no_metric_input_yet():
    with pytest.raises(ValueError, match="run.save names .*img.snapshots.* add a snapshots section"):
        simr.run(PARAMS, {"run": {"save": ["img.snapshots"]}})
    entry = {"method": "absolute_difference", "inputs": ["img.snapshots", "img.unperturbed"]}
    for section in ("img_metrics", "sim_metrics"):
        with pytest.raises(ValueError, match="img.snapshots can't be a metric input yet"):
            simr.run(PARAMS, request(**{section: [entry]}))
    with pytest.raises(ValueError, match="img.snapshots can't be a derived entry's input yet"):
        simr.run(PARAMS, request(derived=[{"name": "edges", "method": "detect_edges", "inputs": ["img.snapshots"]}]))


def test_a_plan_counts_the_image_stacks_and_their_run(monkeypatch):
    for item in simr.SIM_DATA:
        monkeypatch.setitem(simr.SIM_DATA, item, _never)
    speed = {"seconds_per_particle_step": 1e-7, "seconds_per_orbit": 0.0}
    plan = simr.plan(MODELS, request(["img.snapshots"], saved=["img.snapshots"], image=IMAGES), time="worst",
                     speed=speed)
    assert plan["sim_items"] == ["sim.snapshots"] and plan["image_items"] == ["img.snapshots"]
    expected = {"arrays": 4, "bytes": 2 * 4 * (48 * 32 + 24 * 24) * 4, "upper_bound": False}
    assert plan["return"]["items"]["img.snapshots"] == plan["save"]["items"]["img.snapshots"] == expected
    assert plan["time"]["particle_steps"] == 2 * 31 * 3500  # one run per model, to the last time
