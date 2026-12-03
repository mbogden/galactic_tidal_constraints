"""Tests for the encounter helper (encounter_analysis.py): frames, clocks and the moca."""

from dataclasses import replace

import pytest

# Skipped where the dependencies aren't installed, such as native Windows.
np = pytest.importorskip("numpy")
pytest.importorskip("jspam")

from galactic_tidal_constraints import encounter_analysis as ea  # noqa: E402
from galactic_tidal_constraints import tng  # noqa: E402
from galactic_tidal_constraints.simr import simulation as sim  # noqa: E402
from galactic_tidal_constraints.simr.simulation import PARAM_INDEX, SimulatorConfig  # noqa: E402

# Model SDSS 587722984435351614 (the simulator tests' model): a bound pair, last pass near t = -2.9.
MODEL = np.array([-9.93853, -4.5805, 15.43348, -1.54025, -2.97899, 4.69234, 34.41671, 29.49607, 2.97913, 4.2501,
                  301.0, 35.5, 310.80745, 321.98757])
# The same pair moving twice as fast: not bound, so it has one pass and none before it.
FAST = MODEL * np.array([1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1.0])
CONFIG = SimulatorConfig()
TILT = np.array([[1.0, 0, 0], [0, 0.6, -0.8], [0, 0.8, 0.6]]) @ np.array([[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1.0]])


def spins(model):
    """Each disk's spin direction, from a model's angles."""
    return np.array([ea.spin_direction(model[PARAM_INDEX[f"phi{n}"]], model[PARAM_INDEX[f"theta{n}"]])
                     for n in (1, 2)])


# --- Frames ------------------------------------------------------------------------------------------


def test_orbit_frame_rotation_puts_the_secondary_on_x_and_the_orbit_in_the_plane():
    turn = ea.orbit_frame_rotation(MODEL[:3], MODEL[3:6])
    assert turn @ turn.T == pytest.approx(np.eye(3), abs=1e-12) and np.linalg.det(turn) == pytest.approx(1.0)
    assert MODEL[:3] @ turn.T == pytest.approx([np.linalg.norm(MODEL[:3]), 0, 0], abs=1e-12)
    assert (MODEL[3:6] @ turn.T)[2] == pytest.approx(0, abs=1e-12)
    assert (np.cross(MODEL[:3], MODEL[3:6]) @ turn.T)[2] > 0  # counter-clockwise seen from +z


def test_tng_uses_the_helpers_functions():
    assert tng.orbit_frame_rotation is ea.orbit_frame_rotation
    assert tng.disk_angles is ea.disk_angles


@pytest.mark.parametrize("phi, theta", [(0.0, 0.0), (35.5, 90.0), (301.0, 47.0), (120.0, 180.0), (359.0, 1.0)])
def test_spin_direction_is_the_inverse_of_disk_angles(phi, theta):
    spin = ea.spin_direction(phi, theta)
    assert np.linalg.norm(spin) == pytest.approx(1.0)
    flat = theta in (0.0, 180.0)  # a spin along z has no phi; it comes back as 0
    assert ea.disk_angles(spin) == pytest.approx((0.0 if flat else phi, theta), abs=1e-9)


def test_rotate_model_turns_the_centers_and_the_spins():
    turned = ea.rotate_model(MODEL, TILT)
    assert turned[:3] == pytest.approx(MODEL[:3] @ TILT.T) and turned[3:6] == pytest.approx(MODEL[3:6] @ TILT.T)
    assert turned[6:10] == pytest.approx(MODEL[6:10])  # masses and sizes
    assert spins(turned) == pytest.approx(spins(MODEL) @ TILT.T, abs=1e-12)
    for n in (1, 2):
        assert 0 <= turned[PARAM_INDEX[f"phi{n}"]] < 360 and 0 <= turned[PARAM_INDEX[f"theta{n}"]] <= 180


def test_rotate_model_there_and_back():
    back = ea.rotate_model(ea.rotate_model(MODEL, TILT), TILT.T)
    assert back[:10] == pytest.approx(MODEL[:10], abs=1e-12)
    # MODEL's own angles are outside SPAM's ranges (theta past 180), so they come back as the same spins
    assert spins(back) == pytest.approx(spins(MODEL), abs=1e-12)
    in_range = ea.rotate_model(MODEL, np.eye(3))
    assert ea.rotate_model(ea.rotate_model(in_range, TILT), TILT.T) == pytest.approx(in_range, abs=1e-9)


def test_a_rotated_models_run_is_the_same_run_rotated():
    turned = ea.rotate_model(MODEL, TILT)
    orbit, turned_orbit = sim.simulate_orbit(MODEL, CONFIG), sim.simulate_orbit(turned, CONFIG)
    assert turned_orbit[:, :3] == pytest.approx(orbit[:, :3] @ TILT.T, abs=1e-9)
    assert turned_orbit[:, 3:6] == pytest.approx(orbit[:, 3:6] @ TILT.T, abs=1e-9)
    assert turned_orbit[:, 6] == pytest.approx(orbit[:, 6], abs=1e-12)
    # The disks SPAM lays down turn the same way: each one's spin, measured from its particles
    config = replace(CONFIG, n1=200, n2=200)

    def measured(model):
        state = sim.initial_state(model, config)
        out = []
        for disk, center in ((state[:200], np.zeros(6)), (state[200:400], state[-1])):
            spin = np.cross(disk[:, :3] - center[:3], disk[:, 3:6] - center[3:6]).sum(axis=0)
            out.append(spin / np.linalg.norm(spin))
        return np.array(out)

    assert measured(turned) == pytest.approx(measured(MODEL) @ TILT.T, abs=1e-9)
    assert measured(MODEL) == pytest.approx(spins(MODEL), abs=1e-9)


@pytest.mark.parametrize("matrix", [np.eye(3)[:2], 2 * np.eye(3), np.diag([1.0, 1.0, -1.0]), np.ones((3, 3))])
def test_rotate_model_refuses_what_isnt_a_rotation(matrix):
    with pytest.raises(ValueError, match="rotation matrix"):
        ea.rotate_model(MODEL, matrix)


def test_a_model_is_14_values():
    with pytest.raises(ValueError, match="14 values"):
        ea.rotate_model(MODEL[:6], np.eye(3))
    with pytest.raises(ValueError, match="14 values"):
        ea.model_at(MODEL[:6], -1.0)


# --- Clocks ------------------------------------------------------------------------------------------


def test_model_at_time_0_is_the_model():
    moved = ea.model_at(MODEL, 0.0, CONFIG)
    np.testing.assert_array_equal(moved, MODEL)
    assert moved is not MODEL


def test_model_at_an_earlier_time_lies_on_the_backward_path_and_shares_its_history():
    path = sim.search_orbit(MODEL, CONFIG)
    earlier = ea.model_at(MODEL, -1.0, CONFIG)
    np.testing.assert_array_equal(earlier[:6], path[1000, :6])
    np.testing.assert_array_equal(earlier[6:], MODEL[6:])  # the galaxies and the disk angles don't move
    # Traced back from there, SPAM follows the very same path
    np.testing.assert_array_equal(sim.search_orbit(earlier, CONFIG)[:5000, :6], path[1000:6000, :6])


def test_model_at_a_later_time_carries_the_run_on():
    later = ea.model_at(MODEL, 1.5, CONFIG)
    orbit = sim.simulate_orbit(MODEL, CONFIG, until=1.6)
    here = int(np.argmin(np.abs(orbit[:, :6] - MODEL[:6]).max(axis=1)))  # the row that holds the model
    assert orbit[here, :6] == pytest.approx(MODEL[:6], abs=1e-9)
    assert later[:6] == pytest.approx(orbit[here + 1500, :6], abs=1e-9)  # a full run's path, carried on
    assert np.linalg.norm(later[:3] - MODEL[:3]) > 1.0


def test_model_at_a_later_time_doesnt_depend_on_the_start():
    later = ea.model_at(MODEL, 1.5, CONFIG)
    for start in ("wallin", -3.0, -0.5):
        np.testing.assert_array_equal(ea.model_at(MODEL, 1.5, replace(CONFIG, start=start)), later)
    # A model with no pass to start from still has a later time
    before = ea.model_at(FAST, ea.find_moca(FAST, CONFIG)["t"] - 1.0, CONFIG)
    assert np.isfinite(ea.model_at(before, 0.5, replace(CONFIG, no_pass="error"))).all()


@pytest.mark.parametrize("t", [-5.0, -3.0, -1.0, 1.0, 3.0])
@pytest.mark.parametrize("start", ["pass", "wallin", -8.0004])
def test_model_at_there_and_back(t, start):
    """SPAM's forward run retraces its backward path, so the trip returns the model: to about 1e-13 for this
    wide pass. (A close pass with friction leaves more, up to 2e-5: docs/modules/encounter_analysis.md.)"""
    config = replace(CONFIG, start=start)
    back_config = config if isinstance(start, str) else replace(config, start=start - t)  # the same moment
    back = ea.model_at(ea.model_at(MODEL, t, config), -t, back_config)
    assert back == pytest.approx(MODEL, abs=1e-10)


def test_model_at_uses_the_config():
    other = replace(CONFIG, far_force="inverse_square")
    assert not np.allclose(ea.model_at(MODEL, -5.0, other), ea.model_at(MODEL, -5.0, CONFIG), atol=1e-6)


@pytest.mark.parametrize("t", [float("nan"), float("inf"), -30.5, 31.0])
def test_model_at_refuses_times_it_cant_reach(t):
    with pytest.raises(ValueError):
        ea.model_at(MODEL, t, CONFIG)


def test_find_moca_is_the_most_recent_pass():
    moca = ea.find_moca(MODEL, CONFIG)
    recent = sim.find_passes(MODEL, CONFIG)[0]
    assert moca == {"t": recent["t"], "distance": recent["distance"], "speed": recent["speed"]}
    assert moca["t"] == pytest.approx(-2.914, abs=0.0006)
    # At the moca the separation is that distance, and the velocity is square to it (to within a step)
    there = ea.model_at(MODEL, moca["t"], CONFIG)
    assert np.linalg.norm(there[:3]) == pytest.approx(moca["distance"], abs=1e-12)
    assert abs(there[:3] @ there[3:6]) < moca["speed"] ** 2 * sim.TIME_STEP * 2


def test_find_moca_moves_with_the_clock():
    """On the model at time t, the same moca is t earlier."""
    moca = ea.find_moca(MODEL, CONFIG)
    moved = ea.find_moca(ea.model_at(MODEL, -1.0, CONFIG), CONFIG)
    assert moved["t"] == pytest.approx(moca["t"] + 1.0, abs=1e-9)
    assert moved["distance"] == moca["distance"]
    later = ea.find_moca(ea.model_at(MODEL, 2.0, CONFIG), CONFIG)
    assert later["t"] == pytest.approx(moca["t"] - 2.0, abs=1e-9)
    assert later["distance"] == pytest.approx(moca["distance"], abs=1e-9)


def test_a_first_approach_has_no_moca():
    moca = ea.find_moca(FAST, CONFIG)
    before = ea.model_at(FAST, moca["t"] - 1.0, CONFIG)
    with pytest.raises(ValueError, match="no moca"):
        ea.find_moca(before, CONFIG)


# --- The moca model ----------------------------------------------------------------------------------

# CHAR-0's settings: Wallin's, with the 1/r**2 far force
WALLIN = SimulatorConfig(lnl=0.001, normalization="wallin", heat_mode="wallin", far_force="inverse_square")
# The close CHAR-1 target's top Galaxy Zoo: Mergers model (SDSS 587727178988388373), to 3 decimals: a pass
# that grazes the primary's disk
CLOSE = np.array([-0.408, -1.925, 0.7, -0.656, -0.392, 0.957, 2.108, 1.574, 0.773, 0.557,
                  95.585, 61.521, 225.549, 217.21])
# The ideal target: equal galaxies, both disks flat and turning with the orbit, a parabolic pass at twice
# the disk radius
IDEAL = ea.moca_model(1.545, ea.parabolic_speed(1.545, 2.108, 2.108, WALLIN), 2.108, 2.108, 0.7725, 0.7725)


@pytest.mark.parametrize("model, config", [(MODEL, CONFIG), (FAST, CONFIG), (CLOSE, WALLIN)])
def test_to_moca_model_puts_the_secondary_on_x_at_its_closest(model, config):
    moca, rotation, t_moca = ea.to_moca_model(model, config)
    found = ea.find_moca(model, config)
    assert t_moca == found["t"]
    assert moca[0] == pytest.approx(found["distance"], abs=1e-12) and moca[0] > 0
    assert moca[1] == moca[2] == moca[5] == 0
    assert np.hypot(moca[3], moca[4]) == pytest.approx(found["speed"], abs=1e-12) and moca[4] > 0
    assert abs(moca[3]) < 2 * sim.TIME_STEP * found["speed"] ** 2 / found["distance"]  # nearly square
    np.testing.assert_array_equal(moca[6:10], model[6:10])
    assert rotation @ rotation.T == pytest.approx(np.eye(3), abs=1e-12)
    # It is the closest moment on the moca model's own clock too
    for t in (-0.02, 0.02):
        assert np.linalg.norm(ea.model_at(moca, t, config)[:3]) > moca[0]


@pytest.mark.parametrize("model, config, gap", [(MODEL, CONFIG, 1e-10), (FAST, CONFIG, 1e-10), (CLOSE, WALLIN, 1e-5)])
def test_to_moca_model_and_back(model, config, gap):
    """The return trip gives the model back: to about 1e-13 for a wide pass, and to the friction gap of a
    close one (measured 3e-7 for CLOSE)."""
    moca, rotation, t_moca = ea.to_moca_model(model, config)
    back = ea.from_moca_model(moca, rotation, -t_moca, config)
    assert back[:10] == pytest.approx(model[:10], abs=gap)
    assert spins(back) == pytest.approx(spins(model), abs=1e-12)


def test_the_close_targets_moca_model_is_step_2s_pass_description():
    values = ea.moca_values(ea.to_moca_model(CLOSE, WALLIN)[0])
    assert ea.to_moca_model(CLOSE, WALLIN)[2] == pytest.approx(-1.365, abs=0.005)
    assert values["moca_distance"] == pytest.approx(0.784, abs=0.005)
    assert values["moca_speed"] == pytest.approx(2.700, abs=0.01)
    assert (values["tilt1"], values["tilt2"]) == pytest.approx((68.2, 44.6), abs=0.2)
    assert abs(values["radial_speed"]) < 0.01


def test_moca_model_and_moca_values_are_inverses():
    numbers = dict(moca_distance=1.5, moca_speed=2.3, mass1=2.0, mass2=1.5, rout1=0.8, rout2=0.6,
                   tilt1=30.0, turn1=200.0, tilt2=120.0, turn2=45.0)
    model = ea.moca_model(**numbers)
    np.testing.assert_array_equal(model, [1.5, 0, 0, 0, 2.3, 0, 2.0, 1.5, 0.8, 0.6, 200.0, 45.0, 30.0, 120.0])
    values = ea.moca_values(model)
    assert list(values) == [*ea.MOCA_NAMES, "radial_speed"]
    assert values == pytest.approx({**numbers, "radial_speed": 0.0}, abs=1e-9)
    # Flat disks are the default: tilt 0, no turn
    flat = ea.moca_values(ea.moca_model(1.5, 2.3, 2.0, 1.5, 0.8, 0.6))
    assert (flat["tilt1"], flat["turn1"], flat["tilt2"], flat["turn2"]) == (0, 0, 0, 0)


@pytest.mark.parametrize("change", [
    {"moca_distance": 0.0}, {"moca_speed": -1.0}, {"mass2": 0.0}, {"rout1": float("nan")},
    {"tilt1": 181.0}, {"tilt2": -1.0}, {"turn1": 360.0}, {"turn2": -5.0},
])
def test_moca_model_checks_its_numbers(change):
    numbers = dict(moca_distance=1.5, moca_speed=2.3, mass1=2.0, mass2=1.5, rout1=0.8, rout2=0.6)
    with pytest.raises(ValueError, match=next(iter(change))):
        ea.moca_model(**{**numbers, **change})


def test_moca_values_refuses_a_model_that_isnt_a_moca_model():
    with pytest.raises(ValueError, match="not a moca model"):
        ea.moca_values(MODEL)


def test_a_built_moca_model_passes_at_t_0_as_asked():
    model = ea.moca_model(1.5, 3.0, 2.0, 1.5, 0.8, 0.6, tilt1=40.0, turn1=10.0)
    distances = [np.linalg.norm(ea.model_at(model, t, WALLIN)[:3]) for t in (-0.05, -0.01, 0.0, 0.01, 0.05)]
    assert distances[2] == 1.5 and min(distances) == 1.5
    assert distances[0] > distances[1] > distances[2] < distances[3] < distances[4]
    # Run for real, its center is there at t = 0 (a run ends a step later)
    orbit = sim.simulate_orbit(model, replace(WALLIN, start=-2.0))
    assert np.linalg.norm(orbit[:, :3], axis=1).min() == pytest.approx(1.5, abs=1e-5)


def test_parabolic_speed_is_spams_own_escape_speed():
    """With no friction, a pair set going at the parabolic speed keeps exactly the parabolic speed for its
    distance, all the way out."""
    no_friction = replace(WALLIN, lnl=0.0)
    model = ea.moca_model(1.545, ea.parabolic_speed(1.545, 2.108, 2.108, no_friction), 2.108, 2.108, 0.7725, 0.7725)
    path = sim.search_orbit(model, no_friction)
    for row in (5000, 15000, 30000):
        distance, speed = np.linalg.norm(path[row, :3]), np.linalg.norm(path[row, 3:6])
        assert speed == pytest.approx(ea.parabolic_speed(distance, 2.108, 2.108, no_friction), rel=1e-4)
    assert sim.find_passes(model, no_friction) == []  # it came in from far away, once
    # Far outside both galaxies it is two point masses' escape speed, when the unit galaxy's mass is 1
    # (normalization "total"; Wallin's fixed divisor leaves it about 0.5% short)
    total = replace(no_friction, normalization="total")
    assert ea.parabolic_speed(500.0, 2.0, 3.0, total) == pytest.approx(np.sqrt(2 * 5.0 / 500.0), rel=1e-3)
    assert ea.parabolic_speed(500.0, 2.0, 3.0, no_friction) == pytest.approx(np.sqrt(2 * 5.0 / 500.0), rel=5e-3)


def test_parabolic_speed_needs_a_force_that_falls():
    with pytest.raises(ValueError, match="inverse_square"):
        ea.parabolic_speed(1.5, 2.0, 2.0, CONFIG)
    with pytest.raises(ValueError, match="positive"):
        ea.parabolic_speed(0.0, 2.0, 2.0, WALLIN)


def test_the_ideal_target_is_symmetric():
    values = ea.moca_values(IDEAL)
    assert values["moca_distance"] == 2 * values["rout1"] and values["mass1"] == values["mass2"]
    assert values["moca_speed"] == pytest.approx(2.328, abs=0.002)
    # Before and after the moca mirror each other when there is no friction
    no_friction = replace(WALLIN, lnl=0.0)
    before, after = ea.model_at(IDEAL, -1.0, no_friction), ea.model_at(IDEAL, 1.0, no_friction)
    assert after[[0, 1]] == pytest.approx(before[[0, 1]] * [1, -1], abs=1e-6)
    assert after[[3, 4]] == pytest.approx(before[[3, 4]] * [-1, 1], abs=1e-6)


@pytest.mark.parametrize("angles", [(0.0, 0.0, 0.0), (125.1, 40.0, 300.0), (39.0, 359.0, 12.0), (90.0, 180.0, 0.0),
                                    (180.0, 0.0, 77.0), (0.0, 0.0, 15.0)])
def test_viewpoint_angles_are_the_inverse_of_viewpoint_rotation(angles):
    rotation = ea.viewpoint_rotation(*angles)
    assert rotation @ rotation.T == pytest.approx(np.eye(3), abs=1e-12) and np.linalg.det(rotation) == pytest.approx(1)
    tilt, longitude = np.radians(angles[:2])
    assert rotation[2] == pytest.approx(
        [np.sin(tilt) * np.cos(longitude), np.sin(tilt) * np.sin(longitude), np.cos(tilt)], abs=1e-12)
    assert ea.viewpoint_angles(rotation) == pytest.approx(angles, abs=1e-9)


def test_no_viewpoint_angles_is_no_rotation():
    assert ea.viewpoint_rotation(0, 0, 0) == pytest.approx(np.eye(3), abs=1e-15)


def test_a_models_viewpoint_takes_its_moca_model_back_to_it():
    moca, rotation, t_moca = ea.to_moca_model(MODEL, CONFIG)
    angles = ea.viewpoint_angles(rotation.T)
    assert 0 <= angles[0] <= 180 and 0 <= angles[1] < 360 and 0 <= angles[2] < 360
    back = ea.from_moca_model(moca, ea.viewpoint_rotation(*angles).T, -t_moca, CONFIG)
    assert back[:10] == pytest.approx(MODEL[:10], abs=1e-9)
    assert spins(back) == pytest.approx(spins(MODEL), abs=1e-9)


def test_from_moca_model_gives_any_viewpoint_at_any_time():
    """Seen straight down the orbit's axis it is `model_at`; seen edge-on along y, the orbit lies along x."""
    np.testing.assert_allclose(ea.from_moca_model(IDEAL, np.eye(3), 1.0, WALLIN), ea.model_at(IDEAL, 1.0, WALLIN),
                               atol=1e-12)
    edge_on = ea.from_moca_model(IDEAL, ea.viewpoint_rotation(90.0, 90.0, 0.0).T, 1.0, WALLIN)
    assert np.linalg.norm(edge_on[:3]) == pytest.approx(np.linalg.norm(ea.model_at(IDEAL, 1.0, WALLIN)[:3]))
    assert edge_on[2] == pytest.approx(ea.model_at(IDEAL, 1.0, WALLIN)[1], abs=1e-9)  # the orbit's y is the line of sight
    assert spins(edge_on)[0] @ [0, 0, 1] == pytest.approx(0, abs=1e-9)  # a flat disk, seen edge-on
