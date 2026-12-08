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
# The close CHAR-2 target's top Galaxy Zoo: Mergers model (SDSS 587727178988388373), to 3 decimals: a pass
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


# --- Running and picturing ---------------------------------------------------------------------------

from galactic_tidal_constraints.simr import image_creator as img  # noqa: E402


@pytest.mark.parametrize("model, config", [(MODEL, CONFIG), (FAST, CONFIG), (CLOSE, WALLIN)])
def test_with_lead_is_the_simulators_pass_start_on_an_ordinary_model(model, config):
    led, info = ea.with_lead(model, config)
    assert led == replace(config, start=info["start"])
    assert info["start"] == pytest.approx(sim.get_timing(model, config)["t_start"], abs=sim.TIME_STEP)
    moca = ea.find_moca(model, config)
    assert (info["t_moca"], info["moca_distance"], info["moca_speed"]) == (moca["t"], moca["distance"], moca["speed"])
    assert info["lead"] == pytest.approx(10 * model[8] / moca["speed"], abs=sim.TIME_STEP)
    assert info["lead"] == pytest.approx(info["t_moca"] - info["start"]) and not info["guard"]
    assert info["separation_rout1"] == pytest.approx(info["separation"] / model[8])
    assert info["separation_rout2"] == pytest.approx(info["separation"] / model[9])


def test_with_lead_finds_a_moca_models_moca_at_t_0():
    """Where start="pass" finds nothing (or an earlier pass), the start is one lead before t = 0."""
    led, info = ea.with_lead(IDEAL, WALLIN)
    assert info["t_moca"] == 0 and info["moca_distance"] == IDEAL[0] and info["moca_speed"] == IDEAL[4]
    assert info["start"] == pytest.approx(-10 * IDEAL[8] / IDEAL[4], abs=sim.TIME_STEP) and not info["guard"]
    assert sim.get_timing(IDEAL, led)["t_start"] == info["start"]
    assert 5 < info["separation_rout1"] < 10


@pytest.mark.parametrize("model, config", [(MODEL, CONFIG), (CLOSE, WALLIN)])
def test_with_lead_starts_a_model_and_its_moca_model_at_the_same_moment(model, config):
    moca, rotation, t_moca = ea.to_moca_model(model, config)
    start, moca_start = ea.with_lead(model, config)[1]["start"], ea.with_lead(moca, config)[1]["start"]
    assert moca_start == pytest.approx(start - t_moca, abs=1e-9)
    # The two runs start from the same place: the moca model's start, turned back, is the model's
    there = sim.simulate_orbit(model, ea.with_lead(model, config)[0])[0, :6]
    here = sim.simulate_orbit(moca, ea.with_lead(moca, config)[0])[0, :6]
    assert here[:3] @ rotation == pytest.approx(there[:3], abs=1e-5)
    assert here[3:] @ rotation == pytest.approx(there[3:], abs=1e-5)


def test_with_lead_stops_at_the_turning_point_before_an_earlier_flyby():
    """MODEL is bound: its pass before the last is near t = -23. A very long lead stops where the pair was
    farthest apart in between."""
    earlier = sim.find_passes(MODEL, CONFIG)[1]["t"]
    led, info = ea.with_lead(MODEL, CONFIG, lead_factor=200.0)
    assert info["guard"] and earlier < info["start"] < info["t_moca"]
    path = sim.search_orbit(MODEL, CONFIG)
    between = path[(path[:, 6] > earlier) & (path[:, 6] < info["t_moca"])]
    assert info["separation"] == pytest.approx(np.linalg.norm(between[:, :3], axis=1).max(), abs=1e-9)
    assert info["lead"] < 200 * MODEL[8] / info["moca_speed"]


def test_with_lead_needs_a_moca_and_a_positive_lead():
    before = ea.model_at(FAST, ea.find_moca(FAST, CONFIG)["t"] - 1.0, CONFIG)
    with pytest.raises(ValueError, match="no moca"):
        ea.with_lead(before, CONFIG)
    with pytest.raises(ValueError, match="lead_factor"):
        ea.with_lead(MODEL, CONFIG, lead_factor=0.0)


def test_fit_view_holds_the_particles_with_the_primary_on_the_middle_row():
    rng = np.random.default_rng(3)
    particles = rng.uniform([-3.0, -1.0, 0], [5.0, 2.0, 1], size=(4, 500, 3))  # x from -3 to 5, y from -1 to 2
    centers, (x_low, x_high, y_low, y_high) = ea.fit_view(particles, IDEAL, hold=100.0, margin=1.0, shift_left=0.0)
    assert (x_high - x_low) == pytest.approx(y_high - y_low) and y_high == pytest.approx(-y_low)
    assert (x_low, x_high) == pytest.approx((particles[..., 0].min(), particles[..., 0].max()))  # x sets the size here
    config = img.ImageConfig(**centers)
    # The limits are the image's edges, the primary is on the middle row and nothing is turned
    corners = img.to_pixels(np.array([[x_low, y_high, 0], [x_high, y_low, 0], [0, 0, 0], IDEAL[:3], [1.0, 0, 0]]), IDEAL, config)
    assert corners[0] == pytest.approx([-0.5, -0.5]) and corners[1] == pytest.approx([127.5, 127.5])
    assert corners[2] == pytest.approx(centers["primary_center"]) and corners[2][1] == pytest.approx(63.5)
    assert corners[3] == pytest.approx(centers["secondary_center"])
    assert corners[4] - corners[2] == pytest.approx([128 / (x_high - x_low), 0])


def test_fit_view_margin_shift_and_hold():
    rng = np.random.default_rng(3)
    particles = rng.uniform([-3.0, -1.0], [5.0, 2.0], size=(2000, 2))
    plain = ea.fit_view(particles, IDEAL, hold=100.0, margin=1.0, shift_left=0.0)[1]
    wide = ea.fit_view(particles, IDEAL, hold=100.0, margin=1.25, shift_left=0.0)[1]
    assert wide[1] - wide[0] == pytest.approx(1.25 * (plain[1] - plain[0]))
    shifted = ea.fit_view(particles, IDEAL, hold=100.0, margin=1.0, shift_left=0.1)[1]
    assert shifted[0] - plain[0] == pytest.approx(0.1 * (plain[1] - plain[0]))  # the view moves right: things draw left
    assert ea.fit_view(particles, IDEAL, hold=90.0, margin=1.0, shift_left=0.0)[1][1] < plain[1]
    # A tall cloud sets the size by how far it reaches from the primary's row
    tall = ea.fit_view(particles * [0.1, 4.0], IDEAL, hold=100.0, margin=1.0, shift_left=0.0)[1]
    assert tall[3] == pytest.approx(np.abs(particles[:, 1] * 4.0).max())


def test_fit_view_keeps_a_tilted_models_own_axes():
    """For a model that isn't a moca model the secondary isn't level with the primary, and nothing is turned."""
    particles = np.random.default_rng(3).uniform(-20, 20, size=(300, 2))
    centers, _ = ea.fit_view(particles, MODEL)
    config = img.ImageConfig(**centers)
    pixels = img.to_pixels(np.array([[0, 0, 0.0], [1.0, 0, 0], [0, 1.0, 0]]), MODEL, config)
    assert (pixels[1] - pixels[0])[1] == pytest.approx(0, abs=1e-9) and (pixels[1] - pixels[0])[0] > 0  # x to the right
    assert (pixels[2] - pixels[0])[0] == pytest.approx(0, abs=1e-9) and (pixels[2] - pixels[0])[1] < 0  # y up


def test_fit_view_refuses_what_it_cant_fit():
    with pytest.raises(ValueError, match="particles"):
        ea.fit_view(np.empty((0, 2)), IDEAL)
    with pytest.raises(ValueError, match="no extent"):
        ea.fit_view(np.zeros((5, 2)), IDEAL)
    on_top = IDEAL.copy()
    on_top[:3] = [0, 0, 2.0]
    with pytest.raises(ValueError, match="sits over the primary"):
        ea.fit_view(np.ones((5, 2)), on_top)


# --- One galaxy, at one radius -----------------------------------------------------------------------

FALLS = SimulatorConfig(far_force="inverse_square")
EXACT = SimulatorConfig(far_force="inverse_square", normalization="total")  # the unit galaxy's mass is exactly 1


def test_far_outside_a_galaxy_is_a_point_mass():
    """Beyond every bit of its mass: rotation sqrt(M / r), escape sqrt(2M / r), and their ratio sqrt(2)."""
    r = np.array([2.5, 5.0, 9.0, 30.0, 400.0])
    assert ea.rotation_speed(r, 3.0, EXACT) == pytest.approx(np.sqrt(3.0 / r), rel=1e-6)
    assert ea.escape_speed(r, 3.0, EXACT) == pytest.approx(np.sqrt(2 * 3.0 / r), rel=1e-5)
    assert ea.mass_inside(r, 3.0, EXACT) == pytest.approx(3.0, rel=1e-6)
    # Under Wallin's normalization the galaxy is about 0.5% light, and the ratio is still sqrt(2)
    assert ea.escape_speed(r, 3.0, WALLIN) / ea.rotation_speed(r, 3.0, WALLIN) == pytest.approx(np.sqrt(2), rel=1e-5)
    assert ea.mass_inside(30.0, 1.0, WALLIN) == pytest.approx(0.9955, abs=5e-4)
    assert ea.rotation_speed(30.0, 1.0, WALLIN) ** 2 * 30.0 == pytest.approx(ea.mass_inside(30.0, 1.0, WALLIN), rel=1e-6)


def test_inside_a_galaxy_matches_the_physics_docs_table():
    """docs/spam_physics.md's table of the default unit galaxy: mass inside r, and the rotation speed."""
    r = np.array([0.1, 0.3, 0.5, 1.0, 2.0, 5.0])
    assert ea.mass_inside(r, 1.0) == pytest.approx([0.08, 0.31, 0.53, 0.85, 1.00, 1.00], abs=0.006)
    assert ea.rotation_speed(r, 1.0, FALLS) == pytest.approx([0.90, 1.02, 1.03, 0.92, 0.71, 0.45], abs=0.006)
    # The pull is the mass inside over r**2 (to the table's steps, coarsest near the center)
    speed = ea.rotation_speed(r, 1.0, FALLS)
    assert speed**2 * r == pytest.approx(ea.mass_inside(r, 1.0, FALLS), rel=0.025)


def test_galaxy_quantities_scale_with_mass_and_follow_the_definitions():
    r = np.array([0.2, 0.7, 1.5, 6.0])
    assert ea.rotation_speed(r, 4.0, FALLS) == pytest.approx(2 * ea.rotation_speed(r, 1.0, FALLS))
    assert ea.escape_speed(r, 4.0, FALLS) == pytest.approx(2 * ea.escape_speed(r, 1.0, FALLS))
    assert ea.mass_inside(r, 4.0, FALLS) == pytest.approx(4 * ea.mass_inside(r, 1.0, FALLS))
    assert ea.turning_rate(r, 4.0, FALLS) == pytest.approx(ea.rotation_speed(r, 4.0, FALLS) / r)
    assert ea.rotation_speed(r, 2.0, FALLS) == pytest.approx(np.sqrt(2.0 * sim.force(r, FALLS) * r))
    # Shapes follow r; a single distance gives a single value
    assert ea.escape_speed(r.reshape(2, 2), 1.0, FALLS).shape == (2, 2)
    assert float(ea.escape_speed(0.7, 1.0, FALLS)) == pytest.approx(ea.escape_speed(r, 1.0, FALLS)[1])
    # Deeper in, a particle needs more speed to leave, and more than its orbit has
    escape = ea.escape_speed(r, 1.0, FALLS)
    assert np.all(np.diff(escape) < 0) and np.all(escape > ea.rotation_speed(r, 1.0, FALLS))


def test_escape_speed_takes_the_force_as_falling_whatever_far_force_says():
    """Wallin's far force stops falling at r = 10, where nothing would escape; the escape speed ignores it."""
    r = np.array([0.5, 3.0, 25.0])
    assert ea.escape_speed(r, 2.0, CONFIG) == pytest.approx(ea.escape_speed(r, 2.0, FALLS), rel=1e-12)
    assert ea.rotation_speed(25.0, 2.0, CONFIG) > 2 * ea.rotation_speed(25.0, 2.0, FALLS)  # the rotation speed doesn't


def test_two_escape_speeds_make_the_parabolic_speed():
    """The pull between two centers is the sum of each galaxy's on a unit mass, so the squares add."""
    squares = ea.escape_speed(1.5, 2.0, FALLS, 1) ** 2 + ea.escape_speed(1.5, 3.0, FALLS, 2) ** 2
    assert ea.parabolic_speed(1.5, 2.0, 3.0, FALLS) ** 2 == pytest.approx(squares, rel=1e-12)


def test_galaxy_quantities_follow_the_galaxys_size():
    """A galaxy twice the size is the same profile stretched: M(<r) = M m(r / 2), slower and less bound inside."""
    big = replace(FALLS, r_half1=2 * sim.half_mass_radius(FALLS))
    r = np.array([0.2, 0.6, 1.0, 3.0])
    assert ea.mass_inside(r, 1.0, big) == pytest.approx(ea.mass_inside(r / 2, 1.0, FALLS))
    assert ea.rotation_speed(r, 1.0, big) == pytest.approx(ea.rotation_speed(r / 2, 1.0, FALLS) / np.sqrt(2), rel=1e-9)
    assert ea.escape_speed(r, 1.0, big) == pytest.approx(ea.escape_speed(r / 2, 1.0, FALLS) / np.sqrt(2), rel=1e-5)
    # Only the primary was resized
    assert ea.rotation_speed(r, 1.0, big, galaxy=2) == pytest.approx(ea.rotation_speed(r, 1.0, FALLS))
    assert ea.mass_inside(r, 1.0, big, galaxy=2) == pytest.approx(ea.mass_inside(r, 1.0, FALLS))


def test_galaxy_quantities_refuse_bad_inputs():
    for function in (ea.rotation_speed, ea.turning_rate, ea.escape_speed, ea.mass_inside):
        with pytest.raises(ValueError, match="positive"):
            function(0.0, 1.0)
        with pytest.raises(ValueError, match="positive"):
            function(1.0, -1.0)
        with pytest.raises(ValueError, match="galaxy must be 1 or 2"):
            function(1.0, 1.0, FALLS, 3)


# --- The tidal predictors ----------------------------------------------------------------------------

NO_FRICTION = replace(WALLIN, lnl=0.0)


def test_formulas_on_plain_numbers():
    assert ea.tidal_strength(2.0, 4.0, 1.0, 2.0) == pytest.approx(2.0 / 4.0 / 8.0)
    assert ea.timing_ratio(1.5, 2.0, 3.0) == pytest.approx(1.0)
    assert ea.plain_impulse(3.0, 0.5, 2.0, 1.5) == pytest.approx(2 * 3.0 * 0.5 / (4.0 * 1.5))
    # P goes as 1 / d**3 and with the companion's mass; the plain impulse as 1 / (d**2 V)
    assert ea.tidal_strength(6.0, 4.0, 1.0, 4.0) == pytest.approx(3 * ea.tidal_strength(2.0, 4.0, 1.0, 2.0) / 8)
    assert ea.plain_impulse(3.0, 0.5, 4.0, 3.0) == pytest.approx(ea.plain_impulse(3.0, 0.5, 2.0, 1.5) / 8)
    for call in (lambda: ea.tidal_strength(1, 0, 1, 1), lambda: ea.timing_ratio(1, -1, 1),
                 lambda: ea.plain_impulse(1, 1, 1, float("nan"))):  # fmt: skip
        with pytest.raises(ValueError, match="positive number"):
            call()


def test_sweep_time_of_a_fast_straight_pass():
    """A straight line at distance d and speed V turns one radian, centered, in 2 tan(1/2) d / V."""
    fast = ea.moca_model(3.0, 200.0, 1.0, 1.0, 0.5, 0.5)
    assert ea.sweep_time(fast, NO_FRICTION) == pytest.approx(2 * np.tan(0.5) * 3.0 / 200.0, rel=2e-3)


def test_sweep_time_of_a_parabola():
    """Two galaxies far enough apart to be point masses, on a parabola: Barker's equation gives the time
    from half a radian before the moca to half a radian after as 4 (D + D**3 / 3) d / V, D = tan(1/4)."""
    exact = SimulatorConfig(far_force="inverse_square", normalization="total", lnl=0.0)
    d = 8.0
    speed = ea.parabolic_speed(d, 1.0, 1.0, exact)
    barker = 4 * (np.tan(0.25) + np.tan(0.25) ** 3 / 3) * d / speed
    assert ea.sweep_time(ea.moca_model(d, speed, 1.0, 1.0, 0.5, 0.5), exact) == pytest.approx(barker, rel=1e-4)
    # In units of d / V: gravity bends the path toward the galaxy, where the line between them turns faster,
    # so the more bound the pass, the further below a straight line's 2 tan(1/2) it falls
    slow = ea.sweep_time(ea.moca_model(d, 0.8 * speed, 1.0, 1.0, 0.5, 0.5), exact) * 0.8 * speed / d
    quick = ea.sweep_time(ea.moca_model(d, 3 * speed, 1.0, 1.0, 0.5, 0.5), exact) * 3 * speed / d
    assert slow < barker * speed / d < quick < 2 * np.tan(0.5)


def test_sweep_time_needs_an_orbit_that_turns():
    crawl = ea.moca_model(20.0, 0.01, 1e-4, 1e-4, 0.5, 0.5)  # 0.3 of a distance in t = 30
    with pytest.raises(ValueError, match="doesn't turn half a radian"):
        ea.sweep_time(crawl, NO_FRICTION)
    with pytest.raises(ValueError, match="not a moca model"):
        ea.sweep_time(MODEL, NO_FRICTION)


def test_predictors_of_the_ideal_target():
    ideal = ea.moca_model(1.545, ea.parabolic_speed(1.545, 2.108, 2.108, NO_FRICTION), 2.108, 2.108, 0.7725, 0.7725)
    found = ea.predictors(ideal, NO_FRICTION)
    assert tuple(found) == ("orbit", "disk1", "disk2")
    assert tuple(found["orbit"]) == ea.ORBIT_PREDICTORS and tuple(found["disk1"]) == ea.DISK_PREDICTORS
    assert all(type(value) is float for part in found.values() for value in part.values())
    # Equal galaxies, alike disks: the two rows are the same
    assert found["disk1"] == pytest.approx(found["disk2"], rel=1e-12)
    orbit, disk = found["orbit"], found["disk1"]
    assert orbit["orbit_shape"] == pytest.approx(1.0, rel=1e-12) and orbit["mass_ratio"] == 1.0
    assert orbit["sweep_time"] == pytest.approx(ea.sweep_time(ideal, NO_FRICTION))
    assert disk["reach"] == pytest.approx(2.0) and disk["tilt"] == 0.0
    assert orbit["parabolic_speed"] == pytest.approx(orbit["moca_speed"], rel=1e-12)
    # The blends each is exactly: P from reach and felt mass, alpha from reach, speed match and orbit shape
    assert disk["P"] == pytest.approx(disk["felt_mass"] / disk["reach"] ** 3, rel=1e-12)
    assert disk["alpha"] == pytest.approx(disk["reach"] * disk["speed_match"] / orbit["orbit_shape"], rel=1e-12)
    assert disk["in_plane_share"] == 1.0
    # Each number is its formula, from the galaxy's own numbers at the disk's edge
    radius, mass = 0.7725, 2.108
    assert disk["rotation_speed"] == pytest.approx(float(ea.rotation_speed(radius, mass, NO_FRICTION)))
    assert disk["mass_inside"] == pytest.approx(float(ea.mass_inside(radius, mass, NO_FRICTION)))
    assert disk["P"] == pytest.approx(mass / disk["mass_inside"] / 8)
    assert disk["S"] == pytest.approx(disk["P"] * orbit["sweep_time"] * disk["turning_rate"])
    assert disk["alpha"] == pytest.approx(disk["turning_rate"] * 1.545 / orbit["moca_speed"])
    assert disk["signed_alpha"] == disk["alpha"]
    assert disk["impulse"] == pytest.approx(2 * mass * radius / (1.545**2 * orbit["moca_speed"]))
    assert disk["impulse_over_rotation"] == pytest.approx(disk["impulse"] / disk["rotation_speed"])
    half = radius / 2
    assert disk["binding_depth"] == pytest.approx(
        float(ea.escape_speed(half, mass, NO_FRICTION) / ea.rotation_speed(half, mass, NO_FRICTION)))
    # S and P x alpha share everything but the pass time: sweep_time against d / V (1.04 on a parabola)
    assert disk["S"] / (disk["P"] * disk["alpha"]) == pytest.approx(orbit["sweep_time"] * orbit["moca_speed"] / 1.545)
    assert disk["S"] / (disk["P"] * disk["alpha"]) == pytest.approx(1.04, abs=0.01)
    # The values themselves, as first measured (2026-12-03)
    assert [disk[name] for name in ("P", "S", "alpha", "binding_depth")] == pytest.approx([0.170, 0.216, 1.216, 1.896], abs=1e-3)


def test_turning_a_disk_over_changes_only_the_sign_of_its_timing():
    speed = ea.parabolic_speed(1.545, 2.108, 2.108, NO_FRICTION)
    base = ea.predictors(ea.moca_model(1.545, speed, 2.108, 2.108, 0.7725, 0.7725), NO_FRICTION)
    over = ea.predictors(ea.moca_model(1.545, speed, 2.108, 2.108, 0.7725, 0.7725, tilt2=180.0), NO_FRICTION)
    assert over["orbit"] == base["orbit"] and over["disk1"] == base["disk1"]
    changed = {name for name in ea.DISK_PREDICTORS if over["disk2"][name] != base["disk2"][name]}
    assert changed == {"tilt", "signed_alpha"}
    assert over["disk2"]["signed_alpha"] == -base["disk2"]["signed_alpha"]
    # The sign only: any tilt below 90 counts as with the orbit, any above as against, 90 itself as neither
    for tilt, sign in ((80.0, 1), (90.0, 0), (100.0, -1)):
        tilted = ea.predictors(ea.moca_model(1.545, speed, 2.108, 2.108, 0.7725, 0.7725, tilt1=tilt), NO_FRICTION)
        assert tilted["disk1"]["signed_alpha"] == sign * base["disk1"]["alpha"]


def test_swapping_the_galaxies_swaps_the_rows():
    """The same pass with the primary and secondary named the other way round."""
    one = ea.moca_model(2.0, 2.5, 3.0, 1.2, 0.9, 0.6, 20.0, 40.0, 130.0, 300.0)
    other = ea.moca_model(2.0, 2.5, 1.2, 3.0, 0.6, 0.9, 130.0, 300.0, 20.0, 40.0)
    a, b = ea.predictors(one, NO_FRICTION), ea.predictors(other, NO_FRICTION)
    assert a["disk1"] == pytest.approx(b["disk2"], rel=1e-9) and a["disk2"] == pytest.approx(b["disk1"], rel=1e-9)
    assert a["orbit"]["mass_ratio"] == pytest.approx(1 / b["orbit"]["mass_ratio"])
    for name in ("moca_distance", "moca_speed", "orbit_shape", "sweep_time"):
        assert a["orbit"][name] == pytest.approx(b["orbit"][name], rel=1e-9)
    # The heavier galaxy's disk is the less disturbed
    assert a["disk1"]["P"] < a["disk2"]["P"] and a["disk1"]["signed_alpha"] > 0 > a["disk2"]["signed_alpha"]


def test_predictors_follow_the_pass():
    """Closer is stronger as 1 / d**3; faster is weaker, and a speed above the parabolic one never returns."""
    def at(distance, speed):
        return ea.predictors(ea.moca_model(distance, speed, 2.0, 2.0, 0.7, 0.7), NO_FRICTION)
    near, far = at(2.0, 3.0), at(4.0, 3.0)
    assert near["disk1"]["P"] == pytest.approx(8 * far["disk1"]["P"])
    assert near["disk1"]["impulse"] == pytest.approx(4 * far["disk1"]["impulse"])
    assert near["disk1"]["binding_depth"] == far["disk1"]["binding_depth"]  # the galaxy's own
    slow, fast = at(2.0, 1.5), at(2.0, 6.0)
    assert slow["orbit"]["orbit_shape"] < 1 < fast["orbit"]["orbit_shape"]
    assert slow["disk1"]["S"] > fast["disk1"]["S"] and slow["disk1"]["P"] == fast["disk1"]["P"]
    assert slow["disk1"]["alpha"] == pytest.approx(4 * fast["disk1"]["alpha"])


def test_predictors_work_with_wallins_far_force_and_refuse_other_models():
    """The orbit shape and escape speed take the force as falling whatever the config says."""
    model = ea.moca_model(1.545, 2.3, 2.108, 2.108, 0.7725, 0.7725)
    wallin_far = replace(NO_FRICTION, far_force="wallin")
    assert ea.predictors(model, wallin_far) == {
        part: pytest.approx(values, rel=1e-3) for part, values in ea.predictors(model, NO_FRICTION).items()}
    with pytest.raises(ValueError, match="not a moca model"):
        ea.predictors(MODEL, NO_FRICTION)


def test_predictors_of_a_found_moca_model():
    """The close real target (step 2's numbers): the pass grazes the primary's disk edge."""
    moca, _, _ = ea.to_moca_model(CLOSE, WALLIN)
    found = ea.predictors(moca, WALLIN)
    assert found["orbit"]["moca_distance"] == pytest.approx(0.784, abs=1e-3)
    assert found["disk1"]["reach"] == pytest.approx(1.015, abs=2e-3)
    assert found["disk1"]["tilt"] == pytest.approx(68.2, abs=0.1) and found["disk1"]["signed_alpha"] > 0
    assert found["orbit"]["orbit_shape"] < 1  # bound: this pair has an earlier pass


def test_thresholds_name_real_predictors():
    names = set(ea.DISK_PREDICTORS) | set(ea.ORBIT_PREDICTORS)
    for row in ea.THRESHOLDS:
        assert set(row) == {"predictor", "value", "below", "above", "source"}
        assert row["predictor"] in names and row["value"] > 0 and row["source"]
    values = [row["value"] for row in ea.THRESHOLDS if row["predictor"] == "S"]
    assert values == [0.070, 0.081]


def test_predictors_keep_the_dynamic_symmetry():
    """Masses x k with speeds x sqrt(k) is the same encounter run at another pace (West et al. 2023's dynamic
    symmetry): every predictor without units stays, and times shrink by sqrt(k)."""
    model = ea.moca_model(1.4, 2.6, 2.0, 1.5, 0.8, 0.6, 30.0, 10.0, 140.0, 200.0)
    base = ea.predictors(model, WALLIN)  # with friction: it scales the same way
    k = 4.0
    scaled = model * np.array([1, 1, 1, 2, 2, 2, k, k, 1, 1, 1, 1, 1, 1.0])
    found = ea.predictors(scaled, WALLIN)
    kept = ("tilt", "turn", "P", "S", "alpha", "signed_alpha", "impulse_over_rotation", "binding_depth", "reach",
            "felt_mass", "speed_match", "in_plane_share")
    for disk in ("disk1", "disk2"):
        assert [found[disk][name] for name in kept] == pytest.approx([base[disk][name] for name in kept], rel=1e-4)
        for name in ("rotation_speed", "turning_rate", "escape_speed", "impulse"):
            assert found[disk][name] == pytest.approx(2 * base[disk][name], rel=1e-4)
    assert found["orbit"]["orbit_shape"] == pytest.approx(base["orbit"]["orbit_shape"], rel=1e-4)
    assert found["orbit"]["sweep_time"] == pytest.approx(base["orbit"]["sweep_time"] / 2, rel=1e-4)
    assert found["orbit"]["parabolic_speed"] == pytest.approx(2 * base["orbit"]["parabolic_speed"], rel=1e-4)


def test_turns_since_moca_counts_each_disks_own_turns():
    model = ea.moca_model(1.4, 2.6, 2.0, 1.5, 0.8, 0.6, 30.0, 10.0, 140.0, 200.0)
    found = ea.predictors(model, WALLIN)
    turns = ea.turns_since_moca(model, 2.0, WALLIN)
    assert len(turns) == 2 and all(type(value) is float for value in turns)
    assert turns == pytest.approx([2.0 * found[disk]["turning_rate"] / (2 * np.pi) for disk in ("disk1", "disk2")])
    # One period of the edge is one turn; before the moca is negative; twice the time is twice the turns
    period = 2 * np.pi / found["disk1"]["turning_rate"]
    assert ea.turns_since_moca(model, period, WALLIN)[0] == pytest.approx(1.0)
    assert ea.turns_since_moca(model, -2.0, WALLIN) == pytest.approx([-turns[0], -turns[1]])
    assert ea.turns_since_moca(model, 0.0, WALLIN) == (0.0, 0.0)
    with pytest.raises(ValueError, match="not a moca model"):
        ea.turns_since_moca(MODEL, 1.0, WALLIN)


def test_viewing_angles_from_above_edge_on_and_along_a_disks_axis():
    model = ea.moca_model(1.4, 2.6, 2.0, 1.5, 0.8, 0.6, 30.0, 10.0, 140.0, 200.0)
    above = ea.viewing_angles(model, np.eye(3))
    assert tuple(above) == ("orbit", "disk1", "disk2") and all(type(value) is float for value in above.values())
    # From above the orbit, a disk is seen at its tilt, folded into 0 to 90 (tilt 140 looks like 40)
    assert above == pytest.approx({"orbit": 0.0, "disk1": 30.0, "disk2": 40.0})
    # From below it is the same: which way things turn on the sky isn't in these angles
    assert ea.viewing_angles(model, ea.viewpoint_rotation(180.0, 0.0, 0.0)) == pytest.approx(above)
    # Edge-on to the orbit, and the roll of the picture changes nothing
    side = ea.viewing_angles(model, ea.viewpoint_rotation(90.0, 55.0, 0.0))
    assert side["orbit"] == pytest.approx(90.0)
    assert ea.viewing_angles(model, ea.viewpoint_rotation(90.0, 55.0, 77.0)) == pytest.approx(side)
    # Looking along disk 1's own axis (tilt 30, turn 10) sees it face-on
    along = ea.viewing_angles(model, ea.viewpoint_rotation(30.0, 10.0, 0.0))
    assert along["disk1"] == pytest.approx(0.0, abs=1e-5) and along["orbit"] == pytest.approx(30.0)


def test_viewing_angles_of_a_found_moca_model_match_the_models_own_frame():
    moca, rotation, _ = ea.to_moca_model(MODEL, CONFIG)
    found = ea.viewing_angles(moca, rotation.T)
    # In the frame the model was given in, the line of sight is z: each disk's theta is its angle from it
    for n in (1, 2):
        theta = MODEL[PARAM_INDEX[f"theta{n}"]] % 360.0
        theta = 360.0 - theta if theta > 180.0 else theta
        assert found[f"disk{n}"] == pytest.approx(min(theta, 180.0 - theta), abs=1e-6)
    with pytest.raises(ValueError, match="rotation"):
        ea.viewing_angles(moca, 2 * rotation)
    with pytest.raises(ValueError, match="not a moca model"):
        ea.viewing_angles(MODEL, rotation.T)
