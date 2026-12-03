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
    np.testing.assert_array_equal(later[:6], orbit[here + 1500, :6])
    assert np.linalg.norm(later[:3] - MODEL[:3]) > 1.0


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
