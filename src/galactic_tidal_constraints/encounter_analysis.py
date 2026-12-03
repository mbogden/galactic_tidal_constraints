"""Encounter analysis: one encounter looked at from any moment and in any frame.

A helper beside `simr`, for the characterization experiments and for target work (`tng` imports it).
It imports `simr.simulation` only; `simr` never imports it.

Terms:
    model           any 14 inputs for SPAM (`simulation.PARAM_NAMES`). A model sets its own clock: t = 0 is
                    the moment its inputs describe.
    pass            one flyby (`simulation.find_passes`).
    moca            the moment of closest approach of a pass; here the most recent one before t = 0.
    model at time t the same encounter with the clock moved so that t becomes 0. Same frame, same galaxies,
                    same disks.
    orbit frame     x toward the secondary, z along the orbit's axis, y completing them, taken at one moment.

Frames:
    orbit_frame_rotation    the rotation into the orbit frame at one moment
    rotate_model            the same model in another frame
    spin_direction, disk_angles
                            SPAM's two disk angles -> the disk's spin direction, and back

Clocks:
    model_at                the model at time t: a model anywhere along its own orbit
    find_moca               when the moca is on a model's clock, and the distance and speed there

Every function that moves along the orbit takes the `SimulatorConfig`: the path depends on the mass model,
`lnl`, `far_force` and the start, so a moment on it means something only together with those settings.
"""

import numpy as np

from .simr import simulation as sim
from .simr.simulation import PARAM_INDEX, SimulatorConfig

# The two disks' angle inputs: (phi, theta) for galaxy 1 and for galaxy 2.
_DISK_ANGLES = (("phi1", "theta1"), ("phi2", "theta2"))


# --- Frames ------------------------------------------------------------------------------------------

def orbit_frame_rotation(relative_position, relative_velocity) -> np.ndarray:
    """The rotation into the orbit's own axes: secondary on +x, the orbit in the x-y plane.

    Args:
        relative_position: (3,), the secondary's nucleus relative to the primary's.
        relative_velocity: (3,), its velocity relative to the primary's.

    Returns:
        (3, 3), a rotation matrix R. Its rows are the new axes: x toward the secondary, z along
        position x velocity (the orbit's angular momentum), y completing them. Apply it with
        `vectors @ R.T`, the same for positions, velocities and spins. Afterwards the secondary is at
        (distance, 0, 0), its velocity has no z part, and it moves counter-clockwise seen from +z.

    The plane is the one the pair moves in at this moment. A head-on pair (velocity along the line
    between the nuclei) has no such plane, which is an error.
    """
    position = np.asarray(relative_position, dtype=np.float64)
    velocity = np.asarray(relative_velocity, dtype=np.float64)
    if position.shape != (3,) or velocity.shape != (3,):
        raise ValueError(f"Expected two (3,) vectors, got {position.shape} and {velocity.shape}")
    momentum = np.cross(position, velocity)
    size = np.linalg.norm(position) * np.linalg.norm(velocity)
    if not size > 0 or np.linalg.norm(momentum) < 1e-9 * size:
        raise ValueError("No orbit plane: the relative velocity is along the line between the two nuclei")
    x_axis = position / np.linalg.norm(position)
    z_axis = momentum / np.linalg.norm(momentum)
    return np.stack([x_axis, np.cross(z_axis, x_axis), z_axis])


def disk_angles(spin) -> tuple[float, float]:
    """Turn a disk's spin direction into SPAM's two disk angles.

    SPAM builds each disk flat in the x-y plane, turning counter-clockwise seen from +z, then tilts
    it by theta about the y axis and turns it by phi about the z axis. Its spin axis ends up along
    (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta)). This is the inverse.

    Args:
        spin: (3,), the disk's spin (angular momentum) in the frame SPAM will run in. Only its
            direction matters.

    Returns:
        (phi, theta) in degrees, as SPAM's `phi1`/`theta1` or `phi2`/`theta2`. theta is the angle
        from +z, 0 to 180; phi is the direction of the spin's x-y part, 0 up to 360. A spin exactly
        along z has no such direction, and phi is 0.
    """
    spin = np.asarray(spin, dtype=np.float64)
    if spin.shape != (3,):
        raise ValueError(f"spin has shape {spin.shape}, expected (3,)")
    size = np.linalg.norm(spin)
    if not size > 0:
        raise ValueError("A spin of zero has no direction")
    theta = np.degrees(np.arccos(np.clip(spin[2] / size, -1.0, 1.0)))
    in_plane = np.hypot(spin[0], spin[1])
    phi = np.degrees(np.arctan2(spin[1], spin[0])) % 360.0 if in_plane > 1e-12 * size else 0.0
    return float(phi), float(theta)




def spin_direction(phi: float, theta: float) -> np.ndarray:
    """The direction of a disk's spin, from SPAM's two disk angles. The inverse of `disk_angles`.

    Args:
        phi, theta: in degrees, as SPAM's `phi1`/`theta1` or `phi2`/`theta2`.

    Returns:
        (3,), a unit vector: (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta)).
    """
    phi, theta = np.radians(float(phi)), np.radians(float(theta))
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def rotate_model(model: np.ndarray | list[float], rotation: np.ndarray) -> np.ndarray:
    """The same model in another frame.

    The secondary's position and velocity and both disks' spins are turned by `rotation`, and the spins are
    written back as SPAM's angles. The masses and sizes don't change, and neither does the clock. Turning
    back with `rotation.T` gives the first model again, except that a disk whose spin lands exactly on the
    z axis has no phi, which is written as 0 (`disk_angles`).

    The centers of the two models follow the same path, turned. Their disks are the same disks, but not
    particle for particle: SPAM lays a disk down from its two angles, so the same disk described in a
    turned frame comes out turned about its own spin.

    Args:
        model: the 14 inputs, shape (14,).
        rotation: (3, 3), a rotation matrix whose rows are the new frame's axes, as `orbit_frame_rotation`
            returns. Applied as `vector @ rotation.T`.

    Returns:
        The 14 inputs in the new frame, shape (14,). Angles are in SPAM's ranges: theta 0 to 180, phi 0 up
        to 360.

    Raises:
        ValueError: not 14 values, or `rotation` isn't a rotation matrix (a mirror image is refused too).
    """
    model = _checked_model(model)
    rotation = np.asarray(rotation, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9) \
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-9):
        raise ValueError("rotation must be a (3, 3) rotation matrix: rows of length 1, square to each other")
    turned = model.copy()
    turned[:3] = model[:3] @ rotation.T
    turned[3:6] = model[3:6] @ rotation.T
    for phi, theta in _DISK_ANGLES:
        spin = spin_direction(model[PARAM_INDEX[phi]], model[PARAM_INDEX[theta]])
        turned[PARAM_INDEX[phi]], turned[PARAM_INDEX[theta]] = disk_angles(spin @ rotation.T)
    return turned


# --- Clocks ------------------------------------------------------------------------------------------


def model_at(
    model: np.ndarray | list[float], t: float, config: SimulatorConfig = SimulatorConfig()
) -> np.ndarray:
    """The model at time t: the same encounter, with the clock moved so that t becomes 0.

    Only the secondary's position and velocity change; they are read off the model's own orbit at t. The
    frame, the masses and the sizes stay, and so do the disk angles: they say how each disk is laid down at
    the start of a run, whenever that is.

    Where the orbit comes from:
        t < 0: the path SPAM traces backward from the model (`simulation.search_orbit`). The result traces
            back along that same path, so it has exactly the same earlier history.
        t > 0: a run of the centers from `config`'s start, forward through the model's own moment and on
            (`simulation.simulate_orbit` with `until`). The steps are counted from the row that holds the
            model, not from SPAM's clock, which can sit a part of a step off the model's.
    t is moved to the nearest step (0.001 apart).

    Going to another time and back returns the model closely, not exactly. Without friction SPAM's forward
    run retraces its backward path to about 1e-13. With friction a close pass between the two times leaves
    a gap: measured on a Galaxy Zoo: Mergers model, 2e-5 for a pass at distance 1.4 with `lnl` = 0.1, and
    3e-7 for one at 0.8 with `lnl` = 0.001. A wide pass (distance 9) leaves about 1e-13 either way.

    Args:
        model: the 14 inputs, shape (14,).
        t: the time on the model's clock, from -30 to 30. 0 gives the model back.
        config: the settings the orbit is traced with. For t > 0 that includes the start.

    Returns:
        The 14 inputs of the model at time t, shape (14,).

    Raises:
        ValueError: t isn't a finite number from -30 to 30, or the backward trace stops before t.
    """
    model = _checked_model(model)
    t = float(t)
    if not np.isfinite(t) or abs(t) > sim.SNAPSHOTS_UNTIL:
        raise ValueError(f"t must be a time from {-sim.SNAPSHOTS_UNTIL:g} to {sim.SNAPSHOTS_UNTIL:g}: {t!r}")
    moved = model.copy()
    if abs(t) < sim.TIME_STEP / 2:
        return moved
    if t < 0:
        path = sim.search_orbit(model, config)
        row = int(round(-t / sim.TIME_STEP))
        if row >= len(path):
            raise ValueError(f"the backward trace stops at t = {path[-1, 6]:.3f}, before t = {t}")
        moved[:6] = path[row, :6]
    else:
        steps = int(round(t / sim.TIME_STEP))
        orbit = sim.simulate_orbit(model, config, until=min(t + 3 * sim.TIME_STEP, sim.SNAPSHOTS_UNTIL))
        # The run starts on a row of the backward path, so the model itself is one of its rows: the one
        # about -t_start / step along. Find it by its state, then count on from there.
        near = int(round(-orbit[0, 6] / sim.TIME_STEP))
        rows = np.arange(max(0, near - 3), min(len(orbit), near + 4))
        here = rows[np.argmin(np.abs(orbit[rows, :6] - model[:6]).max(axis=1))]
        if here + steps >= len(orbit):
            raise ValueError(f"t = {t} is too close to {sim.SNAPSHOTS_UNTIL:g}, where a run must end")
        moved[:6] = orbit[here + steps, :6]
    return moved


def find_moca(model: np.ndarray | list[float], config: SimulatorConfig = SimulatorConfig()) -> dict:
    """The model's moca: the moment of closest approach of its most recent pass.

    Found on the path SPAM traces backward from the model (`simulation.find_passes`), so its time is good to
    half a step, 0.0005. Only the mass model and the force settings in `config` matter.

    Returns:
        "t": when the moca is on the model's clock (negative).
        "distance", "speed": the separation and the relative speed there.

    Raises:
        ValueError: no pass back to t = -30, such as a pair still on its first approach.
    """
    passes = sim.find_passes(_checked_model(model), config)
    if not passes:
        raise ValueError(
            f"this model has no moca: no close pass between t = 0 and t = {-sim.SNAPSHOTS_UNTIL:g}"
            " (the pair is still on its first approach, or its pass is older than that)"
        )
    return {key: passes[0][key] for key in ("t", "distance", "speed")}


def _checked_model(model: np.ndarray | list[float]) -> np.ndarray:
    """A model as 14 floats, in a new array."""
    model = np.array(model, dtype=np.float64)
    if model.shape != (len(sim.PARAM_NAMES),):
        raise ValueError(f"a model is {len(sim.PARAM_NAMES)} values, got shape {model.shape}")
    return model
