"""Encounter analysis: one encounter looked at from any moment and in any frame.

A helper beside `simr`, for the characterization experiments and for target work (`tng` imports it).
It imports `simr.simulation` only. Of `simr`, only the Metrics stage imports it, for the metrics that call it.

Terms:
    model           any 14 inputs for SPAM (`simulation.PARAM_NAMES`). A model sets its own clock: t = 0 is
                    the moment its inputs describe.
    pass            one flyby (`simulation.find_passes`).
    moca            the moment of closest approach of a pass; here the most recent one before t = 0.
    model at time t the same encounter with the clock moved so that t becomes 0. Same frame, same galaxies,
                    same disks.
    orbit frame     x toward the secondary, z along the orbit's axis, y completing them, taken at one moment.
    moca model      the model at its moca, written in the orbit frame there: t = 0 is the moca, the secondary
                    is on +x and moves along +y. Ten of its 14 inputs are free (`MOCA_NAMES`).
    viewpoint       the rotation from a moca model's frame to the frame a model was given in (the sky's, for
                    a target): the transpose of the one `to_moca_model` returns.

Frames:
    orbit_frame_rotation    the rotation into the orbit frame at one moment
    rotate_model            the same model in another frame
    spin_direction, disk_angles
                            SPAM's two disk angles -> the disk's spin direction, and back

Clocks:
    model_at                the model at time t: a model anywhere along its own orbit
    find_moca               when the moca is on a model's clock, and the distance and speed there

The moca model:
    to_moca_model           any model -> its moca model, the rotation used, and the moca's time
    from_moca_model         the way back: a moca model at a later time, in the frame it came from
    moca_model, moca_values a moca model from its ten numbers, and the numbers back by name
    viewpoint_rotation, viewpoint_angles
                            a viewpoint as three angles, and back
    parabolic_speed         the speed of a pass that would just escape, from SPAM's own force law

Running and picturing:
    with_lead               the config to run a model with: a start one lead before its moca
    fit_view                where the two centers go in an image so that every moment of a run fits

One galaxy, at one radius (each from SPAM's own force law, so it follows the mass model and the galaxy's size):
    rotation_speed          the speed of a circular orbit
    turning_rate            radians per unit time on that orbit
    escape_speed            the speed needed to leave; always with the 1/r**2 force past the galaxy's edge
    mass_inside             the galaxy's mass within the radius

The tidal predictors (what the literature says should decide a disk's tidal features):
    predictors              every predictor of a moca model: one dict for the orbit and one for each disk
    sweep_time              how long the companion takes to turn one radian about the galaxy, around the moca
    turns_since_moca        a time after the moca, counted in turns of each disk's edge
    viewing_angles          how far the line of sight is from the orbit's axis and from each disk's axis
    tidal_strength, timing_ratio, plain_impulse
                            the formulas on their own, from plain numbers
    THRESHOLDS              the published values the predictors are read against, with their sources

Every function that moves along the orbit takes the `SimulatorConfig`: the path depends on the mass model,
`lnl`, `far_force` and the start, so a moment on it means something only together with those settings.
"""

from dataclasses import replace

import numpy as np

from .simr import simulation as sim
from .simr.simulation import PARAM_INDEX, SimulatorConfig

# The two disks' angle inputs: (phi, theta) for galaxy 1 and for galaxy 2.
_DISK_ANGLES = (("phi1", "theta1"), ("phi2", "theta2"))

# The ten numbers of a moca model, in `moca_model`'s order. In the orbit frame at the moca a disk's tilt
# (the angle between its spin and the orbit's axis; 0 turns with the orbit, 180 against it) is SPAM's theta,
# and its turn (the direction of the spin's part in the orbit plane, from x toward y) is SPAM's phi.
MOCA_NAMES = ("moca_distance", "moca_speed", "mass1", "mass2", "rout1", "rout2", "tilt1", "turn1", "tilt2", "turn2")

# `model_at` reaches a later time with a run of the centers that starts this many steps before the model.
_STEPS_BACK = 10

# `with_lead`'s lead: the time to cover this many rout1 at the moca speed (the simulator's own, for start="pass").
LEAD_FACTOR = sim.LEAD_FACTOR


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
        t > 0: a run of the centers forward from the model (`simulation.simulate_orbit` with `until`). It
            starts a few steps before the model, whatever `config.start` says, so the result is the model's
            own path carried on. The steps are counted from the row that holds the model, not from SPAM's
            clock, which can sit a part of a step off the model's.
    t is moved to the nearest step (0.001 apart).

    Going to another time and back returns the model closely, not exactly. Without friction SPAM's forward
    run retraces its backward path to about 1e-13. With friction a close pass between the two times leaves
    a gap: measured on a Galaxy Zoo: Mergers model, 2e-5 for a pass at distance 1.4 with `lnl` = 0.1, and
    3e-7 for one at 0.8 with `lnl` = 0.001. A wide pass (distance 9) leaves about 1e-13 either way.

    Args:
        model: the 14 inputs, shape (14,).
        t: the time on the model's clock, from -30 to 30. 0 gives the model back.
        config: the settings the orbit is traced with. Its start settings aren't used.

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
        path = _forward_path(model, config, until=t)
        if steps >= len(path):
            raise ValueError(f"t = {t} is too close to {sim.SNAPSHOTS_UNTIL:g}, where a run must end")
        moved[:6] = path[steps, :6]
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


# --- The moca model ----------------------------------------------------------------------------------


def to_moca_model(
    model: np.ndarray | list[float], config: SimulatorConfig = SimulatorConfig()
) -> tuple[np.ndarray, np.ndarray, float]:
    """A model's moca model: the same encounter with its clock at the moca, written in the orbit frame there.

    It is `find_moca`, `model_at`, `orbit_frame_rotation` and `rotate_model` in a row.

    Returns:
        moca_model: the 14 inputs, shape (14,). The secondary is on +x and moves along +y, so `y`, `z` and
            `vz` are 0. `vx` is small and not 0: the moca is found on SPAM's steps, where the velocity is
            only nearly square to the separation. `moca_values` names its numbers.
        rotation: (3, 3), the rotation that was applied, from the model's frame to the orbit frame at the
            moca. Its transpose is the viewpoint (`viewpoint_angles`).
        t_moca: when the moca is on the model's own clock (negative).

    Raises:
        ValueError: the model has no moca (`find_moca`).
    """
    model = _checked_model(model)
    t_moca = find_moca(model, config)["t"]
    at_moca = model_at(model, t_moca, config)
    rotation = orbit_frame_rotation(at_moca[:3], at_moca[3:6])
    turned = rotate_model(at_moca, rotation)
    turned[[1, 2, 5]] = 0.0  # y, z and vz are zero by construction; this drops their rounding
    return turned, rotation, float(t_moca)


def from_moca_model(
    moca_model: np.ndarray | list[float],
    rotation: np.ndarray,
    t: float,
    config: SimulatorConfig = SimulatorConfig(),
) -> np.ndarray:
    """The way back from a moca model: the model at time t after the moca, in the frame it came from.

    With the rotation and time `to_moca_model` gave (`t = -t_moca`), this is the model that went in: closely,
    not exactly (see `model_at`), and with its disk angles in SPAM's ranges. With a rotation of your own
    (`viewpoint_rotation(...).T`) it is a new model: this encounter, seen from that viewpoint, at that time.

    Args:
        moca_model: the 14 inputs of a moca model (or any model; nothing here needs it to be one).
        rotation: (3, 3), from the wanted frame to the moca model's frame, as `to_moca_model` returns.
        t: the time on the moca model's clock, from -30 to 30.
        config: the settings the orbit is traced with.

    Returns:
        The 14 inputs, shape (14,).
    """
    return rotate_model(model_at(moca_model, t, config), np.asarray(rotation, dtype=np.float64).T)


def moca_model(
    moca_distance: float,
    moca_speed: float,
    mass1: float,
    mass2: float,
    rout1: float,
    rout2: float,
    tilt1: float = 0.0,
    turn1: float = 0.0,
    tilt2: float = 0.0,
    turn2: float = 0.0,
) -> np.ndarray:
    """A moca model built from its ten numbers (`MOCA_NAMES`).

    Args:
        moca_distance, moca_speed: the separation and the relative speed at the moca.
        mass1, mass2, rout1, rout2: the two galaxies' masses and disk radii, as in any model.
        tilt1, tilt2: the angle between each disk's spin and the orbit's axis, in degrees, 0 to 180. 0 is a
            disk flat in the orbit plane and turning with the orbit, 180 the same disk turning against it.
        turn1, turn2: the direction of the spin's part in the orbit plane, from x toward y, in degrees, 0 up
            to 360. A flat disk (tilt 0 or 180) has none; give 0.

    Returns:
        The 14 inputs, shape (14,): the secondary at (moca_distance, 0, 0) moving at (0, moca_speed, 0),
        each disk's theta its tilt and its phi its turn.

    Raises:
        ValueError: a distance, speed, mass or radius that isn't positive, or an angle outside its range.
    """
    values = dict(zip(MOCA_NAMES, (moca_distance, moca_speed, mass1, mass2, rout1, rout2, tilt1, turn1, tilt2, turn2)))
    for name, value in values.items():
        if isinstance(value, bool) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number: {value!r}")
    for name in MOCA_NAMES[:6]:
        if not values[name] > 0:
            raise ValueError(f"{name} must be positive: {values[name]!r}")
    for n in (1, 2):
        if not 0 <= values[f"tilt{n}"] <= 180:
            raise ValueError(f"tilt{n} must be from 0 to 180 degrees: {values[f'tilt{n}']!r}")
        if not 0 <= values[f"turn{n}"] < 360:
            raise ValueError(f"turn{n} must be from 0 up to 360 degrees: {values[f'turn{n}']!r}")
    return np.array([moca_distance, 0, 0, 0, moca_speed, 0, mass1, mass2, rout1, rout2,
                     turn1, turn2, tilt1, tilt2], dtype=np.float64)  # fmt: skip


def moca_values(moca_model: np.ndarray | list[float]) -> dict:
    """A moca model's numbers, by name: the inverse of `moca_model`.

    Returns:
        The ten of `MOCA_NAMES`, and "radial_speed": the secondary's speed along the line between the
        centers (`vx`). It is 0 for a built moca model and small for a found one (`to_moca_model`).

    Raises:
        ValueError: not a moca model: the secondary isn't on +x, or isn't moving in the x-y plane toward +y.
    """
    model = _checked_model(moca_model)
    x, y, z, vx, vy, vz = model[:6]
    speed = float(np.hypot(vx, vy))
    if not (x > 0 and vy > 0) or max(abs(y), abs(z)) > 1e-9 * x or abs(vz) > 1e-9 * speed:
        raise ValueError(
            "not a moca model: the secondary must be on +x and moving in the x-y plane toward +y"
            f" (x, y, z = {x!r}, {y!r}, {z!r}; vx, vy, vz = {vx!r}, {vy!r}, {vz!r})"
        )
    values = {"moca_distance": float(x), "moca_speed": speed}
    values.update({name: float(model[PARAM_INDEX[name]]) for name in ("mass1", "mass2", "rout1", "rout2")})
    for n in (1, 2):
        # Written through the spin, so angles given outside SPAM's ranges come back inside them
        turn, tilt = disk_angles(spin_direction(model[PARAM_INDEX[f"phi{n}"]], model[PARAM_INDEX[f"theta{n}"]]))
        values[f"tilt{n}"], values[f"turn{n}"] = tilt, turn
    values = {name: values[name] for name in MOCA_NAMES}
    values["radial_speed"] = float(vx)
    return values


def viewpoint_rotation(view_tilt: float, view_longitude: float, roll: float) -> np.ndarray:
    """A viewpoint as a rotation: from a moca model's frame to the frame it is seen in.

    The seen frame is the sky's: x and y on the sky, z along the line of sight, toward the viewer.

    Args:
        view_tilt: the angle between the line of sight and the orbit's axis, in degrees, 0 to 180. 0 looks
            down on the orbit, which then turns counter-clockwise; 90 sees it edge-on.
        view_longitude: the direction of the line of sight's part in the orbit plane, from x toward y, in
            degrees. With a view tilt of 0 or 180 it has no meaning; give 0.
        roll: the turn of the picture about the line of sight, in degrees.

    Returns:
        (3, 3), applied as `vectors @ R.T`. Its third row is the line of sight written in the moca frame:
        (sin tilt cos longitude, sin tilt sin longitude, cos tilt). All three at 0 is no rotation.
        `from_moca_model` takes its transpose.
    """
    return _turn_z(roll) @ _turn_y(-view_tilt) @ _turn_z(-view_longitude)


def viewpoint_angles(rotation: np.ndarray) -> tuple[float, float, float]:
    """A viewpoint's three angles: the inverse of `viewpoint_rotation`.

    Args:
        rotation: (3, 3), from a moca model's frame to the seen frame. For a model turned with
            `to_moca_model`, that is its returned rotation's transpose.

    Returns:
        (view_tilt, view_longitude, roll) in degrees: 0 to 180, 0 up to 360, 0 up to 360. Looking straight
        down or up the orbit's axis leaves the longitude and the roll as one turn; it is given as the roll.
    """
    rotation = np.asarray(rotation, dtype=np.float64)
    if rotation.shape != (3, 3):
        raise ValueError(f"rotation must be a (3, 3) matrix, got shape {rotation.shape}")
    sight = rotation[2]
    view_tilt = float(np.degrees(np.arccos(np.clip(sight[2], -1.0, 1.0))))
    view_longitude = float(np.degrees(np.arctan2(sight[1], sight[0])) % 360.0) if np.hypot(sight[0], sight[1]) > 1e-12 else 0.0
    rest = rotation @ (_turn_y(-view_tilt) @ _turn_z(-view_longitude)).T
    return view_tilt, view_longitude, float(np.degrees(np.arctan2(rest[1, 0], rest[0, 0])) % 360.0)


def _turn_z(angle: float) -> np.ndarray:
    """A turn about z by `angle` degrees, counter-clockwise seen from +z."""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _turn_y(angle: float) -> np.ndarray:
    """A turn about y by `angle` degrees: takes +z toward +x."""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def parabolic_speed(
    distance: float, mass1: float, mass2: float, config: SimulatorConfig = SimulatorConfig()
) -> float:
    """The relative speed at `distance` of a pair that would just come to rest infinitely far apart.

    From SPAM's own force law, with friction left out: v**2 is twice the pull between the two centers, summed
    from `distance` outward. A pass at this speed is parabolic; faster never returns, slower is bound. With
    `lnl` = 0 SPAM's orbit keeps this speed at every distance. With friction it holds only where it is set.

    Args:
        distance: the separation of the two centers.
        mass1, mass2: the two masses. The pull between the centers is mass1 x galaxy 1's unit force plus
            mass2 x galaxy 2's (`simulation.force`).
        config: sets the mass model, the sizes and `far_force`. With "wallin" the force never falls past
            r = 10, so nothing can escape: a ValueError. Use "inverse_square".
    """
    if not (distance > 0 and mass1 > 0 and mass2 > 0):
        raise ValueError(f"distance and both masses must be positive: {distance!r}, {mass1!r}, {mass2!r}")
    if config.far_force != "inverse_square":
        raise ValueError(
            'parabolic_speed needs far_force="inverse_square": with "wallin" the force stops falling at'
            " r = 10, so no speed escapes"
        )
    pull = lambda r: mass1 * sim.force(r, config, galaxy=1) + mass2 * sim.force(r, config, galaxy=2)  # noqa: E731
    return float(np.sqrt(2 * _summed_outward(pull, distance)))


# --- Running and picturing ---------------------------------------------------------------------------


def with_lead(
    model: np.ndarray | list[float], config: SimulatorConfig = SimulatorConfig(), lead_factor: float = LEAD_FACTOR
) -> tuple[SimulatorConfig, dict]:
    """The config to run a model with: the same settings, starting one lead before the model's moca.

    The lead is `lead_factor` x rout1 / moca speed, the time to cover that many disk radii at the moca speed:
    the simulator's own rule for `start="pass"`. Two things differ from that rule:
        - A moca model's pass is at t = 0, the edge of the simulator's search, where `start="pass"` finds no
          pass. Here a model that is at its closest approach (to within a step) has its moca at t = 0.
        - The start never reaches back past the farthest point since the pass before (the guard), so a
          slow, bound pair's earlier flyby stays out of the run.
    The start is a fixed time, so `config.start` and the other start settings aren't used. Stated from the
    moca, it is the same moment for every model at time t of one encounter.

    Args:
        model: the 14 inputs, shape (14,).
        config: the settings to run with.
        lead_factor: how many rout1 the lead covers at the moca speed. The default is the simulator's, 10.

    Returns:
        config: `config` with `start` set to the start time (negative).
        info: "t_moca" (the moca on the model's clock; 0 for a moca model), "moca_distance", "moca_speed",
            "lead" (the time from the start to the moca), "start", "guard" (True when the turning point, the
            end of the backward trace, or the need to start before t = 0 shortened or moved the start),
            "separation" (the distance between the centers at the start), and "separation_rout1",
            "separation_rout2" (that distance in units of each disk's radius).

    Raises:
        ValueError: the model has no moca (`find_moca`), or `lead_factor` isn't positive.
    """
    model = _checked_model(model)
    if not lead_factor > 0:
        raise ValueError(f"lead_factor must be positive: {lead_factor!r}")
    path = sim.search_orbit(model, config)
    distance = np.linalg.norm(path[:, :3], axis=1)
    ahead = np.linalg.norm(model_at(model, sim.TIME_STEP, config)[:3])
    if distance[1] > distance[0] <= ahead:  # at its closest now, by the rule `find_passes` uses
        row = 0
    else:
        row = int(round(-find_moca(model, config)["t"] / sim.TIME_STEP))
    t_moca, speed = float(path[row, 6]), float(np.linalg.norm(path[row, 3:6]))
    lead = lead_factor * model[PARAM_INDEX["rout1"]] / speed
    start_row = row + int(round(lead / sim.TIME_STEP))
    # Going back from the moca the distance grows until the turning point before it, if there is one
    falling = np.flatnonzero(np.diff(distance[row:]) < 0)
    last_row = len(path) - 1 if falling.size == 0 else row + int(falling[0])
    guard = start_row > last_row
    start_row = max(min(start_row, last_row), 1)  # and a run must start before t = 0
    guard = guard or start_row == 1 and row == 0 and lead < sim.TIME_STEP
    start = float(path[start_row, 6])
    info = {
        "t_moca": t_moca,
        "moca_distance": float(distance[row]),
        "moca_speed": speed,
        "lead": t_moca - start,
        "start": start,
        "guard": bool(guard),
        "separation": float(distance[start_row]),
        "separation_rout1": float(distance[start_row] / model[PARAM_INDEX["rout1"]]),
        "separation_rout2": float(distance[start_row] / model[PARAM_INDEX["rout2"]]),
    }
    return replace(config, start=start), info


def fit_view(
    particles: np.ndarray,
    model: np.ndarray | list[float],
    size: int = 128,
    hold: float = 99.6,
    margin: float = 1.08,
    shift_left: float = 0.08,
) -> tuple[dict, tuple[float, float, float, float]]:
    """Where the two centers go in a square image so that every moment of a run fits.

    The view isn't turned: the model's x stays to the right and its y up, so a moca model is drawn in the
    moca frame, with the line through both centers at the moca level. The primary is on the middle row, so
    the view reaches as far up as down, and every model's x axis is at the same height. Across, the view
    is centered on the particles and then moved so they are drawn `shift_left` of the width left of that.

    Args:
        particles: positions in the model's frame, shape (moments, rows, 2 or more) or (rows, 2 or more):
            columns x and y first. Every row counts, so leave out a center row if there is one. A quick
            run with few particles is enough.
        model: the 14 inputs the particles were run from. Its secondary must not sit over the primary in
            x and y (an image is sized by where the secondary is at t = 0).
        size: the image's width and height in pixels.
        hold: the view holds this percentage of the particles' x and y values; the farthest fall outside.
        margin: the view is this many times wider than what it holds.
        shift_left: how far left of centered the particles are drawn, as a fraction of the width.

    Returns:
        centers: `{"primary_center": (column, row), "secondary_center": (column, row)}`, for `ImageConfig`
            (with `width` and `height` both `size`) or a request's `image` section.
        limits: (x_low, x_high, y_low, y_high), the part of the model's frame the image shows.
    """
    model = _checked_model(model)
    xy = np.asarray(particles, dtype=np.float64)[..., :2].reshape(-1, 2)
    if xy.size == 0 or not np.isfinite(xy).all():
        raise ValueError("particles must hold at least one row of finite x and y values")
    if not (0 < hold <= 100 and margin > 0 and size >= 1):
        raise ValueError(f"hold must be from 0 to 100, margin positive and size at least 1: {hold!r}, {margin!r}, {size!r}")
    if not np.hypot(model[0], model[1]) > 0:
        raise ValueError("the model's secondary sits over the primary in x and y, so no image scale fits")
    low, high = np.percentile(xy, [(100 - hold) / 2, 100 - (100 - hold) / 2], axis=0)
    side = margin * max(high[0] - low[0], 2 * max(abs(low[1]), abs(high[1])))
    if not side > 0:
        raise ValueError("the particles have no extent")
    x_low = (low[0] + high[0]) / 2 - side / 2 + shift_left * side
    y_high = side / 2
    scale = size / side  # pixels per unit of length
    primary = (-x_low * scale - 0.5, y_high * scale - 0.5)  # pixel (c, r) covers c - 0.5 to c + 0.5; rows count down
    secondary = (primary[0] + model[0] * scale, primary[1] - model[1] * scale)
    centers = {"primary_center": (float(primary[0]), float(primary[1])),
               "secondary_center": (float(secondary[0]), float(secondary[1]))}
    return centers, (float(x_low), float(x_low + side), float(y_high - side), float(y_high))


# --- One galaxy, at one radius -----------------------------------------------------------------------


def rotation_speed(
    r: np.ndarray | float, mass: float, config: SimulatorConfig = SimulatorConfig(), galaxy: int = 1
) -> np.ndarray:
    """The speed of a circular orbit at each distance r from a galaxy's center: sqrt(pull x r).

    Inside the disk it is the speed SPAM starts that galaxy's disk particles with.

    Args:
        r: distances from the galaxy's center (SPAM units), any shape, all positive.
        mass: the galaxy's mass (mass1 or mass2).
        config: sets the mass model, `far_force` and the sizes (`simulation.force`).
        galaxy: 1 for the primary's size (`r_half1`) or 2 for the secondary's (`r_half2`).

    Returns:
        The speeds, the same shape as r.
    """
    r = _checked_radius(r, mass)
    return np.sqrt(mass * sim.force(r, config, galaxy) * r)


def turning_rate(
    r: np.ndarray | float, mass: float, config: SimulatorConfig = SimulatorConfig(), galaxy: int = 1
) -> np.ndarray:
    """Radians per unit time on a circular orbit at each distance r: `rotation_speed` / r.

    Arguments as `rotation_speed`. Returns the rates, the same shape as r.
    """
    return rotation_speed(r, mass, config, galaxy) / _checked_radius(r, mass)


def escape_speed(
    r: np.ndarray | float, mass: float, config: SimulatorConfig = SimulatorConfig(), galaxy: int = 1
) -> np.ndarray:
    """The speed needed at each distance r to leave a galaxy for good: v**2 is twice its pull summed from
    r outward.

    The pull past the galaxy's edge is always taken as 1/r**2, whatever the config's `far_force`. With
    "wallin" the force stops falling at r = 10, so the sum has no end and nothing escapes; inside r = 10
    the two settings agree to 0.08%, so this is the escape speed the galaxy would have on its own.

    Arguments as `rotation_speed`. Returns the speeds, the same shape as r.
    """
    r = _checked_radius(r, mass)
    config = replace(config, far_force="inverse_square")
    pull = lambda x: mass * sim.force(x, config, galaxy)  # noqa: E731
    summed = np.array([_summed_outward(pull, start) for start in r.ravel()])
    return np.sqrt(2 * summed).reshape(r.shape)


def mass_inside(
    r: np.ndarray | float, mass: float, config: SimulatorConfig = SimulatorConfig(), galaxy: int = 1
) -> np.ndarray:
    """A galaxy's mass within each distance r of its center, from SPAM's table (`simulation.mass_profile`).

    The table is the unit galaxy's; a galaxy of another size (`r_half1`, `r_half2`) is the same profile
    stretched, M(<r) = mass x m(r / s). Past the galaxy's edge it is all of the galaxy's mass, which under
    Wallin's normalization is about 0.5% short of `mass`.

    Arguments as `rotation_speed`. Returns the masses, the same shape as r.
    """
    r = _checked_radius(r, mass)
    if galaxy not in (1, 2):
        raise ValueError(f"galaxy must be 1 or 2: {galaxy!r}")
    r_half = config.r_half1 if galaxy == 1 else config.r_half2
    scale = 1.0 if r_half is None else r_half / sim.half_mass_radius(config)
    table = sim.mass_profile(config)
    radius = np.concatenate([[0.0], table["radius"]])
    total = np.concatenate([[0.0], table["total"]])
    return mass * np.interp(r / scale, radius, total)


# --- The tidal predictors ----------------------------------------------------------------------------

# The published values the predictors are read against. Guides, not laws: the papers used different galaxy
# models from SPAM's, and every strength threshold was measured for a flat disk turning with the orbit.
# "below" and "above" say what the source found on that side of the value (None: it says nothing there).
THRESHOLDS = (
    {"predictor": "S", "value": 0.070, "below": "no tails", "above": None,
     "source": "Oh et al. 2008, table of models"},
    {"predictor": "S", "value": 0.081, "below": None, "above": "tails",
     "source": "Oh et al. 2008, table of models"},
    {"predictor": "P", "value": 0.05, "below": "no tails", "above": "tails",
     "source": "Oh, Kim & Lee 2015 (looser than S)"},
    {"predictor": "alpha", "value": 1.0, "below": None, "above": None,
     "source": "D'Onghia et al. 2010: the response peaks near 1, about 2 wide, for a disk turning with the orbit"},
    {"predictor": "binding_depth", "value": 2.5, "below": "long tails", "above": "tails suppressed",
     "source": "Dubinski, Mihos & Hernquist 1999"},
    {"predictor": "binding_depth", "value": 2.55, "below": "substantial tails", "above": None,
     "source": "Springel & White 1999"},
    {"predictor": "binding_depth", "value": 2.83, "below": None, "above": "no tails",
     "source": "Springel & White 1999"},
    {"predictor": "tilt", "value": 45.0, "below": "bridges possible", "above": None,
     "source": "Toomre & Toomre 1972: bridges need a tilt below about 30 to 45 degrees"},
    {"predictor": "tilt", "value": 60.0, "below": None, "above": "no bridges",
     "source": "Toomre & Toomre 1972"},
    {"predictor": "reach", "value": 1.0, "below": "the pass goes through the disk: S isn't trusted", "above": None,
     "source": "Springel & White 1999's close passes fall off the S relation"},
    {"predictor": "orbit_shape", "value": 1.0, "below": "bound", "above": "never returns",
     "source": "definition: 1 is a parabolic pass"},
)  # fmt: skip

# The numbers `predictors` gives for each disk, in order.
DISK_PREDICTORS = ("tilt", "turn", "P", "S", "alpha", "signed_alpha", "impulse", "impulse_over_rotation",
                   "binding_depth", "reach", "rotation_speed", "turning_rate", "escape_speed", "mass_inside",
                   "felt_mass", "speed_match", "in_plane_share")  # fmt: skip
ORBIT_PREDICTORS = ("moca_distance", "moca_speed", "mass_ratio", "orbit_shape", "sweep_time", "parabolic_speed")
THROUGH_DISK = ("crossing", "crosses", "through", "height", "strength_at_pass")

# `through_disk`'s "crossing" when the companion doesn't cross the disk's plane: far past any disk, and finite
# so a catalog can hold it. Its "crosses" says which it is.
NO_CROSSING = 1e6


def tidal_strength(companion_mass: float, mass_inside: float, radius: float, distance: float) -> float:
    """The tidal strength P: (companion's mass / the galaxy's mass inside `radius`) x (radius / distance)**3.

    The companion's tidal pull across the disk at the moca over the galaxy's own pull at the disk's edge
    (Oh, Kim & Lee 2015, eq. 5). It knows nothing of speeds.
    """
    _all_positive(companion_mass=companion_mass, mass_inside=mass_inside, radius=radius, distance=distance)
    return float(companion_mass / mass_inside * (radius / distance) ** 3)


def timing_ratio(turning_rate: float, distance: float, speed: float) -> float:
    """The timing ratio alpha: the disk's turning rate x the moca distance / the moca speed.

    How far the disk turns while the companion goes by (D'Onghia et al. 2010). Near 1 the pass keeps step
    with the disk and, for a disk turning with the orbit, the response is strongest.
    """
    _all_positive(turning_rate=turning_rate, distance=distance, speed=speed)
    return float(turning_rate * distance / speed)


def plain_impulse(companion_mass: float, radius: float, distance: float, speed: float) -> float:
    """The speed a fast, straight pass gives a star at `radius`: 2 x companion's mass x radius /
    (distance**2 x speed).

    The limit of a disk that doesn't turn during the pass (D'Onghia et al. 2010, eq. 24, with G = 1), so
    it is blind to which way the disk spins.
    """
    _all_positive(companion_mass=companion_mass, radius=radius, distance=distance, speed=speed)
    return float(2 * companion_mass * radius / (distance**2 * speed))


def sweep_time(moca_model: np.ndarray | list[float], config: SimulatorConfig = SimulatorConfig()) -> float:
    """How long the companion takes to turn through one radian about the other galaxy, around the moca.

    Read off SPAM's orbit of the two centers: from the moment the line between them is half a radian
    short of where it points at the moca, to the moment it is half a radian past. It is the same seen
    from either galaxy. A fast, nearly straight pass gives 2 tan(1/2) x distance / speed, 1.093 of them;
    a parabola between point masses 1.044, and a bound pass less.

    Args:
        moca_model: the 14 inputs of a moca model (`moca_model`, `to_moca_model`).
        config: the settings the orbit is traced with. Its start settings aren't used.

    Raises:
        ValueError: not a moca model, or the orbit doesn't turn half a radian within t = 30 either side.
    """
    model = _checked_model(moca_model)
    values = moca_values(model)
    before = sim.search_orbit(model, config)
    crossings = [_time_at_angle(before, -0.5)]
    until = min(max(4 * values["moca_distance"] / values["moca_speed"], 0.1), sim.SNAPSHOTS_UNTIL)
    while True:
        crossings.append(_time_at_angle(_forward_path(model, config, until), 0.5))
        if crossings[-1] is not None or until >= sim.SNAPSHOTS_UNTIL:
            break
        crossings.pop()
        until = min(4 * until, sim.SNAPSHOTS_UNTIL)
    if None in crossings:
        raise ValueError(
            f"the orbit doesn't turn half a radian within t = {sim.SNAPSHOTS_UNTIL:g} of the moca"
            f" (distance {values['moca_distance']:g}, speed {values['moca_speed']:g})"
        )
    return float(crossings[0] + crossings[1])


def predictors(moca_model: np.ndarray | list[float], config: SimulatorConfig = SimulatorConfig()) -> dict:
    """Every tidal predictor of a moca model: what the literature says should decide each disk's features.

    All of it comes from the two centers' orbit and SPAM's force law; no particles are run. Each disk has
    its own numbers, with the other galaxy as its companion. Read them against `THRESHOLDS`.

    Args:
        moca_model: the 14 inputs of a moca model. Any other model goes through `to_moca_model` first.
        config: sets the mass model, the sizes, `far_force` and friction.

    Returns:
        A dict of three dicts of plain numbers.

        "orbit" (`ORBIT_PREDICTORS`):
            "moca_distance", "moca_speed": d and V.
            "mass_ratio": mass2 / mass1.
            "orbit_shape": V / the parabolic speed at d. 1 is parabolic, above it the pair never returns,
                below it is bound. Its square is kinetic / |potential| energy at the moca. Always with the
                1/r**2 force past each galaxy's edge.
            "sweep_time": `sweep_time`.
            "parabolic_speed": `parabolic_speed` at d, with that force.
        "disk1", "disk2" (`DISK_PREDICTORS`), for a disk of radius R = its rout:
            "tilt", "turn": the disk's two angles (`MOCA_NAMES`).
            "P": `tidal_strength`, with the galaxy's mass inside R and the companion's whole mass.
            "S": the impulse strength, P x sweep_time x the turning rate at R (Oh et al. 2008, eq. 3).
            "alpha": `timing_ratio`, with the turning rate at R.
            "signed_alpha": alpha for a disk turning with the orbit (tilt below 90), -alpha against it,
                0 at exactly 90.
            "impulse": `plain_impulse` at R.
            "impulse_over_rotation": the impulse / the rotation speed at R.
            "binding_depth": escape speed / rotation speed at R / 2.
            "reach": d / R. Below 1 the pass goes through the disk.
            "rotation_speed", "turning_rate", "escape_speed", "mass_inside": the galaxy's own, at R.
            "felt_mass": the companion's whole mass / the galaxy's mass inside R. P is felt_mass / reach**3.
            "speed_match": the rotation speed at R / the parabolic speed. alpha is reach x speed_match /
                orbit_shape.
            "in_plane_share": 1 - sin(tilt)**2 cos(turn)**2, the share of the companion's pull at the moca
                that lies in the disk's plane. 1 for a flat disk, 0 for a disk square to the line between
                the centers.

    Raises:
        ValueError: not a moca model, or `sweep_time` can't be measured.
    """
    values = moca_values(moca_model)
    d, speed = values["moca_distance"], values["moca_speed"]
    falls = replace(config, far_force="inverse_square")
    swept = sweep_time(moca_model, config)
    parabolic = parabolic_speed(d, values["mass1"], values["mass2"], falls)
    out = {"orbit": {
        "moca_distance": d,
        "moca_speed": speed,
        "mass_ratio": values["mass2"] / values["mass1"],
        "orbit_shape": speed / parabolic,
        "sweep_time": swept,
        "parabolic_speed": parabolic,
    }}  # fmt: skip
    for n in (1, 2):
        mass, companion, radius = values[f"mass{n}"], values[f"mass{3 - n}"], values[f"rout{n}"]
        tilt = values[f"tilt{n}"]
        rotation, turning = (float(f(radius, mass, config, n)) for f in (rotation_speed, turning_rate))
        inside = float(mass_inside(radius, mass, config, n))
        strength = tidal_strength(companion, inside, radius, d)
        alpha = timing_ratio(turning, d, speed)
        impulse = plain_impulse(companion, radius, d, speed)
        half = radius / 2
        disk = {
            "tilt": tilt,
            "turn": values[f"turn{n}"],
            "P": strength,
            "S": strength * swept * turning,
            "alpha": alpha,
            "signed_alpha": float(np.sign(90.0 - tilt)) * alpha,
            "impulse": impulse,
            "impulse_over_rotation": impulse / rotation,
            "binding_depth": float(escape_speed(half, mass, config, n) / rotation_speed(half, mass, config, n)),
            "reach": d / radius,
            "rotation_speed": rotation,
            "turning_rate": turning,
            "escape_speed": float(escape_speed(radius, mass, config, n)),
            "mass_inside": inside,
            "felt_mass": companion / inside,
            "speed_match": rotation / parabolic,
            "in_plane_share": float(1 - (np.sin(np.radians(tilt)) * np.cos(np.radians(values[f"turn{n}"]))) ** 2),
        }
        out[f"disk{n}"] = {name: disk[name] for name in DISK_PREDICTORS}
    return out


def through_disk(moca_model: np.ndarray | list[float], config: SimulatorConfig = SimulatorConfig()) -> dict:
    """Whether the companion comes through each disk in the pass, or only near it.

    `reach` says how close the centers come, but not where the companion is against the disk: at the moca it
    may be far above the disk's plane, and meet that plane further out. This follows the companion from the
    moca both ways, out to where the centers next start to close, and takes the plane's nearest crossing.

    Args:
        moca_model: as `to_moca_model` gives it.
        config: the mass model and force settings. Only these matter.

    Returns:
        {"disk1": {...}, "disk2": {...}}, each with the names of `THROUGH_DISK`, all plain numbers:
            "crossing": the companion's distance from the galaxy where it crosses the disk's plane, nearest
                the galaxy, in units of R. `NO_CROSSING` if it doesn't cross, which includes every flat disk.
            "crosses": 1 if it crosses, else 0.
            "through": 1 if "crossing" is below 1, else 0. Over the disk without going through it is
                `reach` below 1 and "through" 0.
            "height": the companion's height above the disk's plane at the moca, in units of R:
                reach x |sin(tilt) cos(turn)|.
            "strength_at_pass": the companion's whole mass / the galaxy's mass inside the moca distance.
    """
    values = moca_values(moca_model)
    d = values["moca_distance"]
    back = sim.search_orbit(moca_model, config)
    ahead = _forward_path(np.asarray(moca_model, dtype=float), config, until=sim.SNAPSHOTS_UNTIL - 0.01)
    out = {}
    for n in (1, 2):
        R, tilt, turn = values[f"rout{n}"], values[f"tilt{n}"], values[f"turn{n}"]
        crossing = NO_CROSSING
        if min(tilt, 180.0 - tilt) >= 1e-9:  # a flat disk's plane holds the whole orbit
            normal = spin_direction(turn, tilt)
            nearest = min(_first_crossing(back, normal), _first_crossing(ahead, normal))
            crossing = nearest / R if nearest < np.inf else NO_CROSSING
        inside = float(mass_inside(d, values[f"mass{n}"], config, n))
        out[f"disk{n}"] = {
            "crossing": float(crossing),
            "crosses": float(crossing < NO_CROSSING),
            "through": float(crossing < 1.0),
            "height": float(d / R * abs(np.sin(np.radians(tilt)) * np.cos(np.radians(turn)))),
            "strength_at_pass": values[f"mass{3 - n}"] / inside,
        }
    return out


def turns_since_moca(
    moca_model: np.ndarray | list[float], time: float, config: SimulatorConfig = SimulatorConfig()
) -> tuple[float, float]:
    """A time after the moca, counted in turns of each disk's edge.

    A disk's features grow on its own clock: a small fast disk is further along than a large slow one at
    the same moment. One turn is the time a star at the disk's edge (its rout) takes to go once around.

    Args:
        moca_model: the 14 inputs of a moca model.
        time: the time since the moca (the negative of `to_moca_model`'s t_moca, for the moment a model
            describes). Negative is before the moca.
        config: sets the mass model and the sizes, which set each disk's turning rate.

    Returns:
        (turns1, turns2): `time` x the turning rate at each disk's rout / 2 pi.

    Raises:
        ValueError: not a moca model.
    """
    values = moca_values(moca_model)
    turns = (float(time) * float(turning_rate(values[f"rout{n}"], values[f"mass{n}"], config, n)) / (2 * np.pi)
             for n in (1, 2))  # fmt: skip
    return tuple(turns)


def viewing_angles(moca_model: np.ndarray | list[float], viewpoint: np.ndarray) -> dict:
    """How far the line of sight is from the orbit's axis and from each disk's axis.

    What a viewer can see of a flat thing depends on how nearly face-on it is. This gives that angle for the
    orbit plane and for each disk. They say nothing about the encounter, only about where it is seen from.

    Args:
        moca_model: the 14 inputs of a moca model.
        viewpoint: (3, 3), the rotation from the moca model's frame to the seen frame, as
            `viewpoint_rotation` gives. For a model that went through `to_moca_model` it is that rotation's
            transpose.

    Returns:
        {"orbit", "disk1", "disk2"} in degrees, each 0 to 90: 0 is face-on, 90 edge-on. Seen from above or
        from below gives the same angle, so which way a disk turns on the sky isn't in it.

    Raises:
        ValueError: not a moca model, or `viewpoint` isn't a (3, 3) rotation.
    """
    values = moca_values(moca_model)
    viewpoint = np.asarray(viewpoint, dtype=np.float64)
    if viewpoint.shape != (3, 3) or not np.allclose(viewpoint @ viewpoint.T, np.eye(3), atol=1e-8):
        raise ValueError("viewpoint must be a (3, 3) rotation")
    sight = viewpoint[2]  # the line of sight, written in the moca frame

    def off(axis: np.ndarray) -> float:
        return float(np.degrees(np.arccos(min(1.0, abs(float(sight @ axis))))))

    return {
        "orbit": off(np.array([0.0, 0.0, 1.0])),
        "disk1": off(spin_direction(values["turn1"], values["tilt1"])),
        "disk2": off(spin_direction(values["turn2"], values["tilt2"])),
    }


def _forward_path(model: np.ndarray, config: SimulatorConfig, until: float) -> np.ndarray:
    """The centers' path from a model onward to about `until`: rows of x, y, z, vx, vy, vz, t, one per step,
    the first the model itself.

    The run starts a few steps before the model, whatever `config.start` says, so the model is one of its
    rows: the one about -t_start / step along. It is found by its state, not by SPAM's clock, which can
    sit a part of a step off the model's."""
    short = replace(config, start=-_STEPS_BACK * sim.TIME_STEP)
    orbit = sim.simulate_orbit(model, short, until=min(until + 3 * sim.TIME_STEP, sim.SNAPSHOTS_UNTIL))
    near = int(round(-orbit[0, 6] / sim.TIME_STEP))
    rows = np.arange(max(0, near - 3), min(len(orbit), near + 4))
    here = rows[np.argmin(np.abs(orbit[rows, :6] - model[:6]).max(axis=1))]
    return orbit[here:]


def _first_crossing(path: np.ndarray, normal: np.ndarray) -> float:
    """The distance from the center where a path leaving its closest approach first crosses the plane through
    the center with this normal. Only the part moving away counts, so a later pass isn't read as this one.
    inf if it doesn't cross; the first point's distance if it starts on the plane."""
    closing = np.flatnonzero(np.diff(np.linalg.norm(path[:, :3], axis=1)) < 0)
    if closing.size:
        path = path[: closing[0] + 1]
    side = path[:, :3] @ normal
    if side[0] == 0:
        return float(np.linalg.norm(path[0, :3]))
    flips = np.flatnonzero(np.sign(side[1:]) != np.sign(side[:-1]))
    if flips.size == 0:
        return np.inf
    i = flips[0]
    point = path[i, :3] + side[i] / (side[i] - side[i + 1]) * (path[i + 1, :3] - path[i, :3])
    return float(np.linalg.norm(point))


def _time_at_angle(path: np.ndarray, angle: float) -> float | None:
    """How many time units along a path (rows one step apart, the first on +x) the secondary's direction
    in the x-y plane first reaches `angle` radians; None if it doesn't."""
    turned = np.unwrap(np.arctan2(path[:, 1], path[:, 0]))
    past = np.nonzero(turned >= angle if angle > 0 else turned <= angle)[0]
    if len(past) == 0 or past[0] == 0:
        return None
    k = past[0]
    return float((k - 1 + (angle - turned[k - 1]) / (turned[k] - turned[k - 1])) * sim.TIME_STEP)


def _all_positive(**values: float) -> None:
    for name, value in values.items():
        if isinstance(value, bool) or not (np.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive number: {value!r}")


def _summed_outward(pull, distance: float) -> float:
    """A pull (a function of distance) summed from `distance` to infinity. Past the grid it falls as 1/r**2."""
    r = np.geomspace(distance, max(1e4, 1e3 * distance), 200_001)
    values = pull(r)
    return float(np.sum((values[1:] + values[:-1]) / 2 * np.diff(r)) + values[-1] * r[-1])


def _checked_radius(r: np.ndarray | float, mass: float) -> np.ndarray:
    """Distances as a float array, after checking that they and the mass are positive."""
    r = np.asarray(r, dtype=np.float64)
    if not (np.all(r > 0) and mass > 0):
        raise ValueError(f"every r and the mass must be positive: {r!r}, {mass!r}")
    return r


def _checked_model(model: np.ndarray | list[float]) -> np.ndarray:
    """A model as 14 floats, in a new array."""
    model = np.array(model, dtype=np.float64)
    if model.shape != (len(sim.PARAM_NAMES),):
        raise ValueError(f"a model is {len(sim.PARAM_NAMES)} values, got shape {model.shape}")
    return model
