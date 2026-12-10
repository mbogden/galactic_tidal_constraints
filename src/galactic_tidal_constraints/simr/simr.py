"""SIMR workflow: run the simulations and images a request asks for, for many models, and return the
requested data.

A request is a plain dict, shaped like the config file (Step 11):

    request = {
        "run": {"return": ["sim.orbit", "sim.particles", "img.model"]},
        "simulator": [{"lnl": 0.1}, {"lnl": 0.01}],   # one dict or a list; each becomes a SimulatorConfig
        "image": [{}, {"blur_sigma": 1.0}],           # one dict or a list; each becomes an ImageConfig
        "sim_metrics": [{"method": "closest_approach", "inputs": ["sim.search_orbit"], "select": "distance"}],
        "img_metrics": [{"method": "absolute_difference", "inputs": ["img.model", "img.unperturbed"]}],
    }
    result = run(models, request)
    result.data["sim.orbit"][12, 1]       # model 12's orbit from simulator entry 1
    result.data["img.model"][12, 1, 0]    # its image from image entry 0
    result.sim_metrics[12, 1, 0]          # its closest-approach distance (entry 0 of sim_metrics)
    result.img_metrics[12, 1, 0, 0]       # its image difference (entry 0 of img_metrics)

Every model runs on every simulator entry, with that entry's seed (`SimulatorConfig.seed`, 0 by default),
and every simulation is imaged with every image entry. Only what `return` and `save` name is computed:
asking only for "sim.orbit" never runs particles, and an image computes (or loads) only the particles it
needs. Simulated arrays and images come back as float32 (`PLAN.md`, Precision).

Metrics (the Metrics stage, `simr/metrics.py`) are computed whenever their sections list entries, and
always come back in the result; they aren't part of run.return. With an output, their values and the
composite are written to the run's record in the catalog (`load_metrics` reads them back). Every `sim_metrics`
entry runs on every simulation, and every `img_metrics` entry on every (simulation, image) pair, with no
per-entry filters. A metric's inputs are simr items; simr computes (or loads) what they need even when
nothing else asks for those items, so an orbit-only request with `sim_metrics` never builds an image.
One item isn't simulated at all: `sim.model`, the 14 inputs themselves, so a metric worked out from them
alone (with `needs_config`, the simulator's settings too) runs nothing but its own code.
Entries are checked against the metrics table (`metrics.METHODS`) before anything runs.

A `composite` section turns the scalar metrics into one number per model (`metrics.composite`, a weighted
mean over every cell of both levels), returned as `result.composite`:

    "composite": {"sim_weights": [[0.5, 0.5]]}   # one weight per sim_metrics cell: (simulator, entry)
    "composite": {}                              # equal weights for every entry that gives one float

With no section (or null) there is no composite.

An input named "ext.<key>" is an external: the entry under <key> in the `externals` dict given to `run`,
holding an array from outside the run (a target orbit, image or particles), or a path to its .npy file:

    request = {"sim_metrics": [{"method": "pca_difference", "inputs": ["ext.tng_particles", "sim.particles"]}]}
    result = run(models, request, externals={"tng_particles": array})

The request holds only the name; the array takes the input kind of the place it's used. Every external a
metric uses is loaded once and checked before anything is simulated (see `run`). Every input name has a
prefix that says where it comes from: sim., img., drv. (a derived entry) or ext.

A `snapshots` section gives the times one run of each model is looked at, in SPAM time (now = 0, increasing,
at most 30):

    request = {"run": {"return": ["sim.snapshots", "sim.snapshot_times"]},
               "snapshots": {"times": [-2.0, -1.0, 0.0, 1.5]}}
    result.data["sim.snapshots"][12, 1]        # (4, n1 + n2 + 1, 6): model 12's particles at the four moments
    result.data["sim.snapshot_times"][12, 1]   # (4,): SPAM's own time at each (each time is moved to a step)

The same times are used for every model and simulator entry. A time before a simulation's start fails that
simulation, like any other error in it. "img.snapshots" is one image per moment, (T, height, width), in the
model's frame; saving it alone keeps the pictures of a run without its particles. Metric and derived entries
can't take the snapshot items yet.

With an output (`run(..., output=...)`), every run is recorded in a catalog, whether or not it saves data.
The output is a folder or a `.json` file, told apart by name:

    runs/        a folder: runs/catalog.json, plus one folder per model for the data run.save names
    gen_07.json  a catalog file on its own: no model data, so run.save with it is an error
    runs/x.txt   any other extension is an error

In a folder, saving ("run": {"save": [...]}) writes one folder per model:

    <output>/
        catalog.json                  "models": id -> 14 parameters, every model a run here has used;
                                      "runs": one record per run here (see `run`)
        externals/<hash>.npy          an external run.save named ("ext.<key>"), stored once by its hash
        derived/<hash>.npy            a once-per-run derived array run.save named ("drv.<name>")
        model_000000/                 one folder per model id
            model.json                the model's record: its 14 parameters, each saved simulation by
                                      name ("sim_00" for simulator entry 0) with its config, timing, files,
                                      code, and each saved image entry ("img_0000") with its config and
                                      files (simulation -> item -> path)
            simulations/
                sim_00_particles.npy  one file per saved array: <simulation>_<item>.npy
                sim_00_orbit.npy
            images/
                sim_00_img_0000_model.npy   one file per saved image: <simulation>_<image>_<item>.npy
            derived/                  derived arrays made from this model's data that run.save named
                sim_00_drv_<name>.npy            one made per simulation
                sim_00_img_0000_drv_<name>.npy   one made per image

A run's models are matched exactly against the catalog: a model already there uses its folder, and a new
one gets the next id at the bottom, so folders stay the same however runs order or overlap their models.
One run at a time per output.

Each .npy is written to a temporary name and renamed into place, and only then does model.json (written
the same way) list it, so an array counts as saved only if model.json lists it. `load_model`,
`load_simulation` and `load_images` read them back.

With an output folder, saved data is used again. A simulation counts as already saved when model.json
lists its name ("sim_00" for entry 0) with exactly this entry's config. Then anything requested that it
already has is loaded instead of computed, and nothing it has is written again; arrays it's missing are
computed and added. A saved simulation with a different config is neither used nor changed (a warning is
logged). The code versions aren't compared: model.json records them, and higher-level code can check.
A saved image is used again when both its image entry's config and its simulation's config match; then
no simulation runs just to make it again.

A simulation (one model on one simulator entry) fails as a whole when computing any requested item
raises an error, or when a simulated array holds NaN or inf. The run moves on: its cells hold None, nothing
is saved for it, and nothing is recorded in model.json, so a later run retries it. The error is logged with
its traceback. Errors while writing files stop the run. An image (one simulation with one image entry)
fails on its own, the same way, and leaves its simulation alone; a failed simulation's images are
"skipped". Each simulation's and image's status, time and error come back in the result, and a run with an
output adds them to its record in catalog.json.
"""

import builtins
import hashlib
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
import types
import typing
from concurrent.futures import BrokenExecutor
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from galactic_tidal_constraints.simr import derived
from galactic_tidal_constraints.simr import image_creator as img
from galactic_tidal_constraints.simr import metrics
from galactic_tidal_constraints.simr import simulation as sim
from galactic_tidal_constraints.simr.image_creator import ImageConfig
from galactic_tidal_constraints.simr.simulation import SimulatorConfig

logger = logging.getLogger(__name__)


def _particles(params, config):
    return sim.simulate_particles(params, config).astype(np.float32)


def _unperturbed(params, config):
    return sim.unperturbed_particles(params, config).astype(np.float32)


def _orbit(params, config):
    return sim.simulate_orbit(params, config).astype(np.float32)


def _search_orbit(params, config):
    return sim.search_orbit(params, config).astype(np.float32)


def _timing(params, config):
    return sim.get_timing(params, config)


def _snapshots(params, config, times):
    """One run looked at `times`: the particles at each moment, and SPAM's own time at each."""
    particles, snapshot_times = sim.simulate_snapshots(params, times, config)
    return particles.astype(np.float32), snapshot_times.astype(np.float32)


def _snapshot_times(params, config, times):
    """SPAM's own time at each of `times`, without the particles: they don't change when a moment falls,
    so the run is made with one particle per disk."""
    return sim.simulate_snapshots(params, times, replace(config, n1=1, n2=1))[1].astype(np.float32)


# The data the Simulator stage can hand back, by name. Each is indexed [model, simulator].
#   sim.particles:    every particle at the end of the run, (n1 + n2 + 1, 6), float32
#   sim.unperturbed:  the same disks placed at today's centers with no steps, (n1 + n2 + 1, 6), float32
#   sim.orbit:        the secondary's center at every step, (n_steps + 1, 7), float32
#   sim.search_orbit: the secondary's center from now back to t = -30, the path every run's start lies
#                     on, (about 30001, 7), float32
#   sim.timing:       the dict from `sim.get_timing` (start time, steps, which pass)
#   sim.snapshots:      every particle at each of the request's snapshot times, from one run,
#                       (T, n1 + n2 + 1, 6), float32
#   sim.snapshot_times: SPAM's own time at each of those moments, (T,), float32
# The two snapshot items also take the request's times (the `snapshots` section), and one run gives both
# (`_simulate`).
SIM_DATA = {
    "sim.particles": _particles,
    "sim.unperturbed": _unperturbed,
    "sim.orbit": _orbit,
    "sim.search_orbit": _search_orbit,
    "sim.timing": _timing,
    "sim.snapshots": _snapshots,
    "sim.snapshot_times": _snapshot_times,
}
# The simulator items made from the request's `snapshots` section: one run of a model, looked at several
# times.
SIM_SNAPSHOT_DATA = ("sim.snapshots", "sim.snapshot_times")


def _model_image(values, params, sim_config, image_config):
    return img.create_image(values["sim.particles"], params, sim_config.n1, sim_config.n2, image_config)


def _unperturbed_image(values, params, sim_config, image_config):
    return img.create_image(values["sim.unperturbed"], params, sim_config.n1, sim_config.n2, image_config)


def _snapshot_images(values, params, sim_config, image_config):
    return img.create_snapshot_images(values["sim.snapshots"], params, sim_config.n1, sim_config.n2, image_config)


# The data the Image Creator stage can hand back, by name: (the `sim` items it's made from, how). Each is
# indexed [model, simulator, image]: float32 (height, width), values in [0, 1]. Asking for one makes simr
# compute (or load) the `sim` items it needs, whether or not those are returned or saved.
#   img.model:       the particles at the end of the run
#   img.unperturbed: the same disks placed at today's centers with no steps, in the same frame
#   img.snapshots:   one image per snapshot time, in the same frame: (T, height, width)
IMAGE_DATA = {
    "img.model": (("sim.particles",), _model_image),
    "img.unperturbed": (("sim.unperturbed",), _unperturbed_image),
    "img.snapshots": (("sim.snapshots",), _snapshot_images),
}
# Everything made from the request's `snapshots` section. Naming one needs the section; none is a metric
# or derived input yet; and one saved at other times than a request's is neither used nor changed.
SNAPSHOT_DATA = (*SIM_SNAPSHOT_DATA, "img.snapshots")

# While a run collects results, its statuses are written to the catalog at most this often (and at the end).
CATALOG_WRITE_SECONDS = 60.0

REQUEST_KEYS = ("run", "simulator", "image", "snapshots", "derived", "sim_metrics", "img_metrics", "composite")
SNAPSHOT_KEYS = ("times",)
COMPOSITE_KEYS = ("sim_weights", "img_weights")
DERIVED_ENTRY_KEYS = ("name", "method", "inputs", "params")
# What simr records in a filled-in derived entry (`SimrResult.config`, the catalog). A request may hold them,
# so a recorded config runs again as it is, but they're ignored: simr always works them out again.
DERIVED_RECORDED_KEYS = ("level", "shape", "hash")
# How often a derived entry is computed, from the inputs it's made from: once for the run (externals
# only), per simulation (any sim.* item) or per image (any img.* item). Later ones include earlier ones.
DERIVED_LEVELS = ("run", "sim", "img")
# How a request names an external: "ext.<key>", for the array given to `run` under <key>. So every input
# name says where it comes from: sim. (the simulator), img. (the image creator), drv. (the derived
# section) or ext. (outside the run).
EXTERNAL_PREFIX = "ext."
# What an external's key and a derived entry's name must be: a Python identifier in plain ASCII (letters,
# digits and _, not starting with a digit). So a name never looks like a number, and has no dots. Written
# out, not `str.isidentifier`, which also accepts accented and non-Latin letters.
PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
RUN_KEYS = ("return", "save", "max_return_gb", "max_hours")
# The most data run.return may hold, unless the request says otherwise: "auto" is half the memory this
# process may use (`available_memory`), so 16 GB on a 32 GB node. Returned data all lands in the memory of
# the one process that called `run`, beside whatever its workers on the same node use. A run that would
# return more is stopped before anything is computed.
DEFAULT_MAX_RETURN_GB = "auto"
RETURN_SHARE_OF_MEMORY = 0.5
FALLBACK_MAX_RETURN_GB = 1.0  # for "auto" where the machine's memory can't be read
# The longest a run's simulations may take, in hours of wall time, unless the request says otherwise:
# counted at the worst case (every run from t = -30) and spread over all the run's workers. A run that
# could take longer is stopped before anything is computed.
DEFAULT_MAX_HOURS = 4.0
METRIC_ENTRY_KEYS = ("method", "inputs", "select", "params")
SNAPSHOTS_LATER = "snapshots can only be returned and saved for now"

# The input kind (metrics.INPUT_KINDS) each simulator item satisfies as a metric input; img.* items are
# all "image", and sim.timing (a dict) is no metric input at all. Nor are the snapshot items, yet: a stack
# of moments will get input kinds of its own with the first metric that reads one.
SIM_INPUT_KINDS = {
    "sim.orbit": "orbit",
    "sim.search_orbit": "orbit",
    "sim.particles": "particles",
    "sim.unperturbed": "particles",
    "sim.model": "model",  # the task's own 14 inputs: not in SIM_DATA, so asking for it simulates nothing
}


@dataclass
class SimrResult:
    """What `run` hands back.

    Attributes:
        models: the models that ran, shape (N, 14): row m is model m in `data`.
        simulators: the simulator entries, with every default filled in (seed included): entry s is
            simulator s in `data`.
        images: the image entries (`ImageConfig`s), likewise: entry i is image i in `data`.
        data: one entry per name in the request's `return` list, and nothing else. Each is a numpy
            object array indexed by the levels its stage depends on: [model, simulator] for "sim.*",
            [model, simulator, image] for "img.*". Each cell holds that run's array (or dict, for
            "sim.timing"), or None if it failed or was skipped.
        sim_metrics: each `sim_metrics` entry's value for each simulation, an object array indexed
            [model, simulator, entry]: a float (a scalar method, or `select`) or a dict (a descriptive
            method). A failed or skipped cell holds NaN where the entry gives a float, None where it
            gives a dict. Metrics always come back when the request lists them; they aren't part of
            run.return. Shape (N, S, 0) with no entries.
        img_metrics: likewise for each `img_metrics` entry per image, [model, simulator, image, entry].
        composite: with a `composite` section, one float64 per model, shape (N,): the weighted mean of
            its metric cells (`metrics.composite`); NaN for a model whose cell with a nonzero weight
            failed or was skipped. None with no section.
        sim_metric_configs, img_metric_configs: the filled-in entries, each `{"method", "inputs",
            "select" (None when absent), "params"}` with every setting's default filled in, so
            `sim_metrics[..., k]` is `sim_metric_configs[k]` (and the same at the image level).
        composite_weights: the weights the composite used, filled in: `{"sim_weights": (simulator,
            entry), "img_weights": (simulator, image, entry)}` as nested lists, one key per level that
            has entries. None with no section.
        derived_configs: the filled-in `derived` entries, in order: each `{"name", "method", "inputs",
            "params" (every default filled in), "level"}`, where "level" is how often it's computed
            ("run": once, from externals only). One computed for the run also records the "shape" and
            "hash" (`array_hash`) of its array. Metrics name an entry as "drv.<name>".
        externals: a record of each external the metrics used, by key: `{"source": the path it was
            loaded from, or "memory"; "shape"; "hash": `array_hash` of its data as the metrics saw it}`.
            Empty when no metric uses one. The same dict goes in the catalog's run record.
        config: the whole request with every default filled in, as plain (JSON-ready) data: "run"
            (return and save), "simulator" and "image" (every field of each entry), "snapshots", "derived",
            "sim_metrics" and "img_metrics" (the filled-in entries), and "composite" (the filled-in
            weights, or None). Exactly what the catalog's run record holds (pairs such as image
            centers are lists), and its own copy, so a run without an output still says what ran;
            saved as JSON, it runs again as a request.
        code: the code that ran (`code_versions`): each repo's commit and whether it had uncommitted
            changes, as the catalog's "code". Read on every run, with or without an output.
        ids: with an output, each row's model id in its catalog (in a folder, its data goes in
            `model_<id>`). All None without an output.
        status, seconds, errors: per stage ("sim", "img", "sim_metrics", "img_metrics"), each indexed
            like that stage's data or values:
            status: "ran", "reused" (saved, and nothing had to be computed), "failed",
                "skipped" (the simulation, or for an image metric the image, it needs failed), or
                "empty" (nothing was requested from the stage, so there was nothing to do; metric
                cells are never "empty": with no entries there are no cells).
                A metric cell is "failed" when its method raised, returned NaN or inf, or returned
                something that doesn't match its declaration; its simulation and image are unaffected.
            seconds: wall time, loading included. A simulation's time doesn't include its images or
                metrics; each metric cell is timed on its own.
            errors: "Type: message" for a failure, else None. The traceback is in the log.
    """

    models: np.ndarray
    simulators: list[SimulatorConfig]
    images: list[ImageConfig]
    data: dict[str, np.ndarray]
    sim_metrics: np.ndarray
    img_metrics: np.ndarray
    composite: np.ndarray | None
    sim_metric_configs: list[dict]
    img_metric_configs: list[dict]
    composite_weights: dict | None
    derived_configs: list[dict]
    externals: dict[str, dict]
    config: dict
    code: dict
    ids: list[str | None]
    status: dict[str, np.ndarray]
    seconds: dict[str, np.ndarray]
    errors: dict[str, np.ndarray]


def run(models: np.ndarray, request: dict, output: str | Path | None = None, map=map,
        externals: dict | None = None) -> SimrResult:
    """Run every model on every simulator entry in `request`; return and save the requested data.

    Args:
        models: the models, shape (N, 14) (one model of shape (14,) also works), in `sim.PARAM_NAMES` order.
        request: a dict with optional sections "run", "simulator" and "image" (see the module docstring).
            run.return (default []): names from `SIM_DATA` and `IMAGE_DATA` to hand back.
            run.max_return_gb (default "auto"; null for no cap): the most data run.return may hold, in
                GB. "auto" is half the memory this process may use (`available_memory`): 16 GB on a
                32 GB node. It all lands in this process's memory, so a run that would return more is a
                ValueError before anything is computed (orbits are counted at their longest; see `plan`).
            run.max_hours (default 4.0; null for no cap): the longest the run's simulations may take,
                in hours of wall time, counted at the worst case (every run from t = -30) and spread
                over all the run's workers (1 for built-in `map`, a pool's own count). A run that
                could take longer is a ValueError before anything is computed.
            run.save (default []): names from `SIM_DATA` and `IMAGE_DATA` to write to `output`.
                Independent of `return`. Also "ext.<key>" (an external some entry uses) and the
                "drv.<name>" of a derived entry made only from externals: each is written once to the
                output folder, named by its data's hash (`externals/<hash>.npy`, `derived/<hash>.npy`),
                and the run's record lists it under "files". The "drv.<name>" of an entry made per
                simulation or per image goes in each model's folder (`derived/`), listed in its
                model.json; those are a record, written by every run that names them, not reused.
            simulator (default one `SimulatorConfig()`): a dict or `SimulatorConfig`, or a list of them.
                Each entry's seed is used for every model, so all models start from the same disk
                pattern (see `SimulatorConfig.seed`).
            image (default one `ImageConfig()`): a dict or `ImageConfig`, or a list of them. Every
                simulation gets every image entry. Centers can be given as lists ([column, row]).
            snapshots (default none; null also means none): `{"times": [...]}`, the moments
                "sim.snapshots", "sim.snapshot_times" and "img.snapshots" hold, in SPAM time (now = 0):
                finite numbers in increasing order, none after 30. Naming one of them without it is a
                ValueError.
            sim_metrics, img_metrics (default none): metric entries, each a dict `{"method", "inputs",
                "select" (optional), "params" (optional)}` (see the module docstring and
                `metrics.METHODS`). One entry or a list; an empty list is allowed and means none.
            composite (default none; null also means none): the weights for one composite per model,
                `{"sim_weights": ..., "img_weights": ...}`, each with one weight per cell of a model
                ((simulator, entry) and (simulator, image, entry)), a key for each level that has
                entries. Weights are finite and not negative, not all zero, and 0 for an entry that
                gives a dict. `{}` gives every entry that gives one float weight 1, and the rest 0.
        output: where to record the run: a folder (its `catalog.json`, plus model folders for the data
            run.save names, and saved data is loaded from there instead of computed) or a `.json` catalog
            file (no model data). A folder is needed when run.save names something; optional otherwise.
            It isn't part of the request because it doesn't change any result.
        map: how the models' work is spread out: built-in `map` (the default) runs one model after
            another in this process; a pool's `map` (e.g. `ProcessPoolExecutor().map`) runs them in
            parallel. Each call handles one model with all its simulator entries, and the same model twice
            is run once. Only this process touches the catalog, writing the statuses so far at most once
            a minute while results arrive. If a worker dies (a broken pool, e.g. a crash in SPAM's
            Fortran), the unfinished models are logged, the catalog keeps the statuses so far with
            "finished" None, and `SimrRunError` is raised; a rerun reuses what was saved.
        externals: arrays from outside the run, by key (letters, digits and _, not starting with a
            digit); the request names one
            as "ext.<key>" (e.g. `{"tng_orbit": orbit, "tng_image": "/data/targets/tng_123/image.npy"}`,
            named "ext.tng_orbit" and "ext.tng_image"). Each value is a
            numeric numpy array, an absolute path to a .npy file, or `{"path": ..., "hash": ...}` to
            also name the hash the file's data must have (`array_hash`; a mismatch is a ValueError).
            Not part of the request, like the models. Each used external's source, shape and hash are
            logged and recorded (`SimrResult.externals`, and the catalog's run record). Before anything is simulated, each external a metric uses is loaded (once), turned
            into float32 and checked: no NaN or inf, the shape of the input kind it's used as
            (`metrics.INPUT_SHAPES`; one external has one kind), and for an image the height and width
            of every image entry. A problem with any of them, or an input naming a key that isn't
            here, is a ValueError. Keys no metric uses are ignored, with one log message. Metrics get
            each external read-only.
            With a pool, the workers share one copy of each external in the node's memory instead of
            getting a copy each (see `_share_externals`), so a pool that uses in-memory or
            non-float32 externals must have all its workers on the node that started the run; under
            an MPI launcher spanning more nodes, that's a ValueError before anything is written.
            float32 .npy files are used in place, so on a disk every node reads they work on any
            number of nodes.

    Returns:
        A `SimrResult`; see its docstring.

    A run with an output adds a record to the catalog's "runs" when it starts and completes it when it ends:
    "started", "finished" (None if the run never got there), "code", "run" (its return and save lists),
    "simulator" and "image" (the full configs), "snapshots" (its times, or None), "sim_metrics" and "img_metrics" (the filled-in entries),
    "composite" (the filled-in weights, or None), "externals" (each used external's source, shape and hash, as in the result),
    "files" (each once-per-run array run.save named -> its file, relative to the output folder),
    "model_ids" (row m's model id), and at the end "status", "seconds" and "errors" (as in the result, as
    lists) and "values": the metric values, {"sim_metrics", "img_metrics"} as nested lists indexed like
    the result's arrays, and "composite" (one per model, or None). JSON has no NaN, so a failed or
    skipped scalar cell is written as null; `load_metrics` gives the arrays back with NaN.
    """
    models, parts, arrays, files, records, hashes, to_save = _prepare(models, request, externals)
    planned = _plan(models, parts, arrays, records, hashes)
    _check_return_cap(planned)
    _check_time_cap(models, parts[2], planned, map)
    for_the_run = {key: arrays[key] for key in hashes}  # the arrays themselves, for run.return
    shared_folder = None
    if arrays and map is not builtins.map:  # a pool: its workers share one copy of each external
        named = {EXTERNAL_PREFIX + key: record for key, record in records.items()}
        arrays, shared_folder = _share_externals(arrays, files, {**named, **hashes})
    try:
        return _run(models, parts, arrays, records, for_the_run, to_save, output, map)
    finally:
        if shared_folder is not None:
            shutil.rmtree(shared_folder, ignore_errors=True)


def _prepare(models, request: dict, externals: dict | None) -> tuple:
    """Everything `run` does before it simulates, shared with `plan`: check the models and the request,
    load, check and hash the externals the entries use, compute the derived entries made only from
    externals, and check what run.save names. Nothing is written.

    Returns (models, parts, arrays, files, records, hashes, to_save): the checked models; `_read_request`'s
    parts; the externals and once-per-run derived arrays by the name a request uses; the file each can be
    mapped from (or None); each external's record by key; each once-per-run derived array's hash; and the
    once-per-run arrays run.save names (`_run_arrays_to_save`)."""
    models = _check_models(models)
    parts = _read_request(request)
    metric_sections, derived_entries = {"sim_metrics": parts[4], "img_metrics": parts[5]}, parts[6]
    arrays, files, records = _read_externals(
        externals, _external_uses(metric_sections, derived_entries), image_configs=parts[3]
    )
    # Derived entries made only from externals are computed here, once, and from then on travel with the
    # externals (as "drv.<name>"): checked, hashed, and shared with a pool's workers the same way.
    hashes = _derive_for_the_run(derived_entries, arrays, files, metric_sections, image_configs=parts[3])
    _check_external_weights(metric_sections, arrays)
    to_save = _run_arrays_to_save(parts[1], arrays, records, hashes)
    return models, parts, arrays, files, records, hashes, to_save


def _check_return_cap(planned: dict) -> None:
    """Stop a run, before anything is computed, whose run.return data would be more than run.max_return_gb:
    it would all be held in this one process's memory."""
    returned = planned["return"]
    if not returned["over_cap"]:
        return
    largest = sorted(returned["items"].items(), key=lambda item: -item[1]["bytes"])
    raise ValueError(
        f"run.return would hold {_bytes_text(returned['bytes'], returned['upper_bound'])} in this process's memory, "
        f"more than run.max_return_gb allows ({_cap_text(planned)}): "
        + ", ".join(f"{name} {_bytes_text(item['bytes'], item['upper_bound'])} ({item['arrays']:,} arrays)"
                    for name, item in largest)
        + ". Save it instead (run.save, with an output folder), return less, or set run.max_return_gb to a "
          "number of GB (null for no cap). simr.plan(models, request) shows the sizes without running"
    )


def _cap_text(planned: dict) -> str:
    """The cap on returned data, as text: "7.74 GB, half of the 15.48 GB this process may use"."""
    cap = f"{planned['max_return_gb']:.3g} GB"
    memory = planned["available_memory_gb"]
    if memory is not None and abs(planned["max_return_gb"] - RETURN_SHARE_OF_MEMORY * memory) < 1e-9:
        return f"{cap}, half of the {memory:.3g} GB this process may use"
    return cap


def _save_needs_a_folder(saved: list[str], output) -> None:
    """run.save writes data, which needs an output folder: no output, or a catalog file, is an error."""
    if saved and (output is None or output_paths(output)[1] is None):
        where = "no output was given" if output is None else f"{output} is a catalog file, not a folder"
        raise ValueError(f"run.save names data to save, which needs an output folder, but {where}")


# The most rows an orbit can have: SPAM steps 0.001 in time and looks back to t = -30. A run's own orbit
# (sim.orbit) is as long as its start is far back, which isn't known until the model runs, so a plan
# counts every orbit at this length: an upper bound.
ORBIT_ROWS_AT_MOST = 30_003
FLOAT32_BYTES = 4


def plan(models: np.ndarray, request: dict, externals: dict | None = None,
         output: str | Path | None = None, time: str | None = None, workers: int = 1,
         speed: dict | None = None) -> dict:
    """What `run` would do with these inputs, without simulating anything or writing anything.

    Every check `run` makes before it simulates is made here too (the models, the request, the
    externals, the derived entries made from them), so a plan that comes back is a run that would start.
    The externals an entry uses are loaded and hashed, and the derived entries made only from them are
    computed, as `run` does first.

    Args:
        models, request, externals: as for `run`.
        output: where the run would record itself. Only its name is checked (run.save needs a folder);
            nothing in it is read or written, so what's already saved there isn't counted.
        time: None (the default: no time estimate, so a plan is instant), or how to count each
            simulation's steps for one: "worst" (every run at its longest, a start at t = -30, unless
            its simulator entry fixes the start) or "exact" (each model's real start, from
            `sim.get_timing`: about 0.03 s per simulation, with no particles run).
        workers: how many processes the run would be spread over, for the wall time.
        speed: this machine's speed, from `measure_speed`; measured now (under a second) when None.

    Returns:
        A plain dict (JSON-ready; `format_plan` prints it):
        "models", "simulators", "image_entries": how many of each.
        "simulations": simulations that would run, models x simulator entries (0 when nothing needs
            one); "sim_items": the items each computes. "images" and "image_items": likewise, per
            simulation and image entry.
        "derived": {"run", "sim", "img"}: arrays computed once for the run, per simulation, per image.
        "metric_cells": {"sim_metrics", "img_metrics"}; "composite": whether one is made per model.
        "externals": each one used, by key: its source, shape, hash and bytes (as float32).
        "return" and "save": {"bytes", "upper_bound", "items": {name: {"arrays", "bytes",
            "upper_bound"}}}: how much data run.return would hold in the calling process's memory,
            and run.save would write (as float32; each .npy adds about 130 bytes). "return" also has
            "over_cap": True when it's more than run.max_return_gb allows, so `run` would refuse to
            start. "max_return_gb" is the cap in GB as it works out here (None for none): with "auto",
            half of "available_memory_gb". Exact for particles
            and images. "upper_bound" is True where an orbit is counted, at the longest an orbit can
            be (`ORBIT_ROWS_AT_MOST` rows, about 840 KB): its real length depends on each model's
            start. "sim.timing" and the metric values are a few numbers each and count as 0.
        "snapshot_times": the request's snapshot times, or None with no `snapshots` section. A
            snapshot run is counted in the sizes (exactly) and in the time, as one more run from the
            start to its last time.
        "time": None, or with `time` given, the estimate (see `_time_estimate`): "core_seconds",
            "wall_seconds" (over `workers`), "steps" ("worst" or "exact"), "particle_steps", "speed"
            and "no_start" (with "exact": simulations whose start couldn't be found; they'd fail).
            It covers the simulations only, not images or metrics, and assumes nothing is reused.
            Also "worst_wall_seconds", the worst case over `workers` whichever way the steps were
            counted, and "over_cap": True when that is more than run.max_hours ("max_hours" in the
            plan; None for no cap), so `run` would refuse to start with that many workers.
    """
    models, parts, arrays, _, records, hashes, _ = _prepare(models, request, externals)
    if output is not None:
        _save_needs_a_folder(parts[1], output)
    planned = _plan(models, parts, arrays, records, hashes)
    if time is not None:
        planned["time"] = _time_estimate(models, parts[2], planned, time, workers, speed)
    return planned


_SPEED: dict | None = None  # this process's measured speed, kept so a run measures it at most once


def _check_time_cap(models: np.ndarray, configs: list, planned: dict, map) -> None:
    """Stop a run, before anything is computed, whose simulations could take longer than run.max_hours:
    the worst case (every run counted at its longest), spread over all the run's workers."""
    global _SPEED
    if planned["max_hours"] is None or not planned["simulations"]:
        return
    workers, limit = _workers(map), planned["max_hours"] * 3600
    particle_steps, _ = _particle_steps(models, configs, planned, "worst")
    if _SPEED is None:
        # No machine is this slow (a microsecond per particle-step, a second per orbit), so a run under the
        # cap even then needn't be timed: most runs are let through here, without measuring anything
        if (particle_steps * 1e-6 + planned["simulations"] * 1.0) / workers <= limit:
            return
        _SPEED = measure_speed()  # once per process
    worst = _time_estimate(models, configs, planned, "worst", workers, _SPEED)
    if worst["wall_seconds"] > limit:
        raise ValueError(
            f"the run's {planned['simulations']:,} simulations could take about "
            f"{_seconds_text(worst['wall_seconds'])} on {workers} worker{'s' if workers != 1 else ''} "
            f"({_seconds_text(worst['core_seconds'])} of one core, every run counted at its longest), more than "
            f"run.max_hours = {planned['max_hours']:g} allows. Use more workers, fewer models or particles, or "
            f'raise run.max_hours (null for no cap). simr.plan(models, request, time="exact", workers=...) '
            f"gives a closer estimate from each model's real start, without running"
        )


# The model `measure_speed` times: SDSS 587722984435351614, an ordinary bound pair.
SPEED_MODEL = (-9.93853, -4.5805, 15.43348, -1.54025, -2.97899, 4.69234, 34.41671, 29.49607, 2.97913, 4.2501,
               301.0, 35.5, 310.80745, 321.98757)
STEPS_AT_MOST = ORBIT_ROWS_AT_MOST - 1  # a run from t = -30
TIME_STEP = 0.001  # SPAM's step, in its time units


def measure_speed() -> dict:
    """This machine's simulation speed, measured with one small run (well under a second).

    SPAM's particles don't pull on each other, so a simulation's time is close to (particles x steps)
    times one number that depends on the machine. Measured on one core, as a pool's workers each use.

    Returns:
        {"seconds_per_particle_step": for `sim.simulate_particles`, about 6e-8 on a 2023 desktop;
        "seconds_per_orbit": for the orbit alone (the start search and the secondary's path), which
        every simulation costs whatever its particle count}.
    """
    params = np.array(SPEED_MODEL)
    config = SimulatorConfig(n1=250, n2=250, start=-5.0)
    steps = sim.get_timing(params, config)["n_steps"]
    seconds = []
    for _ in range(2):  # the best of two: the first also pays for loading the Fortran
        start = time.perf_counter()
        sim.simulate_particles(params, config)
        seconds.append(time.perf_counter() - start)
    start = time.perf_counter()
    sim.search_orbit(params, config)
    orbit = time.perf_counter() - start
    return {"seconds_per_particle_step": min(seconds) / ((config.n1 + config.n2 + 1) * steps),
            "seconds_per_orbit": orbit}


def _time_estimate(models: np.ndarray, configs: list, planned: dict, steps: str, workers: int,
                   speed: dict | None) -> dict:
    """How long a planned run's simulations would take: for each one that runs particles,
    (particles x steps) x the machine's seconds per particle-step, plus the orbit's time for every
    simulation. Images and metrics aren't counted (small beside a particle run), and nothing is taken
    as already saved."""
    if steps not in ("worst", "exact"):
        raise ValueError(f'time must be None, "worst" or "exact": {steps!r}')
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a whole number, 1 or more: {workers!r}")
    speed = measure_speed() if speed is None else speed

    def seconds(particle_steps: int) -> float:
        return particle_steps * speed["seconds_per_particle_step"] + planned["simulations"] * speed["seconds_per_orbit"]

    particle_steps, no_start = _particle_steps(models, configs, planned, steps)
    worst_steps = particle_steps if steps == "worst" else _particle_steps(models, configs, planned, "worst")[0]
    core_seconds, worst_wall = seconds(particle_steps), seconds(worst_steps) / workers
    return {"core_seconds": core_seconds, "wall_seconds": core_seconds / workers, "workers": workers,
            "steps": steps, "particle_steps": particle_steps, "no_start": no_start, "speed": dict(speed),
            "worst_wall_seconds": worst_wall,
            "over_cap": planned["max_hours"] is not None and worst_wall > planned["max_hours"] * 3600}


def _particle_steps(models: np.ndarray, configs: list, planned: dict, steps: str) -> tuple[int, int]:
    """The run's total of particles x steps over every simulation that runs particles, counting each
    run's steps at the worst case ("worst") or from its real start ("exact"); and, with "exact", how
    many simulations have no start to find (they'd fail, and cost nothing)."""
    particle_steps, no_start = 0, 0
    full = "sim.particles" in planned["sim_items"]  # sim.unperturbed takes no steps
    # A snapshot run is one more run, from the start to its last time (sim.snapshot_times alone runs
    # one particle per disk, which counts as nothing)
    last = planned["snapshot_times"][-1] if "sim.snapshots" in planned["sim_items"] else None
    if planned["simulations"] and (full or last is not None):
        for config in configs:
            particles = config.n1 + config.n2 + 1
            if steps == "worst":  # the same for every model
                count = STEPS_AT_MOST if isinstance(config.start, str) else round(-config.start / TIME_STEP)
                runs = count * full + (0 if last is None else max(0, count + round(last / TIME_STEP)))
                particle_steps += particles * runs * len(models)
                continue
            for params in models:
                try:
                    timing = sim.get_timing(params, config)
                except Exception:  # no start to be found
                    no_start += 1
                    continue
                runs = timing["n_steps"] * full
                if last is not None:
                    runs += max(0, round((last - timing["t_start"]) / TIME_STEP))
                particle_steps += particles * runs
    return particle_steps, no_start


def _seconds_text(seconds: float) -> str:
    """A duration for people: "45 seconds", "12.5 minutes", "3.2 hours", "2.1 days"."""
    for unit, scale in (("days", 86400), ("hours", 3600), ("minutes", 60)):
        if seconds >= 1.5 * scale:
            return f"{seconds / scale:.1f} {unit}"
    return f"{seconds:.0f} seconds" if seconds >= 10 else f"{seconds:.1f} seconds"


def _plan(models: np.ndarray, parts: tuple, arrays: dict, records: dict, hashes: dict) -> dict:
    """`plan`, once `_prepare` has checked everything: the counts and sizes. `run` uses it too, for the cap
    on returned data."""
    (returned, saved, configs, image_configs, sim_entries, img_entries, derived_entries, composite_weights,
     max_return_gb, max_hours, snapshot_times) = parts
    made = {f"drv.{entry['name']}": entry for entry in derived_entries}
    by_level = {level: [entry for entry in derived_entries if entry["level"] == level] for level in DERIVED_LEVELS}
    # What a model's task computes, as `_run_model` works it out
    used = sim_entries + img_entries + by_level["sim"] + by_level["img"]
    image_items = list(dict.fromkeys(
        [item for item in returned + saved if _stage(item) == "img"]
        + [name for entry in img_entries + by_level["img"] for name in entry["inputs"] if name in IMAGE_DATA]
    ))
    sim_items = list(dict.fromkeys(
        [item for item in returned + saved if _stage(item) == "sim"]
        + [name for entry in used for name in entry["inputs"] if name in SIM_DATA]
        + [need for item in image_items for need in IMAGE_DATA[item][0]]
    ))
    n, s, i = len(models), len(configs), len(image_configs)

    def size(name: str, config, image_config) -> tuple[int, bool]:
        """One array's bytes as float32, and whether that's an upper bound."""
        if name in hashes or name.startswith(EXTERNAL_PREFIX):
            return arrays[name].nbytes, False
        particles = config.n1 + config.n2 + 1
        if name in ("sim.particles", "sim.unperturbed"):
            return particles * 6 * FLOAT32_BYTES, False
        if name == "sim.snapshots":
            return len(snapshot_times) * particles * 6 * FLOAT32_BYTES, False
        if name == "sim.snapshot_times":
            return len(snapshot_times) * FLOAT32_BYTES, False
        if name in ("sim.orbit", "sim.search_orbit"):
            return ORBIT_ROWS_AT_MOST * 7 * FLOAT32_BYTES, True
        if name in IMAGE_DATA:
            moments = len(snapshot_times) if name == "img.snapshots" else 1
            return moments * image_config.height * image_config.width * FLOAT32_BYTES, False
        if name not in made:
            return 0, False  # sim.timing: a small dict
        entry = made[name]  # a derived array made per simulation or per image: the size of what it's made from
        if derived.METHODS[entry["method"]].output == "image":
            shapes = [arrays[source].nbytes for source in entry["inputs"] if source in arrays]
            return (image_config.height * image_config.width * FLOAT32_BYTES if image_config is not None
                    else (shapes[0] if shapes else 0)), False
        first = entry["inputs"][0]  # one value per row of its first input
        if first in arrays:
            return len(arrays[first]) * FLOAT32_BYTES, False
        if SIM_INPUT_KINDS.get(first) == "orbit":
            return ORBIT_ROWS_AT_MOST * FLOAT32_BYTES, True
        if SIM_INPUT_KINDS.get(first) == "particles":
            return particles * FLOAT32_BYTES, False
        return size(first, config, image_config)

    def total(names: list[str]) -> dict:
        items = {}
        for name in names:
            level = made[name]["level"] if name in made else "run" if name.startswith(EXTERNAL_PREFIX) else _stage(name)
            if level == "run":  # one array for the whole run
                cells = [size(name, None, None)]
            elif level == "sim":
                cells = [size(name, config, None) for config in configs] * n
            else:
                cells = [size(name, config, image_config) for config in configs for image_config in image_configs] * n
            items[name] = {"arrays": len(cells), "bytes": sum(cell[0] for cell in cells),
                           "upper_bound": any(cell[1] for cell in cells)}
        return {"bytes": sum(item["bytes"] for item in items.values()),
                "upper_bound": any(item["upper_bound"] for item in items.values()), "items": items}

    in_memory = total(returned)
    memory = available_memory()
    if max_return_gb == "auto":  # half of what this process may use
        max_return_gb = FALLBACK_MAX_RETURN_GB if memory is None else RETURN_SHARE_OF_MEMORY * memory / 2**30
    in_memory["over_cap"] = max_return_gb is not None and in_memory["bytes"] > max_return_gb * 2**30

    return {
        "models": n,
        "simulators": s,
        "image_entries": i,
        "simulations": n * s if sim_items or by_level["sim"] else 0,
        "sim_items": sim_items,
        "images": n * s * i if image_items else 0,
        "image_items": image_items,
        "derived": {"run": len(by_level["run"]), "sim": n * s * len(by_level["sim"]),
                    "img": n * s * i * len(by_level["img"])},
        "metric_cells": {"sim_metrics": n * s * len(sim_entries), "img_metrics": n * s * i * len(img_entries)},
        "composite": composite_weights is not None,
        "externals": {key: {**record, "bytes": arrays[EXTERNAL_PREFIX + key].nbytes} for key, record in records.items()},
        "return": in_memory,
        "save": total(saved),
        "max_return_gb": max_return_gb,
        "available_memory_gb": None if memory is None else memory / 2**30,
        "max_hours": max_hours,
        "snapshot_times": snapshot_times,
        "time": None,
    }


def _bytes_text(count: int, upper_bound: bool = False) -> str:
    """A byte count for people: "1.50 GB", "840.1 KB", with "up to" in front of an upper bound."""
    for unit, scale in (("GB", 2**30), ("MB", 2**20), ("KB", 2**10)):
        if count >= scale:
            text = f"{count / scale:.2f} {unit}"
            break
    else:
        text = f"{count} bytes"
    return f"up to {text}" if upper_bound else text


def format_plan(plan: dict) -> str:
    """A plan (from `plan`) as text, a few lines to print or log."""
    lines = [
        f"{plan['models']} models x {plan['simulators']} simulator entries x {plan['image_entries']} image entries",
        f"  simulations: {plan['simulations']:,}" + (f" (each computes {', '.join(plan['sim_items'])})"
                                                      if plan["sim_items"] else ""),
        f"  images:      {plan['images']:,}" + (f" (each makes {', '.join(plan['image_items'])})"
                                                 if plan["image_items"] else ""),
        f"  derived:     {plan['derived']['run']:,} once for the run, {plan['derived']['sim']:,} per simulation, "
        f"{plan['derived']['img']:,} per image",
        f"  metrics:     {plan['metric_cells']['sim_metrics']:,} simulation-level cells, "
        f"{plan['metric_cells']['img_metrics']:,} image-level cells"
        + (", and one composite per model" if plan["composite"] else ""),
    ]
    for key, external in plan["externals"].items():
        lines.append(f"  external {key}: shape {tuple(external['shape'])}, {_bytes_text(external['bytes'])}, "
                     f"from {external['source']}")
    for section, what in (("return", "returned in memory"), ("save", "saved to disk")):
        part = plan[section]
        cap = ""
        if section == "return" and part["items"] and plan["max_return_gb"] is not None:
            cap = f" (run.max_return_gb allows {_cap_text(plan)}" \
                  + (": OVER THE CAP, so the run would not start)" if part["over_cap"] else ")")
        lines.append(f"  {what}: {_bytes_text(part['bytes'], part['upper_bound'])}"
                     + ("" if part["items"] else " (nothing)") + cap)
        for name, item in part["items"].items():
            lines.append(f"    {name}: {item['arrays']:,} array{'s' if item['arrays'] != 1 else ''}, "
                         f"{_bytes_text(item['bytes'], item['upper_bound'])}")
    estimate = plan["time"]
    if estimate is not None:
        how = ("every run counted at its longest" if estimate["steps"] == "worst"
               else "each model's real start" + (f"; {estimate['no_start']:,} have no start and would fail"
                                                 if estimate["no_start"] else ""))
        lines.append(f"  time: about {_seconds_text(estimate['core_seconds'])} of one core ({how}); "
                     f"about {_seconds_text(estimate['wall_seconds'])} on {estimate['workers']} worker"
                     f"{'s' if estimate['workers'] != 1 else ''}. Simulations only; nothing taken as already saved")
        if plan["max_hours"] is not None:
            lines.append(f"  worst case on {estimate['workers']} worker{'s' if estimate['workers'] != 1 else ''}: "
                         f"about {_seconds_text(estimate['worst_wall_seconds'])} (run.max_hours allows "
                         f"{plan['max_hours']:g} hours" + (": OVER THE CAP, so the run would not start)"
                                                    if estimate["over_cap"] else ")"))
    return "\n".join(lines)


def _run(models: np.ndarray, parts: tuple, external_arrays: dict, external_records: dict, for_the_run: dict,
         to_save: dict, output, map) -> SimrResult:
    """`run`, once the models, the request and the externals are checked. `external_arrays` holds each
    external a metric uses: the array itself, or (for a pool) the path its workers map it from;
    `external_records` its `{"source", "shape", "hash"}`; `for_the_run` the derived arrays computed once
    for the run, by "drv.<name>"; `to_save` the once-per-run arrays run.save names (`_run_arrays_to_save`)."""
    (returned, saved, configs, image_configs, sim_entries, img_entries, derived_entries, composite_weights,
     max_return_gb, max_hours, snapshot_times) = parts
    catalog_file, root = output_paths(output) if output is not None else (None, None)
    _save_needs_a_folder(saved, output)
    catalog = _open_catalog(catalog_file) if catalog_file is not None else None
    ids = _model_ids(catalog, models) if catalog is not None else [None] * len(models)
    versions = code_versions()
    # The whole request, every default filled in: the result's `config` and the catalog's run record hold
    # the same thing.
    full_config = {
        "run": {"return": returned, "save": saved, "max_return_gb": max_return_gb, "max_hours": max_hours},
        "simulator": [_json_ready(asdict(config)) for config in configs],
        "image": [_json_ready(asdict(config)) for config in image_configs],
        "snapshots": None if snapshot_times is None else {"times": snapshot_times},
        "derived": derived_entries,
        "sim_metrics": sim_entries,
        "img_metrics": img_entries,
        "composite": composite_weights,
    }
    if catalog is not None:
        run_record = {
            "started": _now(),
            "finished": None,
            "code": versions,
            **full_config,
            "externals": external_records,
            "files": _save_run_arrays(root, to_save),
            "model_ids": ids,
        }
        catalog["runs"].append(run_record)
        _write_catalog(catalog_file, catalog)

    shapes = {
        "sim": (len(models), len(configs)),
        "img": (len(models), len(configs), len(image_configs)),
        "sim_metrics": (len(models), len(configs), len(sim_entries)),
        "img_metrics": (len(models), len(configs), len(image_configs), len(img_entries)),
    }
    levels = {f"drv.{entry['name']}": entry["level"] for entry in derived_entries}
    # A derived array computed once for the run comes back as itself; the rest are indexed like their stage's data.
    data = {
        name: for_the_run[name] if levels.get(name) == "run"
        else np.empty(shapes[levels.get(name) or _stage(name)], dtype=object)
        for name in returned
    }
    metric_values = {"sim_metrics": _metric_cells(shapes["sim_metrics"], sim_entries),
                     "img_metrics": _metric_cells(shapes["img_metrics"], img_entries)}
    status = {stage: np.empty(shape, dtype=object) for stage, shape in shapes.items()}
    seconds = {stage: np.zeros(shape) for stage, shape in shapes.items()}
    errors = {stage: np.full(shape, None, dtype=object) for stage, shape in shapes.items()}

    made_from = _derived_made_from(derived_entries, external_records)
    # Rows holding the same model (one id) share their tasks. A run that saves something in a model's folder
    # gets one task per model, with every simulator entry, so no two tasks write one folder. A run that
    # saves nothing there gets one task per simulation, so one model's entries spread over the workers too.
    groups: dict = {}
    for m in range(len(models)):
        groups.setdefault(ids[m] if ids[m] is not None else m, []).append(m)
    everything = list(range(len(configs)))
    split = not any(_stage(name) in ("sim", "img") or levels.get(name) in ("sim", "img") for name in saved)
    work = [(r, numbers) for r in groups.values() for numbers in ([[s] for s in everything] if split else [everything])]
    tasks = [
        _ModelTask(row=r[0], model_id=ids[r[0]], params=models[r[0]], configs=[configs[s] for s in numbers],
                   numbers=numbers, image_configs=image_configs, returned=returned, saved=saved,
                   sim_metric_configs=sim_entries, img_metric_configs=img_entries,
                   derived_configs=derived_entries, externals=external_arrays,
                   derived_made_from=made_from, snapshot_times=snapshot_times,
                   folder=root / f"model_{ids[r[0]]}" if root is not None else None, versions=versions)
        for r, numbers in work
    ]
    last_write = time.monotonic()
    done = 0
    try:
        for (task_rows, numbers), outcome in zip(work, map(_run_model, tasks)):
            for m in task_rows:
                for item in returned:
                    if levels.get(item) == "run":
                        continue  # already whole: the same array for every model
                    for index, value in np.ndenumerate(outcome["data"][item]):
                        # cell by cell: numpy would try to merge equal-shape arrays
                        data[item][(m, numbers[index[0]], *index[1:])] = value
                for stage in metric_values:
                    metric_values[stage][m, numbers] = outcome["metrics"][stage]
                for stage in shapes:
                    status[stage][m, numbers] = outcome["status"][stage]
                    seconds[stage][m, numbers] = outcome["seconds"][stage]
                    errors[stage][m, numbers] = outcome["errors"][stage]
            done += 1
            if catalog is not None and time.monotonic() - last_write >= CATALOG_WRITE_SECONDS:
                _record_status(catalog_file, catalog, run_record, status, seconds, errors, metric_values)
                last_write = time.monotonic()
    except BrokenExecutor as error:  # a worker died: nothing more can come back from the pool
        unfinished = [ids[r[0]] if ids[r[0]] is not None else r[0] for r, _ in work[done:]]
        what = "models"
        if split:  # each task is one simulation: name the model and the simulator entry
            unfinished = [f"{model} {simulation_name(numbers[0])}"
                          for model, (_, numbers) in zip(unfinished, work[done:])]
            what = "simulations"
        logger.error("a worker died (%s); %d of %d %s unfinished: %s", error, len(unfinished), len(work), what,
                     unfinished)
        if catalog is not None:
            _record_status(catalog_file, catalog, run_record, status, seconds, errors, metric_values)
        raise SimrRunError(f"a worker died with {len(unfinished)} {what} unfinished; rerun to resume") from error

    counts = {word: int((status["sim"] == word).sum()) for word in ("ran", "reused", "failed", "empty")}
    logger.info("simr: %d simulations: %d ran, %d reused, %d failed, %d empty (nothing requested)",
                status["sim"].size, *counts.values())
    if any(_stage(name) == "img" for name in returned + saved) or img_entries:
        counts = {word: int((status["img"] == word).sum()) for word in ("ran", "reused", "failed", "skipped")}
        logger.info("simr: %d images: %d ran, %d reused, %d failed, %d skipped (simulation failed)",
                    status["img"].size, *counts.values())
    for stage, label in (("sim_metrics", "simulation-level"), ("img_metrics", "image-level")):
        if status[stage].size:
            counts = {word: int((status[stage] == word).sum()) for word in ("ran", "failed", "skipped")}
            logger.info("simr: %d %s metric cells: %d ran, %d failed, %d skipped",
                        status[stage].size, label, *counts.values())
    composite = None
    if composite_weights is not None:
        composite = metrics.composite(
            sim_metrics=metric_values["sim_metrics"] if "sim_weights" in composite_weights else None,
            img_metrics=metric_values["img_metrics"] if "img_weights" in composite_weights else None,
            sim_weights=composite_weights.get("sim_weights"),
            img_weights=composite_weights.get("img_weights"),
        )
        logger.info("simr: %d composites, %d NaN (a cell they weigh failed or was skipped)",
                    composite.size, int(np.isnan(composite).sum()))
    if catalog is not None:
        run_record["finished"] = _now()
        _record_status(catalog_file, catalog, run_record, status, seconds, errors, metric_values, composite)
    return SimrResult(models=models, simulators=configs, images=image_configs, data=data,
                      sim_metrics=metric_values["sim_metrics"], img_metrics=metric_values["img_metrics"],
                      composite=composite, sim_metric_configs=sim_entries, img_metric_configs=img_entries,
                      composite_weights=composite_weights, derived_configs=derived_entries,
                      externals=external_records, config=json.loads(json.dumps(full_config)), code=versions, ids=ids,
                      status=status, seconds=seconds, errors=errors)


LOG_FORMAT = "%(asctime)s %(levelname)s [%(processName)s] %(name)s: %(message)s"


# Where MPI launchers put each process's rank: OpenMPI's mpirun, then MPICH/Intel MPI.
MPI_RANK_VARIABLES = ("OMPI_COMM_WORLD_RANK", "PMI_RANK")


def configure_logging(level: str | int = "INFO", use_rank: bool = True) -> None:
    """Set up logging for an application: once in the main process, and once in each worker a pool starts
    (as its initializer). Every line names its process, to tell interleaved workers apart: the MPI rank
    ("rank 3") when an MPI launcher set one, else the process name. simr itself never calls this.

    use_rank=False always names the process. For a local pool started under mpirun (as a Slurm job script
    may do), where every process would otherwise read the same rank 0."""
    rank = None
    if use_rank:
        rank = next((os.environ[name] for name in MPI_RANK_VARIABLES if name in os.environ), None)
    log_format = LOG_FORMAT if rank is None else LOG_FORMAT.replace("%(processName)s", f"rank {rank}")
    logging.basicConfig(level=level, format=log_format)


def available_cpus() -> int:
    """The CPUs this process may use: under Slurm, the ones the job was given, not the whole machine."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        return os.cpu_count() or 1


def available_memory() -> int | None:
    """The memory this process may use, in bytes: the machine's RAM, or its container's or job's limit when
    that's lower (a Docker or Slurm memory limit, read from the cgroup; Slurm's SLURM_MEM_PER_NODE). The
    total, not what's free at the moment. None where it can't be read (not Linux)."""
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None
    limits = []
    try:  # this process's cgroup, and every one above it: the lowest limit applies
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, path = line.split(":", 2)
            if controllers == "":  # cgroup v2
                folder, name = Path("/sys/fs/cgroup") / path.lstrip("/"), "memory.max"
            elif "memory" in controllers.split(","):  # cgroup v1
                folder, name = Path("/sys/fs/cgroup/memory") / path.lstrip("/"), "memory.limit_in_bytes"
            else:
                continue
            while True:
                try:
                    limits.append(int((folder / name).read_text().strip()))
                except (OSError, ValueError):  # no file here, or "max": no limit at this level
                    pass
                if folder in (Path("/sys/fs/cgroup"), Path("/sys/fs/cgroup/memory")) or folder == folder.parent:
                    break
                folder = folder.parent
    except (OSError, ValueError):
        pass
    if os.environ.get("SLURM_MEM_PER_NODE", "").isdigit():  # megabytes
        limits.append(int(os.environ["SLURM_MEM_PER_NODE"]) * 2**20)
    return min([memory, *[limit for limit in limits if limit > 0]])


def _workers(map) -> int:
    """How many processes a `map` spreads a run over: 1 for built-in `map`; a pool's own count when it
    says (`ProcessPoolExecutor`, `MPIPoolExecutor`); else the MPI launcher's ranks less the one that runs
    the command, or the CPUs this process may use."""
    if map is builtins.map:
        return 1
    count = getattr(getattr(map, "__self__", None), "_max_workers", None)
    if isinstance(count, int) and count >= 1:
        return count
    for _, size_name in MPI_NODE_VARIABLES:
        if os.environ.get(size_name, "").isdigit():
            return max(1, int(os.environ[size_name]) - 1)
    return available_cpus()


class SimrRunError(RuntimeError):
    """The run couldn't finish: a worker died. What finished is saved and recorded; rerun to resume."""


def _record_status(catalog_file, catalog, run_record, status, seconds, errors, metric_values,
                   composite=None) -> None:
    """Write the statuses and metric values so far into the run's record (cells not yet run are None)
    and the catalog. The composite exists only once the run has ended."""
    run_record.update(
        status={stage: values.tolist() for stage, values in status.items()},
        seconds={stage: values.tolist() for stage, values in seconds.items()},
        errors={stage: values.tolist() for stage, values in errors.items()},
        values={
            **{stage: _values_for_json(values) for stage, values in metric_values.items()},
            "composite": None if composite is None else [_cell_for_json(value) for value in composite],
        },
    )
    _write_catalog(catalog_file, catalog)


def _cell_for_json(value):
    """One metric cell as JSON can hold it: NaN (a failed scalar) becomes None, since JSON has no NaN;
    a descriptive entry's dict keeps its keys, with arrays as lists."""
    if isinstance(value, dict):
        return {key: _cell_for_json(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else float(value)
    return value.item() if isinstance(value, np.generic) else value


def _values_for_json(cells: np.ndarray) -> list:
    """A metric section's values as nested lists, each cell through `_cell_for_json`."""
    ready = np.empty(cells.shape, dtype=object)
    for index, value in np.ndenumerate(cells):
        ready[index] = _cell_for_json(value)
    return ready.tolist()


def _stage(name: str) -> str:
    """The stage a data name belongs to: "sim.orbit" -> "sim"."""
    return name.split(".", 1)[0]


@dataclass
class _ModelTask:
    """One model's work, as plain data, so it can be sent to any worker process: every simulator entry of
    the model, or just one of them when the run saves nothing in the model's folder (`_run`)."""

    row: int  # the first row of `models` holding this model (for log messages)
    model_id: str | None
    params: np.ndarray
    configs: list[SimulatorConfig]
    numbers: list[int]  # each config's place in the request's simulator entries: its name ("sim_03") and log lines
    image_configs: list[ImageConfig]
    returned: list[str]
    saved: list[str]
    sim_metric_configs: list[dict]
    img_metric_configs: list[dict]
    derived_configs: list[dict]  # every derived entry, in order; those with level "sim" or "img" are computed here
    externals: dict  # the externals the metrics use, by key: the array, or (in a pool) the path to map it from
    derived_made_from: dict  # per derived entry name: what it was made from (`_derived_made_from`), for model.json
    snapshot_times: list[float] | None  # the request's snapshot times, for the snapshot items
    folder: Path | None  # the model's folder, when the output is a folder
    versions: dict | None


def _run_model(task: _ModelTask) -> dict:
    """The task's simulator entries of one model (all of them, or one), then every image entry of each
    simulation: load what's saved, compute the rest, save what's asked for, and catch each simulation's and
    image's failure. Touches only this model's folder, never the catalog.

    Returns {"data": {item: array of values}, "metrics", "status", "seconds", "errors": {stage: array}},
    each array shaped [simulator] for "sim", [simulator, image] for "img", and with an [entry] axis after
    those for "sim_metrics" and "img_metrics". The simulator axis follows the task's own list of entries;
    `task.numbers` says which of the request's entries each one is.
    """
    shapes = {
        "sim": (len(task.configs),),
        "img": (len(task.configs), len(task.image_configs)),
        "sim_metrics": (len(task.configs), len(task.sim_metric_configs)),
        "img_metrics": (len(task.configs), len(task.image_configs), len(task.img_metric_configs)),
    }
    levels = {f"drv.{entry['name']}": entry["level"] for entry in task.derived_configs}
    sim_derived = [entry for entry in task.derived_configs if entry["level"] == "sim"]
    img_derived = [entry for entry in task.derived_configs if entry["level"] == "img"]
    outcome = {
        "data": {item: np.empty(shapes[levels.get(item) or _stage(item)], dtype=object)
                 for item in task.returned if levels.get(item) != "run"},
        "metrics": {"sim_metrics": _metric_cells(shapes["sim_metrics"], task.sim_metric_configs),
                    "img_metrics": _metric_cells(shapes["img_metrics"], task.img_metric_configs)},
        "status": {stage: np.empty(shape, dtype=object) for stage, shape in shapes.items()},
        "seconds": {stage: np.zeros(shape) for stage, shape in shapes.items()},
        "errors": {stage: np.full(shape, None, dtype=object) for stage, shape in shapes.items()},
    }
    externals = _open_externals(task.externals)
    sim_returned = [item for item in task.returned if _stage(item) == "sim"]
    sim_saved = [item for item in task.saved if _stage(item) == "sim"]
    # What the metrics, and the derived entries computed here, need in memory
    metric_sim_needs = [
        name for entry in task.sim_metric_configs + task.img_metric_configs + sim_derived + img_derived
        for name in entry["inputs"] if name in SIM_DATA
    ]
    metric_image_needs = [
        name for entry in task.img_metric_configs + img_derived for name in entry["inputs"] if name in IMAGE_DATA
    ]
    image_items = list(dict.fromkeys(
        [item for item in task.returned + task.saved if _stage(item) == "img"] + metric_image_needs
    ))
    image_saved = [item for item in task.saved if _stage(item) == "img"]
    # The derived entries computed here that run.save names
    sim_derived_saved = [entry for entry in sim_derived if f"drv.{entry['name']}" in task.saved]
    img_derived_saved = [entry for entry in img_derived if f"drv.{entry['name']}" in task.saved]
    folder = task.folder
    record = _open_record(folder, task.params) if folder is not None else None
    # Each image entry's saved record, or None when it was saved with a different config (not used or changed)
    image_entries = [
        _saved_image_entry(folder, record, image_name(i), image_config) if record is not None else {}
        for i, image_config in enumerate(task.image_configs)
    ]
    for s, config in enumerate(task.configs):
        number = task.numbers[s]  # its place in the request; `s` only indexes this task's own arrays
        name = simulation_name(number)
        start = time.perf_counter()
        stored, new, snapshots_usable = (_saved_data(folder, record, name, config, task.snapshot_times)
                                         if record is not None else ({}, True, True))
        # Images count as saved only under a saved simulation with this config, and an image entry with its config
        usable = [stored is not None and not new and entry is not None for entry in image_entries]
        # Snapshots saved at other times are left alone: not used, and nothing is saved over them
        stored_images = [
            {item: load for item, load in _saved_images(folder, entry, name).items()
             if snapshots_usable or item not in SNAPSHOT_DATA} if ok else {}
            for entry, ok in zip(image_entries, usable)
        ]
        image_to_save = [
            [item for item in image_saved if item not in saved and (snapshots_usable or item not in SNAPSHOT_DATA)]
            if stored is not None and entry is not None else []
            for entry, saved in zip(image_entries, stored_images)
        ]
        # The sim items wanted in memory: those returned, those the metrics use, and those the images
        # still to be made need
        wanted = list(dict.fromkeys(
            sim_returned + metric_sim_needs
            + [need for saved in stored_images for item in image_items if item not in saved
               for need in IMAGE_DATA[item][0]]
        ))
        to_save = [] if stored is None else [item for item in sim_saved if item not in stored
                                             and (snapshots_usable or item not in SNAPSHOT_DATA)]
        if new and (sim_saved or any(image_to_save) or sim_derived_saved or img_derived_saved):
            to_save.append("sim.timing")  # every saved simulation records its timing in model.json
        try:
            values, computed = _simulate(task.params, config, wanted, to_save, stored or {}, task.snapshot_times)
        except Exception as error:  # a failed simulation: recorded, and the run moves on
            logger.exception("model %d (id %s) on simulator %d failed", task.row, task.model_id, number)
            outcome["status"]["sim"][s] = "failed"
            outcome["errors"]["sim"][s] = f"{type(error).__name__}: {error}"
            outcome["seconds"]["sim"][s] = time.perf_counter() - start
            outcome["status"]["img"][s] = "skipped" if image_items else "empty"
            outcome["status"]["sim_metrics"][s] = "skipped"
            outcome["status"]["img_metrics"][s] = "skipped"
            continue
        for item in sim_returned:
            outcome["data"][item][s] = values[item]
        if to_save:  # errors while writing aren't caught: they stop the run
            arrays = {item: values[item] for item in to_save if item != "sim.timing"}
            _save_simulation(folder, record, name, config, arrays, values.get("sim.timing"), task.versions,
                             task.snapshot_times)
        if not sim_returned and not sim_saved and not image_items and not task.sim_metric_configs \
                and not sim_derived:
            outcome["status"]["sim"][s] = "empty"  # the request asked for nothing, so there was nothing to do
        else:
            outcome["status"]["sim"][s] = "reused" if stored and not computed else "ran"  # reused: nothing computed
        outcome["seconds"]["sim"][s] = time.perf_counter() - start
        model_item = {"sim.model": task.params}  # for the metrics that read the model, not a simulation of it
        # Derived entries made from this simulation's items, in order; a failure is that entry's alone,
        # and reaches only what uses it
        sim_made, sim_failed = {}, {}
        for entry in sim_derived:
            _derive(task, entry, (externals, sim_made, values), sim_made, sim_failed, f"simulator {number}")
        for item in task.returned:
            if levels.get(item) == "sim":
                outcome["data"][item][s] = sim_made.get(item)
        if stored is not None:  # like its images, nothing is added under a simulation saved with another config
            for entry in sim_derived_saved:
                if f"drv.{entry['name']}" in sim_made:  # a failed entry saves nothing
                    _save_derived(folder, record, entry, task.derived_made_from[entry["name"]], name, None,
                                  sim_made[f"drv.{entry['name']}"])
        for k, entry in enumerate(task.sim_metric_configs):
            _run_metric(task, entry, (externals, sim_made, values, model_item), sim_failed, outcome,
                        "sim_metrics", (s, k), f"simulator {number}, sim_metrics[{k}]", config)
        for i, image_config in enumerate(task.image_configs):
            if not image_items:
                outcome["status"]["img"][s, i] = "empty"
                continue
            start = time.perf_counter()
            made, image_computed = {}, False
            try:
                for item in image_items:
                    if item in stored_images[i]:
                        if item in task.returned or item in metric_image_needs:
                            made[item] = stored_images[i][item]()
                    else:
                        made[item] = IMAGE_DATA[item][1](values, task.params, config, image_config)
                        image_computed = True
            except Exception as error:  # a failed image: recorded, nothing saved, and the run moves on
                logger.exception("model %d (id %s), simulator %d, image %d failed", task.row, task.model_id, number, i)
                outcome["status"]["img"][s, i] = "failed"
                outcome["errors"]["img"][s, i] = f"{type(error).__name__}: {error}"
                outcome["seconds"]["img"][s, i] = time.perf_counter() - start
                outcome["status"]["img_metrics"][s, i] = "skipped"
                continue
            for item in task.returned:
                if _stage(item) == "img":
                    outcome["data"][item][s, i] = made[item]
            if image_to_save[i]:  # errors while writing aren't caught: they stop the run
                arrays = {item: made[item] for item in image_to_save[i]}
                _save_images(folder, record, image_name(i), image_config, name, arrays, task.snapshot_times)
            outcome["status"]["img"][s, i] = "ran" if image_computed else "reused"
            outcome["seconds"]["img"][s, i] = time.perf_counter() - start
            img_made, img_failed = {}, dict(sim_failed)
            sources = (externals, img_made, sim_made, made, values, model_item)
            for entry in img_derived:
                _derive(task, entry, sources, img_made, img_failed, f"simulator {number}, image {i}")
            for item in task.returned:
                if levels.get(item) == "img":
                    outcome["data"][item][s, i] = img_made.get(item)
            if stored is not None and image_entries[i] is not None:
                for entry in img_derived_saved:
                    if f"drv.{entry['name']}" in img_made:
                        if image_name(i) not in record["images"]:  # so model.json says which image entry it is
                            _save_images(folder, record, image_name(i), image_config, name, {})
                        _save_derived(folder, record, entry, task.derived_made_from[entry["name"]], name,
                                      image_name(i), img_made[f"drv.{entry['name']}"])
            for k, entry in enumerate(task.img_metric_configs):
                _run_metric(task, entry, sources, img_failed, outcome, "img_metrics", (s, i, k),
                            f"simulator {number}, image {i}, img_metrics[{k}]", config)
    return outcome


def _derive(task: "_ModelTask", entry: dict, sources: tuple, made: dict, failed: dict, where: str) -> None:
    """One derived entry for one simulation or image: run its method on its inputs (each found in the
    first of `sources` that has it) and keep the array in `made` under "drv.<name>". A failure is
    logged and recorded in `failed` (name -> message); whatever uses the entry then fails in turn."""
    key = f"drv.{entry['name']}"
    try:
        for name in entry["inputs"]:
            if name in failed:
                raise ValueError(f"its input {name} failed ({failed[name]})")
        arrays = [next(source[name] for source in sources if name in source) for name in entry["inputs"]]
        made[key] = derived.compute(entry["method"], arrays, entry["params"])
    except Exception as error:
        logger.exception("model %d (id %s), %s, derived %r (%s) failed", task.row, task.model_id, where,
                         entry["name"], entry["method"])
        failed[key] = f"{type(error).__name__}: {error}"


def _gives_a_float(entry: dict) -> bool:
    """Whether a filled-in metric entry's cells hold one float: a scalar method, or `select` from a
    descriptive one. Otherwise they hold the method's dict."""
    return metrics.METHODS[entry["method"]].kind == "scalar" or entry["select"] is not None


def _metric_cells(shape: tuple, entries: list[dict]) -> np.ndarray:
    """A metric section's values before anything runs, [..., entry]: NaN in the columns of entries that
    give one float, None in those that give a dict. A cell that never gets a value (it failed or was
    skipped) keeps it, so a float column stays all floats (NaN is the standard for a failed scalar)."""
    cells = np.full(shape, None, dtype=object)
    for k, entry in enumerate(entries):
        if _gives_a_float(entry):
            cells[..., k] = float("nan")
    return cells


def _run_metric(task: "_ModelTask", entry: dict, sources: tuple, failed: dict, outcome: dict, stage: str,
                index: tuple, where: str, config) -> None:
    """One metric cell: run the entry's method on its inputs (each found in the first of `sources` that
    has it), with this simulation's config for a method that needs it, and record the value, status, time
    and error. A failure (the method raised, its value failed
    `metrics.compute`'s checks, or a derived entry it uses is in `failed`) is this cell's alone: it's
    logged, and the simulation, image and other metrics move on."""
    start = time.perf_counter()
    try:
        for name in entry["inputs"]:
            if name in failed:
                raise ValueError(f"its input {name} failed ({failed[name]})")
        arrays = [next(source[name] for source in sources if name in source) for name in entry["inputs"]]
        value = metrics.compute(entry["method"], arrays, select=entry["select"], params=entry["params"],
                                config=config)
    except Exception as error:
        logger.exception("model %d (id %s), %s (%s) failed", task.row, task.model_id, where, entry["method"])
        outcome["status"][stage][index] = "failed"
        outcome["errors"][stage][index] = f"{type(error).__name__}: {error}"
    else:
        outcome["metrics"][stage][index] = value
        outcome["status"][stage][index] = "ran"
    outcome["seconds"][stage][index] = time.perf_counter() - start


def _simulate(params, config, returned, to_save, stored, snapshot_times=None) -> tuple[dict, bool]:
    """One simulation's requested items: loaded when saved (`stored`), computed otherwise. Returns them and
    whether anything was computed. Raises if any simulated array holds NaN or inf. `snapshot_times` are
    the request's, for the snapshot items; one run gives both of them."""
    values = {item: stored[item]() for item in returned if item in stored}
    missing = [item for item in dict.fromkeys(returned + to_save) if item not in values]
    computed = bool(missing)
    if "sim.snapshots" in missing:
        made = dict(zip(SIM_SNAPSHOT_DATA, SIM_DATA["sim.snapshots"](params, config, snapshot_times)))
        values.update({item: made[item] for item in missing if item in SIM_SNAPSHOT_DATA})
    elif "sim.snapshot_times" in missing:
        values["sim.snapshot_times"] = SIM_DATA["sim.snapshot_times"](params, config, snapshot_times)
    for item in missing:
        if item not in values:
            values[item] = SIM_DATA[item](params, config)
    for item, value in values.items():
        if isinstance(value, np.ndarray) and not np.isfinite(value).all():
            raise ValueError(f"NaN or inf in {item}")
    return values, computed


def read_models(path: str | Path) -> np.ndarray:
    """Read a models file: one model per line, the first 14 comma-separated values on the line.

    Longer lines are accepted (SPAM's 22-value strings, JSPAM's `archive/data.txt`), and one log message
    says how many lines had more than 14 values. Blank lines and lines starting with `#` are skipped.
    Fewer than 14 values, or one that isn't a number, is an error naming the line.

    Returns:
        The models, shape (N, 14), in `sim.PARAM_NAMES` order.
    """
    n = len(sim.PARAM_NAMES)
    models, longer = [], 0
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values = line.split(",")
            if len(values) < n:
                raise ValueError(f"{path}, line {number}: expected at least {n} comma-separated values, got {len(values)}")
            try:
                models.append([float(value) for value in values[:n]])
            except ValueError as error:
                raise ValueError(f"{path}, line {number}: the first {n} values must be numbers ({error})") from None
            longer += len(values) > n
    if not models:
        raise ValueError(f"{path} has no models")
    if longer:
        logger.info("%s: %d of %d lines had more than %d values; the first %d were used",
                    path, longer, len(models), n, n)
    return np.array(models)


def load_catalog(output: str | Path) -> dict:
    """An output's catalog (a folder's `catalog.json`, or a `.json` catalog file): "models" (id -> the 14
    named parameters) and "runs"."""
    with open(output_paths(output)[0], encoding="utf-8") as f:
        return json.load(f)


def load_run(output: str | Path, run: int = -1, externals: dict | None = None) -> dict:
    """A recorded run's inputs, rebuilt from its catalog record, so it can run again:

        simr.run(**simr.load_run("runs"), output="runs")         # the last run there, again
        simr.run(**simr.load_run("runs", run=3), output="again")

    The config comes back as it ran, its run.save list included, so a run that saved data needs an output
    folder again (the same one reuses what's saved).

    Args:
        output: the output the run was recorded in (a folder, or a `.json` catalog file).
        run: which of the catalog's runs, by position; -1 (the default) is the last.
        externals: externals to use instead of the recorded ones, by key: an array, or the path of a
            .npy file. Needed for each external the record can't give back (below); each must hold
            exactly the recorded data (its hash is checked here for an array, and by `run` for a path).

    Returns:
        {"models": (N, 14), row m being the run's row m; "request": its full config, every default
        filled in (`SimrResult.config`); "externals": key -> {"path", "hash"}, or the array given
        here}: `simr.run`'s own argument names. Each external comes from the first of: `externals`
        given here; its copy in the output folder, if the run saved one (run.save "ext.<key>"); the
        path the run was given, where it's still read from. The recorded hash goes with a path, so
        `run` stops if the file's data has changed.

    Raises:
        ValueError: an external was given to the run in memory and not saved, and isn't in
        `externals` here (the message names every such key); a key in `externals` the run didn't use;
        an array given here whose data isn't what the run used.
    """
    catalog = load_catalog(output)
    record = catalog["runs"][run]
    models = np.array([[catalog["models"][model_id][name] for name in sim.PARAM_NAMES]
                       for model_id in record["model_ids"]])
    request = {key: record[key] for key in REQUEST_KEYS if key in record}
    recorded, files = record.get("externals", {}), record.get("files", {})
    given = dict(externals or {})
    unknown = sorted(set(given) - set(recorded))
    if unknown:
        raise ValueError(f"externals {unknown} weren't used by run {run} of {output}, which used {sorted(recorded)}")
    root = output_paths(output)[1]
    rebuilt, missing = {}, []
    for key, entry in recorded.items():
        if key in given:
            value = given[key]
            if isinstance(value, np.ndarray):
                digest = array_hash(value)
                if digest != entry["hash"]:
                    raise ValueError(
                        f"externals[{key!r}]: the data's hash is {digest}, but run {run} of {output} used "
                        f"data with the hash {entry['hash']}"
                    )
                rebuilt[key] = value
            else:
                rebuilt[key] = {"path": str(value), "hash": entry["hash"]}
        elif EXTERNAL_PREFIX + key in files:
            rebuilt[key] = {"path": str((root / files[EXTERNAL_PREFIX + key]).absolute()), "hash": entry["hash"]}
        elif entry["source"] != "memory":
            rebuilt[key] = {"path": entry["source"], "hash": entry["hash"]}
        else:
            missing.append(key)
    if missing:
        raise ValueError(
            f"run {run} of {output} was given the externals {missing} in memory and didn't save them "
            f'(run.save "ext.<key>"), so they can\'t be rebuilt: give them here, as externals={{key: array or '
            f"path}}. Their recorded shapes and hashes: "
            f"{ {key: (recorded[key]['shape'], recorded[key]['hash']) for key in missing} }"
        )
    return {"models": models, "request": request, "externals": rebuilt}


def load_derived(folder: str | Path, name: str | None = None) -> dict[tuple, np.ndarray]:
    """A model folder's saved derived arrays, as model.json lists them.

    Args:
        folder: the model's folder (e.g. `runs/model_000000`).
        name: one derived entry's name (without "drv."); None for all of them.

    Returns:
        {(name, simulation): array} for entries made per simulation and {(name, simulation, image):
        array} for those made per image (e.g. ("tidal", "sim_00", "img_0000")), sorted. Empty when
        nothing is saved. The entry's config and what it was made from are in
        `load_model(folder)["derived"][name]`.

    Raises:
        KeyError: `name` isn't a derived entry model.json lists.
    """
    folder = Path(folder)
    listed = load_model(folder).get("derived", {})
    if name is not None and name not in listed:
        raise KeyError(f"{folder} has no saved derived entry {name!r}; it has {sorted(listed)}")
    arrays = {}
    for entry_name in sorted(listed) if name is None else [name]:
        for simulation, files in sorted(listed[entry_name]["files"].items()):
            if isinstance(files, str):
                arrays[(entry_name, simulation)] = np.load(folder / files)
            else:
                for image, file in sorted(files.items()):
                    arrays[(entry_name, simulation, image)] = np.load(folder / file)
    return arrays


def load_metrics(output: str | Path, run: int = -1) -> dict:
    """A recorded run's metric values and composite, read back from the catalog as the run returned them.

    Args:
        output: the output the run was recorded in (a folder, or a `.json` catalog file).
        run: which of the catalog's runs, by position; -1 (the default) is the last.

    Returns:
        {"sim_metrics": object array [model, simulator, entry], "img_metrics": object array [model,
        simulator, image, entry], "composite": float64 (model,), or None if the run had no composite
        section}, as in `SimrResult`: a failed or skipped cell is NaN where the entry gives one float
        (written as null in the catalog) and None where it gives a dict, and a dict's arrays are numpy
        arrays again. Row m is the model `record["model_ids"][m]`. For a run still going, or one that
        crashed, the cells not yet run read the same as failed ones (their status is None).

    Raises:
        ValueError: the run recorded no values (it ran before values were saved).
    """
    record = load_catalog(output)["runs"][run]
    if "values" not in record:
        raise ValueError(f"run {run} of {output} recorded no metric values (it ran before values were saved)")
    shapes = {
        "sim_metrics": (len(record["model_ids"]), len(record["simulator"]), len(record["sim_metrics"])),
        "img_metrics": (len(record["model_ids"]), len(record["simulator"]), len(record["image"]),
                        len(record["img_metrics"])),
    }
    loaded = {}
    for stage, shape in shapes.items():
        # An entry's cells hold one float when it selects one, or its method is (still) a scalar one
        floats = [entry["select"] is not None or getattr(metrics.METHODS.get(entry["method"]), "kind", None) == "scalar"
                  for entry in record[stage]]
        cells = np.empty(shape, dtype=object)
        for index in np.ndindex(*shape):
            value = record["values"][stage]
            for i in index:
                value = value[i]
            if isinstance(value, dict):
                value = {key: np.array(item, dtype=np.float64) if isinstance(item, list) else item
                         for key, item in value.items()}
            elif value is None and floats[index[-1]]:
                value = float("nan")
            cells[index] = value
        loaded[stage] = cells
    composite = record["values"]["composite"]
    loaded["composite"] = None if composite is None else np.array(
        [np.nan if value is None else value for value in composite], dtype=np.float64)
    return loaded


def output_paths(output: str | Path) -> tuple[Path, Path | None]:
    """Where an output's catalog goes, and its folder for model data (None for a catalog file).

    Told apart by name, so it works before anything exists: no extension is a folder, `.json` is a
    catalog file, and any other extension (a dot in a folder's name included) is an error.
    """
    output = Path(output)
    if output.suffix == ".json":
        return output, None
    if output.suffix == "":
        return output / "catalog.json", output
    raise ValueError(f"the output must be a folder (no extension) or a .json catalog file: {output}")


def load_model(folder: str | Path) -> dict:
    """A model folder's record (`model.json`): "model" (the 14 named parameters), "simulations" (each saved
    simulation by name: "config", "timing", "files" (item: path in the folder), "code", and with a saved
    snapshot item "snapshots" (the times asked for)) and "images"
    (each image entry by name: "config", and "files": simulation name -> item -> path)."""
    with open(Path(folder) / "model.json", encoding="utf-8") as f:
        return json.load(f)


def load_images(
    folder: str | Path,
    simulation: str | None = None,
    image: str | None = None,
    items: str | list[str] | None = None,
) -> dict[tuple[str, str, str], np.ndarray]:
    """Saved images, as float32, just as `run` returns them, picked by any mix of simulation, image entry
    and item; each left as None means all.

    Args:
        simulation: e.g. "sim_00" (`simulation_name(0)`).
        image: e.g. "img_0001" (`image_name(1)`).
        items: an item or a list of them, e.g. "img.model".

    Returns:
        {(simulation, image, item): array}, sorted, e.g. {("sim_00", "img_0001", "img.model"): (128, 128)}.
        {} when nothing saved matches.

    Raises:
        KeyError: `model.json` has no such simulation or image entry.
        ValueError: an unknown item.

    Only what `model.json` lists counts as saved, even if other files exist.
    """
    folder = Path(folder)
    record = load_model(folder)
    entries = record.get("images", {})
    if simulation is not None and simulation not in record["simulations"]:
        raise KeyError(f"{folder.name} has no saved simulation {simulation!r}")
    if image is not None and image not in entries:
        raise KeyError(f"{folder.name} has no saved image entry {image!r}")
    if isinstance(items, str):
        items = [items]
    unknown = [item for item in items or [] if item not in IMAGE_DATA]
    if unknown:
        raise ValueError(f"unknown image items: {unknown}. Known: {list(IMAGE_DATA)}")
    found = {}
    for image_entry, entry in entries.items():
        for simulation_entry, files in entry["files"].items():
            for item, file in files.items():
                if (image in (None, image_entry) and simulation in (None, simulation_entry)
                        and (items is None or item in items)):
                    found[simulation_entry, image_entry, item] = np.load(folder / file)
    return dict(sorted(found.items()))


def simulation_name(s: int) -> str:
    """Simulator entry s's name in a model folder: "sim_00"."""
    return f"sim_{s:02d}"


def image_name(i: int) -> str:
    """Image entry i's name in a model folder: "img_0000"."""
    return f"img_{i:04d}"


def image_file(simulation: str, image: str, item: str) -> str:
    """Where one saved image goes in its model folder: "img.model" of "sim_00" with "img_0001" is
    "images/sim_00_img_0001_model.npy"."""
    return f"images/{simulation}_{image}_{item.split('.', 1)[1]}.npy"


def load_simulation(folder: str | Path, name: str) -> dict[str, np.ndarray]:
    """One saved simulation's arrays, by name ("sim.particles", ...), as float32, just as `run` returns them.

    Only what `model.json` lists counts as saved; anything else is an error, even if a file exists.
    """
    folder = Path(folder)
    entry = load_model(folder)["simulations"].get(name)
    if entry is None:
        raise KeyError(f"{folder.name} has no saved simulation {name!r}")
    return {item: np.load(folder / file) for item, file in entry["files"].items()}


def array_file(name: str, item: str) -> str:
    """Where one saved array goes in its model folder: "sim.particles" of "sim_00" is
    "simulations/sim_00_particles.npy"."""
    return f"simulations/{name}_{item.split('.', 1)[1]}.npy"


def model_parameters(params: np.ndarray) -> dict[str, float]:
    """A model as {name: value}, the form `model.json` stores."""
    return {name: float(value) for name, value in zip(sim.PARAM_NAMES, params)}


def code_versions() -> dict:
    """The code a simulation was made with: each repo's git commit, and whether it had uncommitted changes.

    For `galactic_tidal_constraints`, only changes to what can change a result count (`src/`,
    `pyproject.toml`, `uv.lock`), not notebooks or docs. `jspam` installed from GitHub has its commit in its
    install record and no local changes; a local (editable) `jspam` is read with git like this repo.
    """
    jspam = sim.jspam_version()
    if jspam["commit"] is None and (jspam["url"] or "").startswith("file://"):
        jspam = {**jspam, **_git_state(Path(jspam["url"].removeprefix("file://")), [])}
    else:
        jspam = {**jspam, "uncommitted_changes": False}
    return {
        "galactic_tidal_constraints": _git_state(Path(__file__).parent, ["src", "pyproject.toml", "uv.lock"]),
        "jspam": jspam,
    }


def _git_state(folder: Path, paths: list[str]) -> dict:
    """The commit at `folder` and whether `paths` (all, if empty) have uncommitted changes. None for
    either when git can't tell (no git, or not a repository)."""

    def git(*args):
        result = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    try:
        commit = git("rev-parse", "HEAD")
        top = git("rev-parse", "--show-toplevel")
        status = git("-C", top, "status", "--porcelain", "--", *paths) if top else None
    except OSError:
        commit, status = None, None
    return {"commit": commit, "uncommitted_changes": None if status is None else status != ""}


def _open_catalog(catalog_file: Path) -> dict:
    if not catalog_file.exists():
        return {"models": {}, "runs": []}
    with open(catalog_file, encoding="utf-8") as f:
        return json.load(f)


def _model_ids(catalog: dict, models: np.ndarray) -> list[str]:
    """Each row's id in the catalog, matching all 14 values exactly. A model the catalog doesn't have gets
    the next id at the bottom, and the same model twice gets one id."""
    known = {tuple(params.values()): model_id for model_id, params in catalog["models"].items()}
    next_id = max((int(model_id) for model_id in catalog["models"]), default=-1) + 1
    ids = []
    for params in models:
        model = model_parameters(params)
        key = tuple(model.values())
        if key not in known:
            known[key] = f"{next_id:06d}"
            catalog["models"][known[key]] = model
            next_id += 1
        ids.append(known[key])
    return ids


def _write_catalog(catalog_file: Path, catalog: dict) -> None:
    catalog_file.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(catalog, indent=2).encode("utf-8")
    _write_atomically(catalog_file, lambda f: f.write(text))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _open_record(folder: Path, params: np.ndarray) -> dict:
    """The model folder's record, or a new one (written only when something is saved). A folder that holds
    a different model than the catalog says is an error: its saved simulations would be mixed with this one's,
    or used for it."""
    model = model_parameters(params)
    if not (folder / "model.json").exists():
        return {"model": model, "simulations": {}, "images": {}}
    record = load_model(folder)
    if record["model"] != model:
        raise ValueError(
            f"{folder} holds a different model; save this run in another output folder.\n"
            f"  saved: {record['model']}\n  this:  {model}"
        )
    record.setdefault("images", {})  # saved before images could be
    return record


# SimulatorConfig fields added after runs were already saved, with the value that gives what those runs
# did, so their simulations still count as the same config when a run is resumed
_ADDED_CONFIG_FIELDS = {"friction": "wallin", "ln_lambda": 1.0}  # ln_lambda: the default, unused by "wallin"


def _saved_data(folder, record, name, config, snapshot_times=None) -> tuple[dict | None, bool, bool]:
    """What this simulation already has saved, whether model.json lists it at all, and whether its
    snapshots can be used and added to.

    Returns ({item: function that loads it}, new, snapshots_usable). The items are its arrays and
    "sim.timing", but only if the saved config is exactly this one; a different config gives None: nothing
    is used or added. Snapshot items saved at other times than this request's `snapshot_times` are left
    out, and snapshots_usable is False: they are neither used nor changed.
    """
    entry = record["simulations"].get(name)
    if entry is None:
        return {}, True, True
    if {**_ADDED_CONFIG_FIELDS, **entry["config"]} != _json_ready(asdict(config)):
        logger.warning("%s/%s was saved with a different config; not used or changed", folder.name, name)
        return None, False, False
    files = entry["files"]
    usable = True
    if snapshot_times is not None and entry.get("snapshots", {"times": snapshot_times})["times"] != snapshot_times:
        logger.warning("%s/%s has snapshots saved at other times; not used or changed", folder.name, name)
        files = {item: file for item, file in files.items() if item not in SNAPSHOT_DATA}
        usable = False
    stored = {item: (lambda file=file: np.load(folder / file)) for item, file in files.items()}
    stored["sim.timing"] = lambda: dict(entry["timing"])
    return stored, False, usable


def _save_simulation(folder, record, name, config, arrays, timing, versions, snapshot_times=None) -> None:
    """Write each array, then list them in model.json (all atomically). A simulation with a snapshot item
    also records the times asked for, under "snapshots"."""
    entry = record["simulations"].get(name) or {
        "config": _json_ready(asdict(config)),
        "timing": _json_ready(timing),
        "files": {},
        "code": versions,
    }
    if any(item in SNAPSHOT_DATA for item in arrays):
        entry["snapshots"] = {"times": snapshot_times}
    for item, array in arrays.items():
        file = array_file(name, item)
        (folder / file).parent.mkdir(parents=True, exist_ok=True)
        _write_atomically(folder / file, lambda f, array=array: np.save(f, array))
        entry["files"][item] = file
    record["simulations"][name] = entry
    _write_record(folder, record)


def _saved_image_entry(folder, record, name, config) -> dict | None:
    """An image entry's record in model.json ({} if it has none yet), or None if it was saved with a
    different config: then nothing of it is used or added."""
    entry = record["images"].get(name)
    if entry is None:
        return {}
    if entry["config"] != _config_json(config):
        logger.warning("%s/%s was saved with a different image config; not used or changed", folder.name, name)
        return None
    return entry


def _saved_images(folder, entry, simulation) -> dict:
    """{item: function that loads it} for one simulation's saved images in one image entry."""
    files = entry.get("files", {}).get(simulation, {})
    return {item: (lambda file=file: np.load(folder / file)) for item, file in files.items()}


def _save_images(folder, record, name, config, simulation, arrays, snapshot_times=None) -> None:
    """Write one simulation's images for one image entry, then list them in model.json (all atomically).
    With a snapshot item among them, the simulation's record gets the times asked for, under "snapshots"."""
    entry = record["images"].get(name) or {"config": _config_json(config), "files": {}}
    if any(item in SNAPSHOT_DATA for item in arrays):
        record["simulations"][simulation]["snapshots"] = {"times": snapshot_times}
    for item, array in arrays.items():
        file = image_file(simulation, name, item)
        (folder / file).parent.mkdir(parents=True, exist_ok=True)
        _write_atomically(folder / file, lambda f, array=array: np.save(f, array))
        entry["files"].setdefault(simulation, {})[item] = file
    record["images"][name] = entry
    _write_record(folder, record)


def _derived_made_from(entries: list[dict], external_records: dict) -> dict[str, dict]:
    """For each derived entry, by name: everything it was made from besides the model's own data, for
    model.json: each external it uses (its shape and hash) and each derived entry it uses (the filled-in
    entry), directly or through other entries. So a saved derived array's record changes whenever
    anything behind it does."""
    made_from: dict[str, dict] = {}
    for entry in entries:
        uses = {}
        for name in entry["inputs"]:
            if name.startswith(EXTERNAL_PREFIX):
                record = external_records[name[len(EXTERNAL_PREFIX):]]
                uses[name] = {"shape": record["shape"], "hash": record["hash"]}
            elif name.startswith("drv."):
                [other] = [e for e in entries if f"drv.{e['name']}" == name]
                uses[name] = other
                uses.update(made_from[other["name"]])
        made_from[entry["name"]] = uses
    return made_from


def derived_file(simulation: str, image: str | None, name: str) -> str:
    """Where a saved derived array goes in a model folder: "derived/sim_00_drv_<name>.npy" for one made
    per simulation, "derived/sim_00_img_0000_drv_<name>.npy" for one made per image."""
    return f"derived/{simulation}_{'' if image is None else image + '_'}drv_{name}.npy"


def _save_derived(folder, record, entry, made_from, simulation, image, array) -> None:
    """Write one derived array (one simulation's, or one image's when `image` is given), then list it in
    model.json (all atomically), under "derived" by the entry's name: its filled-in config, what it was
    made from, and its files by simulation (and image).

    Saved derived arrays are a record, not reused: each run writes its own. If the entry, or anything it
    was made from, differs from what model.json lists under this name, the listing starts again with
    this run's (the earlier files aren't listed any more)."""
    listed = record.setdefault("derived", {}).get(entry["name"])
    config = json.loads(json.dumps({"entry": entry, "made_from": made_from}))
    if listed is None or listed["config"] != config["entry"] or listed["made_from"] != config["made_from"]:
        if listed is not None:
            logger.warning("%s: derived %r was saved with a different config; its record starts again",
                           folder.name, entry["name"])
        listed = {"config": config["entry"], "made_from": config["made_from"], "files": {}}
    file = derived_file(simulation, image, entry["name"])
    (folder / file).parent.mkdir(parents=True, exist_ok=True)
    _write_atomically(folder / file, lambda f: np.save(f, array))
    if image is None:
        listed["files"][simulation] = file
    else:
        listed["files"].setdefault(simulation, {})[image] = file
    record["derived"][entry["name"]] = listed
    _write_record(folder, record)


def _write_record(folder: Path, record: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=2).encode("utf-8")
    _write_atomically(folder / "model.json", lambda f: f.write(text))


def _config_json(config) -> dict:
    """A config as model.json stores it: plain numbers, and tuples as lists, so it compares equal to its
    copy read back."""
    return json.loads(json.dumps(_json_ready(asdict(config))))


def _write_atomically(path: Path, write) -> None:
    """Write to a temporary name in the same folder, then rename it into place, so `path` is either
    complete or absent, never half-written."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def _json_ready(values: dict) -> dict:
    """Numpy numbers as plain Python ones, so json can write them (and a config compares equal to its
    copy read back from model.json)."""
    return {key: value.item() if isinstance(value, np.generic) else value for key, value in values.items()}


def _check_models(models) -> np.ndarray:
    models = np.atleast_2d(np.asarray(models, dtype=float))
    if models.ndim != 2 or models.shape[1] != len(sim.PARAM_NAMES):
        raise ValueError(f"models must have shape (N, {len(sim.PARAM_NAMES)}): got {models.shape}")
    if len(models) == 0:
        raise ValueError("models is empty")
    if not np.isfinite(models).all():
        raise ValueError("models contain NaN or inf")
    return models.copy()  # the result keeps its own copy, so later edits to the caller's array don't reach it


def _read_request(
    request: dict,
) -> tuple:
    """The request, checked, as its parts: run.return, run.save, the simulator configs, the image configs,
    the filled-in sim_metrics, img_metrics and derived entries, the composite weights, run.max_return_gb,
    run.max_hours and the snapshot times (None with no `snapshots` section)."""
    _reject_unknown("request", request, REQUEST_KEYS)
    run_section = request.get("run", {})
    _reject_unknown("run", run_section, RUN_KEYS)
    configs = _stage_configs(request, "simulator", SimulatorConfig)
    image_configs = _stage_configs(request, "image", ImageConfig)
    derived_entries = _derived_entries(request)
    made = {f"drv.{entry['name']}": entry for entry in derived_entries}
    returned, saved = _names(run_section, "return", made), _names(run_section, "save", made)
    max_return_gb = run_section.get("max_return_gb", DEFAULT_MAX_RETURN_GB)
    if max_return_gb is not None and max_return_gb != "auto" and not _positive_number(max_return_gb):
        raise ValueError(
            f'run.max_return_gb must be "auto" (half the available memory), a number above 0, or null for no '
            f"cap: {max_return_gb!r}"
        )
    max_hours = run_section.get("max_hours", DEFAULT_MAX_HOURS)
    if max_hours is not None and not _positive_number(max_hours):
        raise ValueError(f"run.max_hours must be a number above 0, or null for no cap: {max_hours!r}")
    sim_entries = _metric_entries(request, "sim_metrics", made)
    img_entries = _metric_entries(request, "img_metrics", made)
    composite_weights = _composite_weights(request, sim_entries, img_entries, len(configs), len(image_configs))
    snapshot_times = _snapshot_section(request)
    for key, names in (("return", returned), ("save", saved)):
        needing = [name for name in names if name in SNAPSHOT_DATA]
        if needing and snapshot_times is None:
            raise ValueError(
                f'run.{key} names {needing}, which need the times to look at: add a snapshots section, '
                f'e.g. "snapshots": {{"times": [-2.0, -1.0, 0.0]}}'
            )
    return (returned, saved, configs, image_configs, sim_entries, img_entries, derived_entries, composite_weights,
            max_return_gb, max_hours, snapshot_times)


def _snapshot_section(request: dict) -> list[float] | None:
    """The `snapshots` section's times, checked: a list of finite numbers (never true or false), at least
    one, in increasing order, none after `sim.SNAPSHOTS_UNTIL`. None with no section (or null). Whether a
    time is before a run's start depends on the model, so that is found when the simulation runs."""
    section = request.get("snapshots")
    if section is None:
        return None
    _reject_unknown("snapshots", section, SNAPSHOT_KEYS)
    times = section.get("times")
    if isinstance(times, np.ndarray):
        times = times.tolist()
    example = 'e.g. {"times": [-2.0, -1.0, 0.0]}'
    if not isinstance(times, (list, tuple)) or len(times) == 0:
        raise ValueError(f"snapshots.times must be a list of at least one time, {example}: {times!r}")
    for j, value in enumerate(times):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"snapshots.times[{j}] must be a finite number: {value!r}")
    times = [float(value) for value in times]
    if any(later < earlier for earlier, later in zip(times, times[1:])):
        raise ValueError(f"snapshots.times must be in increasing order: {times}")
    if times[-1] > sim.SNAPSHOTS_UNTIL:
        raise ValueError(f"snapshots.times can't be later than {sim.SNAPSHOTS_UNTIL:g}: {times[-1]!r}")
    return times


def _positive_number(value) -> bool:
    """A finite number above 0 (never true or false)."""
    return not isinstance(value, bool) and isinstance(value, (int, float)) and 0 < value < float("inf")


def _composite_weights(request: dict, sim_entries: list[dict], img_entries: list[dict], simulators: int,
                       images: int) -> dict | None:
    """The `composite` section's weights, checked against the metric sections and filled in: one key per
    level that has entries, each a nested list with one weight per cell of a model. None with no section
    (or null).

    `{}` gives weight 1 to every entry that gives one float and 0 to the rest. Otherwise each level with
    entries needs its key, and a level without entries can't have one. Weights must have the level's
    shape, be finite and not negative, be 0 for an entry that gives a dict, and not all be zero.
    """
    section = request.get("composite")
    if section is None:
        return None
    if not isinstance(section, dict):
        raise ValueError(
            'composite must be a dict of weights (e.g. {"sim_weights": [[0.5, 0.5]]}), {} for equal weights, '
            f"or null for no composite: {section!r}"
        )
    _reject_unknown("composite", section, COMPOSITE_KEYS)
    if not sim_entries and not img_entries:
        raise ValueError("composite: there are no metric entries to combine (sim_metrics and img_metrics are empty)")
    levels = {
        "sim": (sim_entries, (simulators, len(sim_entries)), "(simulator, sim_metrics entry)"),
        "img": (img_entries, (simulators, images, len(img_entries)), "(simulator, image, img_metrics entry)"),
    }
    filled = {}
    for level, (entries, shape, axes) in levels.items():
        key = f"{level}_weights"
        where = f"composite.{key}"
        if not entries:
            if key in section:
                raise ValueError(f"{where}: {level}_metrics has no entries, so there's nothing to weigh")
            continue
        floats = np.array([_gives_a_float(entry) for entry in entries])
        if not section:  # {}: equal weights for every entry that gives one float
            weights = np.broadcast_to(floats.astype(np.float64), shape)
        elif key not in section:
            raise ValueError(
                f"{where} is missing: {level}_metrics has entries, so give their weights, shape {axes} = "
                f"{shape} (zeros leave them out), or use {{}} for equal weights"
            )
        else:
            weights = _weights_array(section[key], shape, axes, where)
            for k in np.flatnonzero(~floats):
                if (weights[..., k] != 0).any():
                    raise ValueError(
                        f"{where}: {level}_metrics[{k}] ({entries[k]['method']}) gives a dict, not one float, "
                        f"so its weight must be 0"
                    )
        filled[key] = weights.tolist()
    if not any(np.any(np.asarray(weights) > 0) for weights in filled.values()):
        raise ValueError(
            "composite: no metric entry gives one float, so there's nothing to combine" if not section
            else "composite: the weights are all zero, so nothing would be combined"
        )
    return filled


def _weights_array(value, shape: tuple, axes: str, where: str) -> np.ndarray:
    """A level's composite weights from the config: nested lists of numbers (never true or false) of
    exactly `shape`, finite and not negative."""
    try:
        cells = np.array(value, dtype=object)
    except ValueError:  # ragged lists
        cells = None
    if cells is None or cells.shape != shape:
        got = "ragged lists" if cells is None else f"shape {cells.shape}"
        raise ValueError(f"{where} must have one weight per cell of a model, shape {axes} = {shape}: got {got}")
    for index, weight in np.ndenumerate(cells):
        if isinstance(weight, (bool, np.bool_)) or not isinstance(weight, (int, float, np.integer, np.floating)):
            raise ValueError(f"{where}{list(index)} must be a number: {weight!r}")
    weights = cells.astype(np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError(f"{where} must be finite and not negative")
    return weights


def _derived_entries(request: dict) -> list[dict]:
    """The `derived` section's entries, checked against the derived methods before anything runs, with
    every setting's default filled in and each entry's level worked out from its inputs.

    An entry's inputs may be externals, sim.* or img.* items, and entries above it in the list (as
    "drv.<name>"), so entries are computed in order and can never form a loop. One entry (a dict) or a
    list; a missing section or an empty list means none.
    """
    entries = request.get("derived", [])
    if isinstance(entries, dict):
        entries = [entries]
    if not isinstance(entries, (list, tuple)):
        raise ValueError(f"derived must be an entry (a dict) or a list of them: {entries!r}")
    filled: list[dict] = []
    made: dict[str, dict] = {}
    for i, entry in enumerate(entries):
        where = f"derived[{i}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be a dict with a name, a method and inputs: {entry!r}")
        _reject_unknown(where, entry, DERIVED_ENTRY_KEYS + DERIVED_RECORDED_KEYS)
        name = entry.get("name")
        if not isinstance(name, str) or not PLAIN_NAME.fullmatch(name):
            raise ValueError(
                f'{where} needs a "name" of letters, digits and _, not starting with a digit (metrics use it as '
                f'"drv.<name>"): {name!r}'
            )
        if f"drv.{name}" in made:
            raise ValueError(f"{where}: the name {name!r} is already used by an entry above it")
        method = derived.METHODS.get(entry.get("method"))
        if method is None:
            raise ValueError(f"{where}.method: unknown method {entry.get('method')!r}. Known: {list(derived.METHODS)}")
        inputs = entry.get("inputs", [])
        if isinstance(inputs, str) or not isinstance(inputs, (list, tuple)) or len(inputs) != len(method.inputs):
            raise ValueError(
                f"{where}.inputs: {method.name} takes {len(method.inputs)} input(s), one per kind: {list(method.inputs)}"
            )
        level = 0
        for j, source in enumerate(inputs):
            if isinstance(source, str) and source in SNAPSHOT_DATA:
                raise ValueError(
                    f"{where}.inputs[{j}]: {source} can't be a derived entry's input yet ({SNAPSHOTS_LATER})"
                )
            if source in SIM_INPUT_KINDS:
                kind, level = SIM_INPUT_KINDS[source], max(level, 1)
            elif source in IMAGE_DATA:
                kind, level = "image", 2
            elif isinstance(source, str) and source.startswith("drv."):
                if source not in made:
                    raise ValueError(
                        f"{where}.inputs[{j}]: {source!r} isn't a derived entry above this one. Above: {list(made)}"
                    )
                kind = derived.METHODS[made[source]["method"]].output
                level = max(level, DERIVED_LEVELS.index(made[source]["level"]))
            elif not _names_an_external(source):
                raise ValueError(
                    f"{where}.inputs[{j}]: {source!r} isn't an input. Known: {[*SIM_INPUT_KINDS, *IMAGE_DATA]}, "
                    f"a derived entry above this one (drv.<name>), or an external (ext.<key>)"
                )
            else:
                continue  # an external: `run` checks its key and its array, as the kind this place takes
            if kind != method.inputs[j]:
                raise ValueError(
                    f"{where}.inputs[{j}]: {method.name} takes a {method.inputs[j]} here, but {source} is a {kind}"
                )
        params = entry.get("params", {})
        if not isinstance(params, dict):
            raise ValueError(f"{where}.params must be a dict: {params!r}")
        unknown = [key for key in params if key not in method.settings]
        if unknown:
            raise ValueError(f"{where}.params: unknown settings {unknown}. {method.name} has: {list(method.settings)}")
        made[f"drv.{name}"] = {"name": name, "method": method.name, "inputs": list(inputs),
                               "params": {**method.settings, **params}, "level": DERIVED_LEVELS[level]}
        filled.append(made[f"drv.{name}"])
    return filled


# Where an output folder keeps the once-per-run arrays run.save names, by the prefix of their name. Each
# is one file named by its data's hash, so the same data is stored once, whatever key or run it came from.
RUN_ARRAY_FOLDERS = {"ext": "externals", "drv": "derived"}


def _run_arrays_to_save(saved: list[str], arrays: dict, records: dict, hashes: dict) -> dict[str, tuple]:
    """The once-per-run arrays run.save names: "ext.<key>" (an external) and "drv.<name>" (a derived entry
    made only from externals), each -> (the array, its hash). Raises ValueError for an external that no
    metric or derived entry uses: only those are loaded, checked and hashed."""
    to_save = {}
    for name in saved:
        if _stage(name) not in RUN_ARRAY_FOLDERS or (name.startswith("drv.") and name not in hashes):
            continue  # a sim.* or img.* item, or a derived entry made per simulation or image: saved per model
        if name not in arrays:  # an external (a derived name was checked with the request)
            used = sorted(key for key in arrays if key.startswith(EXTERNAL_PREFIX))
            raise ValueError(
                f"run.save: {name} isn't an external a metric or derived entry uses, so there's nothing to "
                f"save. Used: {used}"
            )
        digest = hashes[name]["hash"] if name in hashes else records[name[len(EXTERNAL_PREFIX):]]["hash"]
        to_save[name] = (arrays[name], digest)
    return to_save


def _save_run_arrays(root: Path | None, to_save: dict[str, tuple]) -> dict[str, str]:
    """Write each once-per-run array run.save names to the output folder, as `externals/<hash>.npy` or
    `derived/<hash>.npy`, unless a file of that hash is already there. Returns name -> that path, relative
    to the output folder, for the run's record."""
    files = {}
    for name, (array, digest) in to_save.items():
        file = f"{RUN_ARRAY_FOLDERS[_stage(name)]}/{digest}.npy"
        if not (root / file).exists():
            (root / file).parent.mkdir(parents=True, exist_ok=True)
            _write_atomically(root / file, lambda f, array=array: np.save(f, array))
        files[name] = file
    return files


def _derive_for_the_run(entries: list[dict], arrays: dict, files: dict, metric_sections: dict,
                        image_configs: list) -> dict[str, dict]:
    """Compute the derived entries made only from externals, once, before anything is simulated, and add
    each to `arrays` as "drv.<name>" (and to `files` as needing a shared copy in a pool), so from here
    on it's handled like an external. Records each one's shape and hash in its entry.

    Returns "drv.<name>" -> {"hash"} for the shared copies' file names. Raises ValueError, naming the
    entry, if a method fails, or if a derived image a metric uses isn't the size of every image entry.
    """
    hashes = {}
    used_as_image = {
        name for section in ("img_metrics",) for entry in metric_sections[section] for name in entry["inputs"]
    }
    for i, entry in enumerate(entries):
        if entry["level"] != "run":
            continue
        key = f"drv.{entry['name']}"
        try:
            value = derived.compute(entry["method"], [arrays[name] for name in entry["inputs"]], entry["params"])
        except ValueError as error:
            raise ValueError(f"derived[{i}] ({entry['name']!r}): {error}") from None
        if value.ndim == 2 and key in used_as_image:
            for n, config in enumerate(image_configs):
                if value.shape != (config.height, config.width):
                    raise ValueError(
                        f"derived[{i}] ({entry['name']!r}) is {value.shape[0]} x {value.shape[1]} (height x "
                        f"width), but image[{n}] makes {config.height} x {config.width} images"
                    )
        value = value.view()
        value.flags.writeable = False
        arrays[key], files[key] = value, None
        entry["shape"], entry["hash"] = list(value.shape), array_hash(value)
        hashes[key] = {"hash": entry["hash"]}
        logger.info("simr: derived %r (%s): shape %s, hash %s", entry["name"], entry["method"], value.shape,
                    entry["hash"])
    return hashes


def _metric_entries(request: dict, section: str, made: dict[str, dict]) -> list[dict]:
    """A metric section's entries, filled in. One entry (a dict) or a list of them; a missing section or
    an empty list means no metrics (unlike the stage sections, [] is allowed: a placeholder while a
    config only computes simulations or images). `made` is the derived entries by "drv.<name>"."""
    entries = request.get(section, [])
    if isinstance(entries, dict):
        entries = [entries]
    if not isinstance(entries, (list, tuple)):
        raise ValueError(f"{section} must be a metric entry (a dict) or a list of them: {entries!r}")
    return [_metric_entry(f"{section}[{i}]", entry, section, made) for i, entry in enumerate(entries)]


def _metric_entry(where: str, entry, section: str, made: dict[str, dict]) -> dict:
    """One metric entry, checked against the metrics table before anything runs, with every setting's
    default filled in. The filled-in entry always records all four keys."""
    _reject_unknown(where, entry, METRIC_ENTRY_KEYS)
    if "method" not in entry:
        raise ValueError(f'{where} needs a "method": one of {list(metrics.METHODS)}')
    method = metrics.METHODS.get(entry["method"])
    if method is None:
        raise ValueError(f"{where}.method: unknown method {entry['method']!r}. Known: {list(metrics.METHODS)}")
    if method.setup is not None:
        raise NotImplementedError(
            f"{where}: {method.name} declares a setup step, which simr can't run yet (planned with DL metrics)"
        )
    inputs = entry.get("inputs", [])
    kinds = _input_kinds(method)
    if isinstance(inputs, str) or not isinstance(inputs, (list, tuple)) \
            or not len(method.inputs) <= len(inputs) <= len(kinds):
        raise ValueError(
            f"{where}.inputs: {method.name} takes {len(method.inputs)} input(s), one per kind: {list(method.inputs)}"
            + (f", and optionally its weights (a {metrics.weights_kind(method)}) after them"
               if method.weights else "")
        )
    for j, name in enumerate(inputs):
        if isinstance(name, str) and name in SNAPSHOT_DATA:
            raise ValueError(f"{where}.inputs[{j}]: {name} can't be a metric input yet ({SNAPSHOTS_LATER})")
        if section == "sim_metrics" and name in IMAGE_DATA:
            raise ValueError(f"{where}.inputs[{j}]: an img.* input belongs in img_metrics, not sim_metrics")
        kind = SIM_INPUT_KINDS.get(name, "image" if name in IMAGE_DATA else None)
        if isinstance(name, str) and name.startswith("drv."):
            if name not in made:
                raise ValueError(
                    f"{where}.inputs[{j}]: {name!r} isn't an entry in the derived section, which has {list(made)}"
                )
            if section == "sim_metrics" and made[name]["level"] == "img":
                raise ValueError(
                    f"{where}.inputs[{j}]: {name} is made from img.* items, so it belongs in img_metrics, "
                    f"not sim_metrics"
                )
            kind = derived.METHODS[made[name]["method"]].output
        elif kind is None:
            if not _names_an_external(name):
                raise ValueError(
                    f"{where}.inputs[{j}]: {name!r} isn't a metric input. Known: "
                    f"{[*SIM_INPUT_KINDS, *IMAGE_DATA]}, a derived entry (drv.<name>), or an external (ext.<key>)"
                )
            continue  # an external: `run` checks its key and its array, as the kind this place takes
        if kind != kinds[j]:
            raise ValueError(
                f"{where}.inputs[{j}]: {method.name} takes a {kinds[j]} here, but {name} is a {kind}"
            )
    from_model = [made[name]["level"] if name in made else "img" if name in IMAGE_DATA
                  else "sim" if name in SIM_INPUT_KINDS else "run" for name in inputs]  # an external: "run"
    if all(level == "run" for level in from_model):
        raise ValueError(
            f"{where}: no simr item among the inputs {list(inputs)}, so the value wouldn't depend on the model"
        )
    if section == "img_metrics" and "img" not in from_model:
        raise ValueError(f"{where}: no img.* input; a metric that uses only sim.* items belongs in sim_metrics")
    select = entry.get("select")
    if select is not None:
        if method.kind != "descriptive":
            raise ValueError(
                f"{where}.select: {method.name} is a scalar method; select picks one float out of a descriptive one"
            )
        if select not in method.scalar_outputs:
            raise ValueError(
                f"{where}.select: {select!r} isn't a single-float output of {method.name}. "
                f"Choices: {list(method.scalar_outputs)}"
            )
    params = entry.get("params", {})
    if not isinstance(params, dict):
        raise ValueError(f"{where}.params must be a dict: {params!r}")
    unknown = [key for key in params if key not in method.settings]
    if unknown:
        raise ValueError(f"{where}.params: unknown settings {unknown}. {method.name} has: {list(method.settings)}")
    return {"method": method.name, "inputs": list(inputs), "select": select, "params": {**method.settings, **params}}


def _names_an_external(name) -> bool:
    """True for "ext.<key>" with a key that is a plain name (`PLAIN_NAME`): how a request names an external."""
    return isinstance(name, str) and name.startswith(EXTERNAL_PREFIX) \
        and PLAIN_NAME.fullmatch(name[len(EXTERNAL_PREFIX):]) is not None


def _input_kinds(method: metrics.Metric) -> tuple[str, ...]:
    """The kind each place in a metric entry's `inputs` takes: the method's inputs, then, for a method
    that can use weights, its optional weights (whose kind follows from the first input)."""
    return method.inputs + ((metrics.weights_kind(method),) if method.weights else ())


def _check_external_weights(sections: dict[str, list[dict]], arrays: dict[str, np.ndarray]) -> None:
    """Before anything runs: where an entry's weights and the input they weigh (its first) are both
    known already (externals, or derived from them), they must match, by the metrics' own rule
    (`metrics.check_weights`). Otherwise every model's cell would fail the same way, after its simulation."""
    for section, entries in sections.items():
        for k, entry in enumerate(entries):
            method, inputs = metrics.METHODS[entry["method"]], entry["inputs"]
            if not method.weights or len(inputs) <= len(method.inputs):
                continue
            first, weights = inputs[0], inputs[-1]
            if first in arrays and weights in arrays:
                metrics.check_weights(arrays[weights], arrays[first], method.inputs[0],
                                      f"{section}[{k}]: the weights {weights!r} (for {first!r})")


def _external_uses(sections: dict[str, list[dict]], derived_entries: list[dict]) -> dict[str, tuple[str, str]]:
    """The externals the filled-in derived and metric entries use: key -> (the input kind it's used as,
    the first place that uses it). One external has one kind: using a key as two kinds is an error."""
    uses: dict[str, tuple[str, str]] = {}
    places = {"derived": [(entry, derived.METHODS[entry["method"]].inputs) for entry in derived_entries]}
    for section, entries in sections.items():
        places[section] = [(entry, _input_kinds(metrics.METHODS[entry["method"]])) for entry in entries]
    for section, entries in places.items():
        for k, (entry, kinds) in enumerate(entries):
            for j, name in enumerate(entry["inputs"]):
                if name in SIM_INPUT_KINDS or name in IMAGE_DATA or name.startswith("drv."):
                    continue
                key = name[len(EXTERNAL_PREFIX):]
                where = f"{section}[{k}].inputs[{j}]"
                if key in uses and uses[key][0] != kinds[j]:
                    raise ValueError(
                        f"{where}: the external {key!r} is used as a {kinds[j]} here but as a "
                        f"{uses[key][0]} in {uses[key][1]}; one external has one kind"
                    )
                uses.setdefault(key, (kinds[j], where))
    return uses


def _read_externals(externals, uses: dict[str, tuple[str, str]], image_configs: list) -> tuple[dict, dict, dict]:
    """The external arrays the metrics use, loaded, checked and hashed before anything runs. Returns three
    dicts: by the name a request uses ("ext.<key>"), the read-only float32 array, and the file a pool's
    workers can map as it is (a float32 .npy the caller gave by path), else None; and by plain key, its
    record `{"source", "shape", "hash"}` (see `SimrResult`). `uses` is `_external_uses`' dict, by key.
    Raises ValueError for any problem (see `run`)."""
    if externals is None:
        externals = {}
    if not isinstance(externals, dict):
        raise ValueError(f"externals must be a dict, key -> array or path: got {type(externals).__name__}")
    for key in externals:
        if not isinstance(key, str) or not PLAIN_NAME.fullmatch(key):
            raise ValueError(
                f"externals: a key must be letters, digits and _, not starting with a digit (a request names it "
                f"{EXTERNAL_PREFIX}<key>): {key!r}"
            )
    for key, (_, where) in uses.items():
        if key not in externals:
            given = f"externals has {sorted(externals)}" if externals else "no externals were given"
            raise ValueError(f"{where}: {EXTERNAL_PREFIX}{key} names an external the run wasn't given: {given}")
    unused = sorted(set(externals) - set(uses))
    if unused:
        logger.info("simr: externals no metric uses, ignored: %s", unused)
    arrays, files, records = {}, {}, {}
    for key, (kind, where) in uses.items():
        array, files[key], source, expected = _external_array(key, externals[key])
        metrics.check_input(kind, array, f"externals[{key!r}] (used by {where})")
        if kind == "image":
            for i, config in enumerate(image_configs):
                if array.shape != (config.height, config.width):
                    raise ValueError(
                        f"externals[{key!r}] (used by {where}) is {array.shape[0]} x {array.shape[1]} "
                        f"(height x width), but image[{i}] makes {config.height} x {config.width} images"
                    )
        digest = array_hash(array)
        if expected is not None and expected != digest:
            raise ValueError(f"externals[{key!r}]: the data's hash is {digest}, not the expected {expected}")
        arrays[key] = array
        records[key] = {"source": source, "shape": list(array.shape), "hash": digest}
        logger.info("simr: external %r: %s, shape %s, hash %s", key, source, array.shape, digest)
    return ({EXTERNAL_PREFIX + key: array for key, array in arrays.items()},
            {EXTERNAL_PREFIX + key: file for key, file in files.items()}, records)


def array_hash(array: np.ndarray) -> str:
    """The hash that identifies an external's data: SHA-256 of its values as little-endian float32,
    with its shape. The same data gives the same hash from memory or from a file, on any machine. To
    get the hash to expect for a file: `simr.array_hash(np.load(path))`."""
    data = np.ascontiguousarray(array, dtype="<f4")
    digest = hashlib.sha256(f"float32{np.shape(array)}".encode())
    digest.update(memoryview(data).cast("B") if data.size else b"")
    return digest.hexdigest()


def _external_array(key: str, value) -> tuple[np.ndarray, Path | None, str, str | None]:
    """One external as a read-only float32 array: `value` itself, or the .npy file it's the path of (given
    as the path, or as `{"path": ..., "hash": ...}` with the hash its data must have). Also returns that
    file when it already holds float32, so a pool's workers can map it as it is (else None); the source
    for the record (the path, or "memory"); and the expected hash (None when none was given)."""
    file, source, expected = None, "memory", None
    if isinstance(value, dict):
        if "path" not in value or set(value) - {"path", "hash"}:
            raise ValueError(
                f'externals[{key!r}]: a dict holds "path" and, optionally, "hash": got the keys {sorted(value)}'
            )
        expected = value.get("hash")
        if expected is not None and not isinstance(expected, str):
            raise ValueError(f"externals[{key!r}]: the hash must be a string: {expected!r}")
        value = value["path"]
        if not isinstance(value, (str, Path)):
            raise ValueError(f"externals[{key!r}]: the path must be a string or Path: {value!r}")
    if isinstance(value, (str, Path)):
        path = Path(value)
        source = str(path)
        if not path.is_absolute() or path.suffix != ".npy":
            raise ValueError(f"externals[{key!r}]: a path must be absolute and name a .npy file: {str(value)!r}")
        try:
            value = np.load(path, mmap_mode="r", allow_pickle=False)  # mapped, not read into this process
        except (OSError, ValueError) as error:
            raise ValueError(f"externals[{key!r}]: can't load {path}: {error}") from None
        if value.dtype == np.float32:
            file = path
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "fiu":
        got = f"{value.dtype} array" if isinstance(value, np.ndarray) else type(value).__name__
        raise ValueError(f"externals[{key!r}] must be a numeric numpy array or the path of a .npy file: got {got}")
    with np.errstate(over="ignore"):  # a value too big for float32 becomes inf, caught just below
        array = np.ascontiguousarray(value, dtype=np.float32).view()
    if not np.isfinite(array).all():
        raise ValueError(f"externals[{key!r}] holds NaN or inf (as float32)")
    array.flags.writeable = False
    return array, file, source, expected


# Where a pool's workers share externals: a folder that lives in memory, not on disk (Linux). Each node
# has its own, so sharing through it works only among processes on one node.
SHARED_MEMORY = Path("/dev/shm")


def _share_externals(arrays: dict[str, np.ndarray], files: dict[str, Path | None],
                     records: dict[str, dict]) -> tuple[dict, Path | None]:
    """Put one copy of each external where every worker of a pool on this node can map it, so the tasks
    carry paths instead of the arrays (which would be copied to a worker once per model).

    An external the caller gave as a float32 .npy file is mapped from that file, with no copy. Every
    other one is written once, as `<hash>.npy` (the hash in `records`, so the same data under two keys
    is written once), to a new folder in `SHARED_MEMORY` (the system's temporary folder, on disk, where
    there's no /dev/shm). Workers map the files read-only (`_open_externals`), so the
    node holds each external in memory once, however many workers use it.

    Returns key -> path, and the folder made (None if nothing was written), which `run` removes when
    the run ends. Raises ValueError, before writing, if the folder's free space is too small.
    """
    paths = {key: str(files[key]) for key in arrays if files[key] is not None}
    to_write = {key: array for key, array in arrays.items() if key not in paths}
    if not to_write:
        return paths, None
    _check_one_node(sorted(to_write))
    root = SHARED_MEMORY if SHARED_MEMORY.is_dir() else Path(tempfile.gettempdir())
    needed, free = sum(array.nbytes for array in to_write.values()), shutil.disk_usage(root).free
    if needed >= free:
        raise ValueError(
            f"the externals {sorted(to_write)} need {needed / 2**20:.1f} MB in {root} to be shared with the "
            f"pool's workers, but {free / 2**20:.1f} MB is free there (in Docker, raise it with --shm-size)"
        )
    folder = Path(tempfile.mkdtemp(prefix="simr_externals_", dir=root))
    try:
        for key, array in to_write.items():
            path = folder / f"{records[key]['hash']}.npy"
            if not path.exists():
                np.save(path, array)
            paths[key] = str(path)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    logger.info("simr: externals %s shared with the workers through %s (%.1f MB)",
                sorted(to_write), folder, needed / 2**20)
    return paths, folder


# What MPI launchers tell every rank: (ranks on this node, ranks in the job). OpenMPI's mpirun, then
# MPICH / Intel MPI (Hydra).
MPI_NODE_VARIABLES = (("OMPI_COMM_WORLD_LOCAL_SIZE", "OMPI_COMM_WORLD_SIZE"), ("MPI_LOCALNRANKS", "PMI_SIZE"))


def _check_one_node(keys: list[str]) -> None:
    """Stop a run, before anything is written, whose externals must go through this node's memory
    (`keys`) when it was launched by MPI on more than one node: workers on other nodes couldn't see
    them. Read from the launcher's environment, so `simr` never imports `mpi4py`. Without those
    variables (no MPI launcher) there is nothing to check; a worker that can't see an external still
    stops the run when it starts (`_open_externals`)."""
    for local_name, size_name in MPI_NODE_VARIABLES:
        if local_name in os.environ and size_name in os.environ:
            local, size = int(os.environ[local_name]), int(os.environ[size_name])
            if local < size:
                raise ValueError(
                    f"the externals {keys} are shared through this node's memory (/dev/shm), but this MPI "
                    f"job has {size} ranks and only {local} on this node ({socket.gethostname()}). Run "
                    f"it on one node (e.g. one job per target), or give the externals as float32 .npy "
                    f"files on a disk every node can read, which are used in place"
                )
            return


# The externals this process has mapped, by (path, modified time, size): a worker maps each once and
# uses it for every model of a run. Only the latest task's are kept, so a pool that outlives many runs
# doesn't hold on to the earlier runs' memory.
_OPEN_EXTERNALS: dict[tuple, np.ndarray] = {}


def _open_externals(externals: dict) -> dict[str, np.ndarray]:
    """A task's externals as arrays: an array is used as it is; a path (`_share_externals`) is mapped
    read-only, once per process. Raises `SimrRunError` if this process can't see a path, which means
    it isn't on the node that started the run."""
    opened, keep = {}, {}
    for key, value in externals.items():
        if isinstance(value, np.ndarray):
            opened[key] = value
            continue
        try:
            stat = os.stat(value)
        except OSError:
            raise SimrRunError(
                f"external {key!r}: this worker (on {socket.gethostname()}) can't see {value}. Externals are "
                f"shared through one node's memory, so every worker must run on the node that started the run"
            ) from None
        identity = (value, stat.st_mtime_ns, stat.st_size)
        array = keep.get(identity, _OPEN_EXTERNALS.get(identity))  # `keep`: two keys can share one file
        if array is None:
            array = np.load(value, mmap_mode="r").view(np.ndarray)
        opened[key] = keep[identity] = array
    _OPEN_EXTERNALS.clear()
    _OPEN_EXTERNALS.update(keep)
    return opened


def _names(run_section: dict, key: str, made: dict[str, dict]) -> list[str]:
    """run.return's or run.save's names, checked. `made` is the derived entries by "drv.<name>": both
    lists may name them. run.save may also name externals ("ext.<key>"); `run` checks those against the
    externals the entries use."""
    names = run_section.get(key, [])
    if isinstance(names, str):
        raise ValueError(f'run.{key} must be a list of names, e.g. ["{names}"]')
    known = [*SIM_DATA, *IMAGE_DATA, *made]
    unknown = [name for name in names if name not in known and not (key == "save" and _names_an_external(name))]
    if unknown:
        also = ", or an external a metric or derived entry uses (ext.<key>)" if key == "save" else ""
        raise ValueError(f"unknown names in run.{key}: {unknown}. Known: {known}{also}")
    return list(dict.fromkeys(names))  # drop repeats, keep order


def _stage_configs(request: dict, section: str, kind: type) -> list:
    """A stage's entries (one dict or config, or a list of them) as configs; one default config if the
    section is missing."""
    entries = request.get(section, [{}])
    if isinstance(entries, (dict, kind)):
        entries = [entries]
    if not isinstance(entries, (list, tuple)):
        raise ValueError(f"{section} must be a dict or a list of them: {entries!r}")
    if len(entries) == 0:
        raise ValueError(f"{section} is an empty list")
    return [_stage_config(f"{section}[{i}]", entry, kind) for i, entry in enumerate(entries)]


def _stage_config(where: str, entry, kind: type):
    if isinstance(entry, kind):
        return entry
    if not isinstance(entry, dict):
        raise ValueError(f"{where} must be a dict or {kind.__name__}: {entry!r}")
    _reject_unknown(where, entry, [f.name for f in fields(kind)])
    hints = typing.get_type_hints(kind)
    for key, value in entry.items():
        if not _has_type(value, hints[key]):
            raise ValueError(f"{where}.{key} must be {_type_name(hints[key])}: {value!r}")
    try:
        return kind(**entry)
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from error


def _has_type(value, hint) -> bool:
    """Whether a config value fits its field's type hint. Integers fit a float field (JSON writes 1.0 as 1);
    True and False fit neither numbers nor strings. A tuple field takes a list or tuple of that length, as
    JSON has no tuples."""
    if isinstance(hint, types.UnionType) or typing.get_origin(hint) is typing.Union:
        return any(_has_type(value, option) for option in typing.get_args(hint))
    if typing.get_origin(hint) is tuple:
        options = typing.get_args(hint)
        return (isinstance(value, (list, tuple)) and len(value) == len(options)
                and all(_has_type(v, option) for v, option in zip(value, options)))
    if isinstance(value, bool):
        return hint is bool
    if hint is int:
        return isinstance(value, (int, np.integer))
    if hint is float:
        return isinstance(value, (int, float, np.integer, np.floating))
    return isinstance(value, hint)


def _type_name(hint) -> str:
    if typing.get_origin(hint) is tuple:
        return f"a list of {len(typing.get_args(hint))} ({', '.join(map(_type_name, typing.get_args(hint)))})"
    options = typing.get_args(hint) if typing.get_args(hint) else (hint,)
    words = {int: "a whole number", float: "a number", str: "text", bool: "true or false", type(None): "null"}
    return " or ".join(words.get(option, option.__name__) for option in options)


def _reject_unknown(where: str, section, known) -> None:
    if not isinstance(section, dict):
        raise ValueError(f"{where} must be a dict: {section!r}")
    unknown = [key for key in section if key not in known]
    if unknown:
        raise ValueError(f"unknown keys in {where}: {unknown}. Known: {list(known)}")
