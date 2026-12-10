# galactic_tidal_constraints

Simulates galaxy collisions with SPAM and compares them to observed and simulated galaxies, to study
what tidal features can tell us about how galaxies interact. Formerly `galaxyJSPAM`.

> **Status: being rewritten.** This `modern` branch is a from-scratch rewrite as an installable,
> reproducible package. The working research code is on the
> [`working_research`](https://github.com/mbogden/galactic_tidal_constraints/tree/working_research)
> branch. Decisions behind the rewrite are in [PLAN.md](PLAN.md).

**What works today:**
- **The Simulator stage** (`simr/simulation.py`): runs SPAM from Python, one simulation at a time,
  with SPAM's physics settings exposed (unit galaxy, dynamical friction, start time, seed).
- **The `simr` workflow** (`simr/simr.py`): runs many models through the simulator, hands back or
  saves the data you ask for, records every run in a catalog, reuses what's already saved, and
  carries on past failed simulations. From Python or the command line, in one process, a local pool
  or MPI.
- **The Image Creator stage** (`simr/image_creator.py`, a first draft): turns a particle set into an image,
  with the two galaxies' centers on chosen pixels, and maps orbits into the same pixels. `simr` returns,
  saves and reuses images (`img.model`, `img.unperturbed`).
- **The Metrics stage** (`simr/metrics.py`, a first draft) and **derived arrays** (`simr/derived.py`):
  metrics compare a model's orbit, particles or images with each other or with arrays from outside
  the run (externals, e.g. a target); derived arrays (windows, weight images, edge maps) feed them as
  data or weights. `simr` computes them for every model, combines the scalar ones into one composite
  score per model, and records the values in the catalog.
- **Running on Babbage**, MTSU's Slurm cluster, with the project's image.

**Next:** more image metrics, the optimizer and the TNG application.

## SPAM
Collisions are simulated with SPAM, by John Wallin and collaborators, through a modified fork of the
original code:

- Original: [jfwallin/JSPAM](https://github.com/jfwallin/JSPAM)
- Fork used here: [mbogden/JSPAM](https://github.com/mbogden/JSPAM), installed as the `jspam`
  package at the commit pinned in `pyproject.toml`

## Install
The project runs inside its image, [`ogdenm12/gtc-base-image:v6`](https://hub.docker.com/r/ogdenm12/gtc-base-image)
(recipe: [docker/Dockerfile](docker/Dockerfile)). It has Python, uv, gfortran, OpenMPI 4.1.6 and
every library `uv.lock` pins (`jspam` included), so nothing is installed: the image's `python` runs
this package straight from your checkout. Use Docker on your own machine and Apptainer on clusters
([docs/guides/running_on_babbage.md](docs/guides/running_on_babbage.md)). From the repo's root:
```bash
docker run --rm -it -v "$PWD:/src:ro" ogdenm12/gtc-base-image:v6 bash -lc \
  "cp -r /src /work && cd /work && export PYTHONPATH=/work/src && bash"
```
The repo is mounted read-only and copied into the container, so nothing is written to your checkout.
In Git Bash on Windows, put `MSYS_NO_PATHCONV=1` before `docker run`, or Git Bash rewrites the `/src`
path. If your `uv.lock` has changed since the image was built, use `uv sync` inside the image
instead; for that, and to work on the repo in place, run notebooks or save data, see
[docs/guides/docker_image.md](docs/guides/docker_image.md).

Without the image: Python 3.12 or newer, git, `gfortran` and a C compiler (Linux, macOS or WSL).
With [uv](https://docs.astral.sh/uv/), from the repo's root:
```bash
uv sync                       # the package, jspam (compiled on install), pytest and h5py
uv sync --group notebook      # also JupyterLab and matplotlib, for the notebooks
uv sync --group mpi           # also mpi4py, for --mode mpi (needs an MPI library)
uv sync --group tng           # h5py, for the TNG readers (already in a plain uv sync, for the tests)
uv sync --group analysis      # also scipy, for analysis outside the package
```

## Quick start
From Python:
```python
from galactic_tidal_constraints.simr import simr

models = simr.read_models("models.txt")                 # (N, 14): one model per row
result = simr.run(models, {"run": {"return": ["sim.orbit"]}})
result.data["sim.orbit"][0, 0]                          # model 0's orbit, simulator entry 0
```

From the command line, saving each simulation's particles to `runs/`:
```bash
echo '{"run": {"save": ["sim.particles"]}}' > config.json
uv run python -m galactic_tidal_constraints.simr --models models.txt --config config.json \
  --output runs --mode local
```
A models file has one model per line: SPAM's 14 parameters, comma-separated. Everything else (the
request, the output folder and catalog, failures, modes) is in
[docs/modules/simr.md](docs/modules/simr.md).

The notebooks in [`examples/notebooks/`](examples/notebooks/) are the guided way in:
`simulator_tour.ipynb` for the Simulator stage, `simr_tour.ipynb` for the workflow,
`image_tour.ipynb` for the Image Creator (on its own, through `simr`, and saving and loading images),
`metrics_tour.ipynb` for metrics, externals, derived arrays, the composite and what a run records,
`encounter_tour.ipynb` for the moca frame, the pass predictors and how each encounter figure is made,
and `tng_tour.ipynb` for reading the TNG target table and target archives (it needs the data folder).

## Docs
| Doc | What it covers |
|---|---|
| [architecture.md](docs/architecture.md) | The planned structure of the whole project (a plan; partly built) |
| [configuration.md](docs/configuration.md) | How to write a config: its sections, how lists combine, the checks, what's recorded, and examples |
| [spam_physics.md](docs/spam_physics.md) | SPAM's physics and every setting the Simulator stage exposes, with code and open questions |
| [tng_physics.md](docs/tng_physics.md) | What the IllustrisTNG values mean: units, the periodic box, how galaxies are defined, and how each fact was checked |
| [modules/simr.md](docs/modules/simr.md) | How `simr` works: inputs, results, saving and reuse, the catalog, the command line |
| [modules/simulation.md](docs/modules/simulation.md) | How the Simulator stage works: a model, `SimulatorConfig`, the functions and what they return, costs |
| [modules/image_creator.md](docs/modules/image_creator.md) | How the Image Creator works: the config, the pixel frame, the image steps |
| [modules/metrics.md](docs/modules/metrics.md) | How the Metrics stage works: the metrics table, input kinds, weights, each method, the composite |
| [modules/derived.md](docs/modules/derived.md) | Derived arrays: arrays made from other arrays, for metrics to use as data or weights |
| [modules/tng.md](docs/modules/tng.md) | The TNG module: reading the target table and archives, measuring a galaxy, the box edge, unit conversions |
| [modules/gzm.md](docs/modules/gzm.md) | Galaxy Zoo: Mergers: downloading the 62 targets' models and human scores, choosing evenly scored sets as `simr` inputs |
| [modules/encounter_analysis.md](docs/modules/encounter_analysis.md) | The encounter helper: a model in another frame or at another time, and its moment of closest approach |
| [modules/orbit_measures.md](docs/modules/orbit_measures.md) | The orbit helper: each pass's cost in energy and angular momentum, the pair's fate, and sweeps |
| [guides/running_spam.md](docs/guides/running_spam.md) | Compile and run SPAM itself, from Python or as the Fortran program |
| [guides/running_on_babbage.md](docs/guides/running_on_babbage.md) | Set up an experiment and run `simr` on Babbage |
| [guides/docker_image.md](docs/guides/docker_image.md) | Run in the project's image (copies, working in place, notebooks, saving data, Apptainer), check it, and make a new tag |

## Repo layout
```
src/galactic_tidal_constraints/
├── simr/            simulation.py (Simulator stage), simr.py (workflow), image_creator.py (Image Creator),
                     metrics.py (Metrics stage), derived.py (derived arrays), __main__.py (command line)
├── encounter_analysis.py   one encounter from any moment and in any frame (a helper beside simr)
├── orbit_measures.py       a whole orbit pass by pass: energy, angular momentum, fate; sweeps (a helper beside simr)
└── tng.py           TNG targets: readers, galaxy measurements, units, measuring a target, SPAM's 14 parameters, a target's orbit and particles, the targets' files
docs/                the docs above: overview and references at the top
├── modules/         one per code module
└── guides/          how-to guides
examples/
├── configs/         example configs and a models file
├── notebooks/       guided tours
├── slurm/           Slurm job scripts for Babbage
└── spam/            a check that the original SPAM runs correctly
docker/              the base image's Dockerfile and its checks
tests/               pytest tests
```

## Tests
In the image, from the repo's root:
```bash
docker run --rm -v "$PWD:/src:ro" ogdenm12/gtc-base-image:v6 bash -lc \
  "cp -r /src /work && cd /work && PYTHONPATH=src python -m pytest"
```
Inside a running container:
```bash
python -m pytest                  # everything
python -m pytest -m "not slow"    # skip the long tests
```
Without the image (or in a `uv sync` environment), the same with `uv run pytest`.
`test_original_jspam` needs Docker on the host, so it skips inside the container. To run that check,
run `bash examples/spam/check_original_jspam.sh` on the host (Git Bash on Windows).

## Acknowledgements
This project uses data from the [IllustrisTNG](https://www.tng-project.org) project's TNG50 simulation
(Nelson et al. 2019a, 2019b; Pillepich et al. 2019), and its targets were chosen with TNG's
deep-learning morphology catalog, merger history catalog and SubLink merger trees. No TNG data is in
this repository. References: [docs/tng_physics.md](docs/tng_physics.md#acknowledgement).

## License
Licensed under the Academic Free License version 3.0. See [LICENSE](LICENSE). This project's use of
SPAM is modified from the original, as noted in the fork's README.
