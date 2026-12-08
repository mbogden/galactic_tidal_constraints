# Galaxy Zoo: Mergers (`gzm.py`)

The Galaxy Zoo: Mergers project (Holincheck et al. 2016, MNRAS 459, 720,
[doi:10.1093/mnras/stw649](https://doi.org/10.1093/mnras/stw649)) published SPAM models for 62 pairs of
interacting galaxies, each scored by volunteers. `gzm` rebuilds that set from the project's website, so
the models and their human scores can be used as a fixed test set (e.g. for image comparison metrics).
Cite the paper when using the data, as the [project page](https://data.galaxyzoo.org/mergers.html) asks.

Two commands: `download` gets the model files and writes each target's scored models; `select` writes a
run folder inside a target: which of its models to simulate, and how. Running one is plain `simr`.

```bash
python -m galactic_tidal_constraints.gzm download --data ../data/gzm
python -m galactic_tidal_constraints.gzm select --data ../data/gzm --targets 587722984435351614
RUN=../data/gzm/sdss_587722984435351614/bins10_per10_seed0_100k
python -m galactic_tidal_constraints.simr --models $RUN/models.txt --config $RUN/config.json --output $RUN
```

## The data folder
Both commands take one data folder (`--data`, e.g. `../data/gzm`, outside the repo), shared by any
experiment that needs the models:

```
data/gzm/
├── source/                              the website's files (download)
│   ├── manifest.json
│   ├── 587722984435351614_combined.txt.gz
│   └── 587722984435351614.txt
├── sdss_587722984435351614/             one folder per target (download)
│   ├── models.txt                       every scored model, best first
│   ├── scores.csv                       their Zoo IDs and scores, same order
│   ├── bins10_per10_seed0_100k/         a run folder (select)
│   │   ├── config.json                  the request: how to simulate
│   │   ├── models.txt                   the request: which models
│   │   ├── selection.csv                their Zoo IDs and scores, same order
│   │   ├── catalog.json                 what was done (simr)
│   │   └── model_000000/ …              each model's saved data (simr)
│   └── all_orbits/
├── hst_Arp_273/
└── …
```

A target's folder is `sdss_<id>` for an SDSS ID and the `hst_…` name as is (`target_folder(target)`);
the website's names (`gzm.TARGETS`) stay in `source/` and the URLs. Each level is made only from the one
above it. In a run folder, `config.json` and `models.txt` are what was asked; `simr`'s catalog and each
`model.json` are the record of what was done (every config field, the code versions, the start times).

## `download`

```bash
python -m galactic_tidal_constraints.gzm download --data ../data/gzm [--targets T ...] [--force]
```

```python
from galactic_tidal_constraints import gzm

results = gzm.download(["587722984435351614", "hst_Arp_273"], data)   # {target: manifest entry}
models = gzm.read_target_folder(data / "sdss_587722984435351614")       # ZooModels, best first
```

For each target (all 62 by default) it downloads
`https://data.galaxyzoo.org/galaxy-zoo-mergers/parameter_files/<target>_combined.txt.gz` and writes:

| File | What it is |
|---|---|
| `source/<target>_combined.txt.gz` | The file as downloaded, untouched |
| `source/<target>.txt` | Its model lines above the `#rejected` line, blank lines dropped |
| `source/manifest.json` | One entry per target: `url`, `downloaded` (UTC), `gz_bytes`, `gz_sha256`, and the model counts `models_total` (the whole file), `models_kept`, `scored`, `unscored` (the `.txt`) |
| `<target folder>/models.txt` | Every scored model's 14 parameters, best score first (ties by Zoo ID), as `simr --models` reads them |
| `<target folder>/scores.csv` | `zoo_id,score,wins,comparisons`, one row per line of `models.txt`, after two `#` lines: `models.txt`'s SHA-256, and `source/<target>.txt`'s |

**A model file's lines:** `<model id>,<score>,<wins>,<comparisons>`, a tab, then the model's 34 SPAM values.
A model never shown to volunteers has only its ID before the tab; these unscored models stay only in
`source/`. Below `#rejected` are the many models volunteers rejected in the first round, with no scores
(about 96% of each file), which `<target>.txt` leaves out.

**Reruns:** an existing `.gz` is reused unless `--force`, and the `.txt` and the target's folder are always
rewritten from it. A failed target (a network error, or a download that isn't gzip) is logged and left out
of the manifest; the others go on, and the exit code is 1.

## `select`

```bash
python -m galactic_tidal_constraints.gzm select --data ../data/gzm [--targets T ...] \
    [--per-bin 10|all] [--bin-width 0.1] [--seed 0] [--particles 100000 | --orbits] [--force]
```

```python
models = gzm.read_target_folder(data / "sdss_587722984435351614")
chosen = gzm.choose(models, bin_width=0.1, per_bin=10, seed=0)   # best score first
```

For each target it writes one run folder inside the target's folder, named by its choices
(`run_name`): **which models** and **how to simulate them**.

- **Which models:** most models score low (about three quarters below 0.3), so taking them all, or the
  top few, gives a lopsided set. `--per-bin N` takes up to N models from each score bin instead:
  [0, 0.1), [0.1, 0.2) … [0.9, 1.0], a score of 1 in the top bin. A bin with more is sampled at random
  (numpy's generator with `--seed`); one with fewer gives all of them. `--per-bin all` takes every
  scored model. The same target folder and settings always give the same set.
- **How:** `--particles N` per galaxy, saving `sim.particles`, `sim.unperturbed` and `sim.timing`; or
  `--orbits`, saving only `sim.orbit`.
- **The name:** `bins10_per10_seed0_100k` (the defaults), `all_1k`, `all_orbits`. Bins are counted, not
  given by their width, so names have no dots. An existing run folder's request files aren't replaced
  without `--force`.

| File | What it is |
|---|---|
| `models.txt` | The chosen models' 14 parameters, best score first, as `simr --models` reads them |
| `selection.csv` | `zoo_id,score,wins,comparisons`, one row per line of `models.txt`, after two `#` lines: `models.txt`'s SHA-256, and the source (the target folder's `models.txt` SHA-256, then `bin_width`, `per_bin`, `seed`, or `all`) |
| `config.json` | The `simr` config (`simr_config`) |

**The config** uses the settings the models were made with, those of the Java version the project ran
(JSPAM's `archive/src/`): `lnl` 0.001, heat 0, and `normalization`, `heat_mode` and `start` set to
`"wallin"` ([spam_physics.md](../spam_physics.md)); seed 0.

## Joining scores to results
`simr` doesn't know Zoo IDs: it names models by number. The link is the row: in a run's record,
`model_ids[m]` is the model that line m of `models.txt` became, and row m of `selection.csv` is its Zoo
model. In a fresh run folder, line 1 is `model_000000/`.

```python
catalog = simr.load_catalog(run)                   # the run folder
record = catalog["runs"][-1]
rows = gzm.read_selection(run)                     # checks models.txt's hash first
for row, model_id in zip(rows, record["model_ids"]):
    ...  # row["zoo_id"], row["score"] ↔ model_id's saved data
```

`read_selection` stops if `models.txt` was edited or re-sorted after `selection.csv` was written. Without
it, skip the `#` lines (`pandas.read_csv(..., comment="#")`) and check the hash yourself.

## Functions

| Function | Returns |
|---|---|
| `download(targets, data, force)` | Downloads and writes the target folders; `{target: manifest entry}` or `{"error": …}` |
| `target_folder(target)` | A target's folder name |
| `read_target(path)` | A `source/<target>.txt`'s scored models as `ZooModel`s (`zoo_id`, `score`, `wins`, `comparisons`, `parameters`: the first 14 values; score and parameters kept as the file's text), in file order. A malformed line is a ValueError naming it |
| `read_target_folder(folder)` | A target folder's `ZooModel`s, `models.txt` and `scores.csv` checked against each other |
| `score_bins(models, bin_width)` | The models in each bin. `bin_width` must divide 1 evenly |
| `choose(models, bin_width, per_bin, seed)` | The chosen set, best score first (ties by Zoo ID); `per_bin` None = all |
| `run_name(per_bin, bin_width, seed, particles)` | A run folder's name; `particles` None = orbits |
| `simr_config(particles)` | The `simr` config; `particles` None = orbits only |
| `write_selection(models, folder, config, source, force)` | Writes a run folder's three files |
| `read_selection(folder, table="selection.csv")` | A table's rows (`scores.csv` in a target's folder), after checking `models.txt` |
| `select(targets, data, bin_width, per_bin, seed, particles, force)` | A run folder per target; `{target: {"folder", "chosen", "scored", "per_bin"}}` or `{"error": …}` |
| `pass_analytics(source, targets=None, top=1, config=None)` | `(rows, skipped)`: the pass each target's best models describe, one row per disk. See below |

## The pass a model describes: `pass_analytics`
Each target's best models, measured by analytics alone: every model's moca model and its tidal
predictors ([encounter_analysis.md](encounter_analysis.md)). No particles are run; a model takes a
fraction of a second.

```python
from galactic_tidal_constraints.simr.simulation import SimulatorConfig

config = SimulatorConfig(far_force="inverse_square")
rows, skipped = gzm.pass_analytics(data / "source", top=5, config=config)             # every target
rows, skipped = gzm.pass_analytics(data / "source", ["hst_Arp_273"], top=None)        # one, all its scored models
rows[0]   # {"target": "hst_Arp_273", "zoo_id": ..., "score": 0.95, "rank": 1, "disk": 1, "gzm_time": 2.9,
          #  "moca_distance": ..., "moca_speed": ..., ..., "orbit_shape": ..., "P": ..., "S": ..., "alpha": ...}
```

- **`rows`:** one dict per disk, two per model, ordered by target, rank (1 is the best score) and disk.
  Each holds the model's labels, `gzm_time` (from the moca to the moment the model describes), the moca
  model's ten numbers, the orbit's predictors (the same on both rows) and that disk's predictors.
- **`skipped`:** the models with no pass between t = 0 and t = -30, or whose predictors can't be
  measured, each with its `reason`. They are listed, never dropped silently.
- **The settings matter.** The pass a model describes depends on the `config` its orbit is traced
  with, so keep the config beside the rows. `None` is the simulator's defaults.
- It imports the simulator only when called, so the rest of `gzm` still works without it.

## Known issues
- **Some targets' best models sit right at the moca, not explained yet.** In 9 of the 62 targets, a median
  of 71% of the disks of the best-scoring tenth of models are seen less than 0.1 turns after the moca
  (`pass_analytics`, `turns_since_moca`), when tidal features have hardly had time to grow. Their features
  may come from an earlier pass, a filter on time may be wrong for them, or the scores may reflect
  something else. Don't assume a target's good models are all well past their pass.
- **Duplicate models:** 1,813 of the 58,602 scored models have the same 14 values as another model of the
  same target, under a different Zoo ID and score (they likely differ only in values `simr` doesn't use).
  `simr` treats them as one model, one id and one folder, so a result can't be traced to its Zoo model by
  its values; the row join above handles them (both rows get the same `model_id`).
- The target files (`.pair`, `.meta`, the target images and their frames) aren't on the website as a
  download; `download` doesn't fetch them.
