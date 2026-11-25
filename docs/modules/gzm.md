# Galaxy Zoo: Mergers (`gzm.py`)

The Galaxy Zoo: Mergers project (Holincheck et al. 2016, MNRAS 459, 720,
[doi:10.1093/mnras/stw649](https://doi.org/10.1093/mnras/stw649)) published SPAM models for 62 pairs of
interacting galaxies, each scored by volunteers. `gzm` rebuilds that set from the project's website, so
the models and their human scores can be used as a fixed test set (e.g. for image comparison metrics).
Cite the paper when using the data, as the [project page](https://data.galaxyzoo.org/mergers.html) asks.

Two commands so far: `download` gets the model files, and `select` chooses an evenly scored set of each
target's models and writes it as `simr` inputs. Running them is plain `simr`.

## The data folder
Both commands take one data folder (`--data`, e.g. `../data/gzm`, outside the repo):

```
data/gzm/
├── source/                       the website's files (download)
│   ├── manifest.json
│   ├── 587722984435351614_combined.txt.gz
│   └── 587722984435351614.txt
├── sdss_587722984435351614/      one folder per target (download)
│   ├── models.txt
│   └── scores.csv
├── hst_Arp_273/
└── …
```

A target's folder is `sdss_<id>` for an SDSS ID and the `hst_…` name as is (`target_folder(target)`);
the website's names (`gzm.TARGETS`) stay in `source/` and the URLs.

## `download`

```bash
python -m galactic_tidal_constraints.gzm download --data ../data/gzm [--targets T ...] [--force]
```

```python
from galactic_tidal_constraints import gzm

results = gzm.download(["587722984435351614", "hst_Arp_273"], data)   # {target: manifest entry}
rows = gzm.read_selection(data / "sdss_587722984435351614", "scores.csv")
```

For each target (all 62 in `gzm.TARGETS` by default) it downloads
`https://data.galaxyzoo.org/galaxy-zoo-mergers/parameter_files/<target>_combined.txt.gz` and writes:

| File | What it is |
|---|---|
| `source/<target>_combined.txt.gz` | The file as downloaded, untouched |
| `source/<target>.txt` | Its model lines above the `#rejected` line, blank lines dropped |
| `source/manifest.json` | One entry per target: `url`, `downloaded` (UTC), `gz_bytes`, `gz_sha256`, and the model counts `models_total` (the whole file), `models_kept`, `scored`, `unscored` (the `.txt`) |
| `<folder>/models.txt` | Every scored model's 14 parameters, best score first (ties by Zoo ID), as `simr --models` reads them |
| `<folder>/scores.csv` | `zoo_id,score,wins,comparisons`, one row per line of `models.txt`, in the same order, after two `#` lines: `models.txt`'s SHA-256, and `source/<target>.txt`'s. Read it with `read_selection(folder, "scores.csv")` |

Unscored models (never shown to volunteers) stay only in `source/`.

**A model file's lines:** `<model id>,<score>,<wins>,<comparisons>`, a tab, then the model's 34 SPAM values.
A model never shown to volunteers has only its ID before the tab. The scored models come first; below
`#rejected` are the many models volunteers rejected in the first round, with no scores (about 96% of
each file), which `<target>.txt` leaves out.

**Reruns:** an existing `.gz` is reused unless `--force`, and the `.txt` and the target's folder are always
rewritten from it. A failed target (a network error, or a download that isn't gzip) is logged and left out of the manifest;
the others go on, and the exit code is 1.

## `select`

```bash
python -m galactic_tidal_constraints.gzm select --data ../data/gzm \
    [--targets T ...] [--per-bin 10|all] [--bin-width 0.1] [--seed 0] [--particles 100000 | --orbits] [--force]
RUN=../data/gzm/sdss_587722984435351614/bins10_per10_seed0_100k
python -m galactic_tidal_constraints.simr --models $RUN/models.txt --config $RUN/config.json --output $RUN
```

```python
models = gzm.read_target(data / "source" / "587722984435351614.txt")   # scored models, file order
chosen = gzm.choose(models, bin_width=0.1, per_bin=10, seed=0)  # best score first
```

Most models score low (about three quarters below 0.3), so taking them all, or the top few, gives a
lopsided set. `select` takes up to `per_bin` models from each score bin instead: [0, 0.1), [0.1, 0.2) …
[0.9, 1.0], a score of 1 in the top bin. A bin with more is sampled at random (numpy's generator with
`seed`); one with fewer gives all of them. Unscored models are left out. The defaults are the standard
sample: the same source files and settings always give the same set.

| Function | Returns |
|---|---|
| `read_target(path)` | A `<target>.txt`'s scored models as `ZooModel`s (`zoo_id`, `score`, `wins`, `comparisons`, `parameters`: the first 14 values, kept as the file's text), in file order. A malformed line is a ValueError naming it |
| `score_bins(models, bin_width)` | The models in each bin. `bin_width` must divide 1 evenly |
| `choose(models, bin_width, per_bin, seed)` | The chosen set, best score first (ties by Zoo ID) |
| `simr_config(particles)` | The `simr` config below |
| `write_selection(models, folder, config, source, force)` | Writes the three files; won't replace them without `force` |
| `read_selection(folder, table="selection.csv")` | The table's rows, after checking that `models.txt` is unchanged |
| `read_target_folder(folder)` | A target folder's models, `models.txt` and `scores.csv` checked against each other |
| `run_name(per_bin, bin_width, seed, particles)` | A run folder's name: `bins10_per10_seed0_100k`, `all_1k`, `all_orbits` (`per_bin` None = all; `particles` None = orbits) |
| `select(targets, data, …)` | All of the above per target, from its folder into a run folder inside it; per target the run folder, the counts chosen per bin, or its error |

**Each run folder** (`<target folder>/<run name>/`) holds the request, and `simr`'s output (`--output`
the same folder) goes beside it:

| File | What it is |
|---|---|
| `models.txt` | The chosen models' 14 parameters, one per line, best score first, as `simr --models` reads them. In a fresh `simr` output, line 1 is `model_000000/` |
| `selection.csv` | `zoo_id,score,wins,comparisons`, one row per line of `models.txt`, in the same order. Two `#` lines come first: `models.txt`'s SHA-256, and the source (the target folder's `models.txt` SHA-256, then `bin_width`, `per_bin`, `seed`, or `all`). Read it with `read_selection`, or skip the `#` lines (`pandas.read_csv(..., comment="#")`) and check the hash yourself |
| `config.json` | The `simr` config |

**The config** (`simr_config`) uses the settings the models were made with, the Java version the project
ran (JSPAM's `archive/src/`): `n1` = `n2` = `particles`, `lnl` 0.001, heat 0, and `normalization`,
`heat_mode` and `start` set to `"wallin"` ([spam_physics.md](../spam_physics.md)); seed 0. It saves
`sim.particles`, `sim.unperturbed` and `sim.timing`, or with `--orbits` only `sim.orbit`.

## Known issues
- Scores join to `simr`'s results by row order only: `models.txt` carries no Zoo IDs. The hash in
  `selection.csv` catches a `models.txt` edited or re-sorted after it was written.
- The target files (`.pair`, `.meta`, the target images and their frames) aren't on the website as a
  download; `download` doesn't fetch them.
