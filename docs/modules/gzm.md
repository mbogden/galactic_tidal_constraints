# Galaxy Zoo: Mergers (`gzm.py`)

The Galaxy Zoo: Mergers project (Holincheck et al. 2016, MNRAS 459, 720,
[doi:10.1093/mnras/stw649](https://doi.org/10.1093/mnras/stw649)) published SPAM models for 62 pairs of
interacting galaxies, each scored by volunteers. `gzm` rebuilds that set from the project's website, so
the models and their human scores can be used as a fixed test set (e.g. for image comparison metrics).
Cite the paper when using the data, as the [project page](https://data.galaxyzoo.org/mergers.html) asks.

Only downloading exists so far.

## `download`

```bash
python -m galactic_tidal_constraints.gzm download --out ../data/gzm/source [--targets T ...] [--force]
```

```python
from galactic_tidal_constraints import gzm

results = gzm.download(["587722984435351614", "hst_Arp_273"], out)   # {target: manifest entry}
```

For each target (all 62 in `gzm.TARGETS` by default) it downloads
`https://data.galaxyzoo.org/galaxy-zoo-mergers/parameter_files/<target>_combined.txt.gz` and writes into
the output folder:

| File | What it is |
|---|---|
| `<target>_combined.txt.gz` | The file as downloaded, untouched |
| `<target>.txt` | Its model lines above the `#rejected` line, blank lines dropped |
| `manifest.json` | One entry per target: `url`, `downloaded` (UTC), `gz_bytes`, `gz_sha256`, and the model counts `models_total` (the whole file), `models_kept`, `scored`, `unscored` (the `.txt`) |

**A model file's lines:** `<model id>,<score>,<wins>,<comparisons>`, a tab, then the model's 34 SPAM values.
A model never shown to volunteers has only its ID before the tab. The scored models come first; below
`#rejected` are the many models volunteers rejected in the first round, with no scores (about 96% of
each file), which `<target>.txt` leaves out.

**Reruns:** an existing `.gz` is reused unless `--force`, and the `.txt` is always rewritten from it. A
failed target (a network error, or a download that isn't gzip) is logged and left out of the manifest;
the others go on, and the exit code is 1.

## Known issues
- The target files (`.pair`, `.meta`, the target images and their frames) aren't on the website as a
  download; `download` doesn't fetch them.
