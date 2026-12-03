"""Galaxy Zoo: Mergers models: download them from the project's website, and choose sets of them to simulate.

    python -m galactic_tidal_constraints.gzm download --data DIR [--targets T ...] [--force] [--log-level INFO]
    python -m galactic_tidal_constraints.gzm select --data DIR [--targets T ...] [--per-bin 10|all]
        [--bin-width 0.1] [--seed 0] [--particles 100000 | --orbits] [--force] [--log-level INFO]

The 62 targets' model files come from https://data.galaxyzoo.org/mergers.html (Holincheck et al. 2016,
MNRAS 459, 720, doi:10.1093/mnras/stw649). Each file lists a target's models, the scored ones first, then a
`#rejected` line and the models volunteers rejected in the first round (no scores). Everything goes in one
data folder (`--data`, e.g. `../data/gzm`). For each target, `download` writes:

- `source/<target>_combined.txt.gz`: the file as downloaded, untouched.
- `source/<target>.txt`: its model lines above `#rejected` (blank lines dropped). Each line is
  `<model id>,<score>,<wins>,<comparisons>`, a tab and the model's 34 SPAM values; a model never shown to
  volunteers has only its ID before the tab.
- an entry in `source/manifest.json`: where and when it was downloaded, its size and checksum, and its counts.
- the target's folder (`target_folder`: `sdss_<id>`, or the `hst_…` name as is), with every scored model,
  best score first: `models.txt` (the 14 parameters, `simr --models`) and `scores.csv` (each one's Zoo ID,
  score, wins and comparisons, in the same row order, after two `#` lines: `models.txt`'s SHA-256 and the
  source file's).

`select` writes a run folder inside each target's folder: which models (all of them, or up to `per_bin` from
each score bin, 0.1 wide by default, at random with a fixed seed, so a set spans good, middling and bad
models evenly) and how to simulate them (a particle count, or orbits only). Its name says both
(`run_name`: `bins10_per10_seed0_100k`, `all_1k`, `all_orbits`). It holds the request, ready for `simr`:

- `models.txt`: the chosen models' 14 parameters, best score first (`simr --models`).
- `selection.csv`: each one's Zoo ID, score, wins and comparisons, in the same row order, after two `#`
  lines: `models.txt`'s SHA-256 (check it before joining scores to results) and what the set was chosen from.
- `config.json`: a `simr` config with Wallin's settings, as the models were made (`simr_config`).

`simr`'s output goes in the same folder (`--output` the run folder): what was done (`catalog.json`, one
folder per model) next to what was asked.

Exit codes: 0 when every target was done, 1 when any failed (the others are still kept).
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import logging
import math
import sys
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

URL = "https://data.galaxyzoo.org/galaxy-zoo-mergers/parameter_files/{target}_combined.txt.gz"
REJECTED_MARKER = "#rejected"
MANIFEST = "manifest.json"
SOURCE = "source"  # the data folder's subfolder for the website's files

TARGETS = (
    "1237678620102623480", "587722984435351614", "587724234257137777", "587726033843585146",
    "587727177926508595", "587727178988388373", "587727222471131318", "587728676861051075",
    "587729227151704160", "587731913110650988", "587732136993882121", "587732772130652231",
    "587733080814583863", "587734862680752822", "587735043609329845", "587735665840881790",
    "587736523764334706", "587736941981466667", "587738569246376675", "587738569249390718",
    "587739153356095531", "587739407868690486", "587739505541578866", "587739646743412797",
    "587739647284805725", "587739707420967061", "587739720308818095", "587739721376202860",
    "587739721900163101", "587739810496708646", "587739845393580192", "587741391565422775",
    "587741532784361481", "587741534400217110", "587741602030026825", "587741722819493915",
    "587741817851674654", "587741829658181698", "587742010583941189", "587742014353702970",
    "587742571610243080", "587745402001817662", "587746029596311590", "587747120521216156",
    "588007005230530750", "588011124116422756", "588013383816904792", "588017604696408086",
    "588017604696408195", "588017702948962343", "588017978901528612", "588018055130710322",
    "758874299603222717", "758877153600208945", "hst_Arp_148", "hst_Arp_244",
    "hst_Arp_272", "hst_Arp_273", "hst_Arp_CGCG", "hst_ESO_77-14",
    "hst_NGC_5331", "hst_NGC_6786",
)

_GZIP_MAGIC = b"\x1f\x8b"


def target_folder(target: str) -> str:
    """A target's folder name in the data folder: `sdss_<id>` for an SDSS ID, the `hst_…` name as is."""
    return f"sdss_{target}" if target.isdigit() else target


def model_url(target: str) -> str:
    """The URL of a target's model file."""
    return URL.format(target=target)


def fetch(url: str, timeout: float = 120) -> bytes:
    """Download `url` (following redirects) and return its bytes."""
    request = urllib.request.Request(url, headers={"User-Agent": "galactic_tidal_constraints"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def is_scored(line: str) -> bool:
    """Whether a model line has a score: `<id>,<score>,<wins>,<comparisons>` before the tab."""
    return len(line.split("\t", 1)[0].split(",")) >= 4


def split_rejected(text: str) -> tuple[list[str], int]:
    """A model file's lines above `#rejected` (blank lines dropped), and how many model lines it has in all.

    Lines starting with `#` other than the marker are dropped too. Without a marker every line is kept.
    """
    kept: list[str] = []
    total = 0
    above = True
    for line in text.splitlines():
        if line.startswith(REJECTED_MARKER):
            above = False
            continue
        if not line.strip() or line.startswith("#"):
            continue
        total += 1
        if above:
            kept.append(line)
    return kept, total


def download_target(target: str, out: Path, force: bool = False,
                    fetcher: Callable[[str], bytes] = fetch) -> dict:
    """Download one target's model file into `out` and write its trimmed `.txt`. Returns its manifest entry.

    An existing `.gz` is reused (and not downloaded again) unless `force`; the `.txt` is always rewritten
    from it. The entry's `downloaded` is when this call downloaded the file, or None when it reused one.
    Raises ValueError when the download isn't a gzip file.
    """
    url = model_url(target)
    gz_path = out / f"{target}_combined.txt.gz"
    downloaded = None
    if force or not gz_path.exists():
        data = fetcher(url)
        if not data.startswith(_GZIP_MAGIC):
            raise ValueError(f"{url} did not return a gzip file (starts {data[:40]!r})")
        tmp = gz_path.with_suffix(".gz.part")
        tmp.write_bytes(data)
        tmp.replace(gz_path)
        downloaded = datetime.now(timezone.utc).isoformat(timespec="seconds")
        logger.info("%s: downloaded %.1f MB", target, len(data) / 1e6)
    else:
        data = gz_path.read_bytes()
        logger.info("%s: already downloaded, reusing %s", target, gz_path.name)

    kept, total = split_rejected(gzip.decompress(data).decode("utf-8"))
    (out / f"{target}.txt").write_text("".join(line + "\n" for line in kept), encoding="utf-8", newline="\n")
    scored = sum(is_scored(line) for line in kept)
    return {
        "url": url,
        "downloaded": downloaded,
        "gz_bytes": len(data),
        "gz_sha256": hashlib.sha256(data).hexdigest(),
        "models_total": total,
        "models_kept": len(kept),
        "scored": scored,
        "unscored": len(kept) - scored,
    }


def download(targets: Iterable[str], data: Path, force: bool = False,
             fetcher: Callable[[str], bytes] = fetch) -> dict[str, dict]:
    """Download each target into `data/source/`, update its `manifest.json`, and write the target's folder.

    Returns the manifest entries, failures included. A failed target is logged and recorded as
    `{"error": ...}`, and the rest go on. An entry that reused a file keeps the `downloaded` date the manifest
    already had. The target folders are rewritten every time, from the files in `source/`.
    """
    data = Path(data)
    source = data / SOURCE
    source.mkdir(parents=True, exist_ok=True)
    manifest_path = source / MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    results: dict[str, dict] = {}
    for target in targets:
        try:
            entry = download_target(target, source, force, fetcher)
            write_target(target, data)
        except Exception as error:  # one target's failure doesn't stop the others
            logger.exception("%s: failed", target)
            results[target] = {"error": f"{type(error).__name__}: {error}"}
            continue
        if entry["downloaded"] is None:
            entry["downloaded"] = manifest.get(target, {}).get("downloaded")
        manifest[target] = results[target] = entry
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return results


# ---------------------------------------------------------------------------------------------------------
# select

N_PARAMETERS = 14  # the model values simr uses (x to theta2); a line holds SPAM's 34
SAVE = ["sim.particles", "sim.unperturbed", "sim.timing"]
ORBIT_SAVE = ["sim.orbit"]
FILES = ("models.txt", "selection.csv", "config.json")
_BIN_EDGE = 1e-9  # a score this close below a bin edge counts as on it (0.3 / 0.1 = 2.9999…)


@dataclass(frozen=True)
class ZooModel:
    """One scored model: its Zoo ID, score, votes, and its 14 parameters as written in the file."""
    zoo_id: str
    score: str  # kept as text, so selection.csv repeats the file's value exactly
    wins: int
    comparisons: int
    parameters: tuple[str, ...]  # the first 14 values, as text, so models.txt repeats them exactly

    @property
    def score_value(self) -> float:
        return float(self.score)


def read_target(path: str | Path) -> list[ZooModel]:
    """A trimmed `<target>.txt`'s scored models, in file order. Unscored models are skipped.

    Raises ValueError naming the line when a line isn't `<id>[,<score>,<wins>,<comparisons>]`, a tab and at
    least 14 numbers.
    """
    path = Path(path)
    models = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.startswith("#"):
            continue
        try:
            head, values = line.split("\t", 1)
            fields = head.split(",")
            parameters = tuple(v.strip() for v in values.split(",")[:N_PARAMETERS])
            if len(parameters) < N_PARAMETERS:
                raise ValueError(f"{len(parameters)} values, needs {N_PARAMETERS}")
            [float(v) for v in parameters]
            if len(fields) == 1:
                continue  # never shown to volunteers: no score
            if len(fields) != 4:
                raise ValueError(f"{len(fields)} fields before the tab, needs 1 or 4")
            zoo_id, score, wins, comparisons = fields
            float(score)
            models.append(ZooModel(zoo_id, score, int(wins), int(comparisons), parameters))
        except ValueError as error:
            raise ValueError(f"{path}, line {number}: {error}") from None
    return models


def score_bins(models: list[ZooModel], bin_width: float = 0.1) -> list[list[ZooModel]]:
    """The models in each score bin, [0, w), [w, 2w) … with a score of 1 in the top bin, in file order.

    `bin_width` must divide 1 evenly (0.1, 0.2, 0.25, 0.5 …).
    """
    count = round(1 / bin_width) if 0 < bin_width <= 1 else 0
    if count == 0 or not math.isclose(count * bin_width, 1):
        raise ValueError(f"bin_width must divide 1 evenly, got {bin_width}")
    bins: list[list[ZooModel]] = [[] for _ in range(count)]
    for model in models:
        if not 0 <= model.score_value <= 1:
            raise ValueError(f"{model.zoo_id}: score {model.score} is outside [0, 1]")
        bins[min(int(model.score_value / bin_width + _BIN_EDGE), count - 1)].append(model)
    return bins


def choose(models: list[ZooModel], bin_width: float = 0.1, per_bin: int | None = 10,
           seed: int = 0) -> list[ZooModel]:
    """Up to `per_bin` models from each score bin, at random (numpy's generator with `seed`), best score first.

    A bin with fewer gives all of them; `per_bin` None gives every model. The same models, settings and seed
    always give the same set. Ties in score are ordered by Zoo ID.
    """
    if per_bin is None:
        score_bins(models, bin_width)  # the same checks
        return best_first(models)
    if per_bin < 1:
        raise ValueError(f"per_bin must be at least 1, got {per_bin}")
    rng = np.random.default_rng(seed)
    chosen = []
    for members in score_bins(models, bin_width):
        if len(members) <= per_bin:
            chosen.extend(members)
        else:
            chosen.extend(members[i] for i in sorted(rng.choice(len(members), per_bin, replace=False)))
    return best_first(chosen)


def best_first(models: list[ZooModel]) -> list[ZooModel]:
    """The models sorted by score, best first; ties by Zoo ID."""
    return sorted(models, key=lambda m: (-m.score_value, m.zoo_id))


def pass_analytics(source: str | Path, targets: Iterable[str] | None = None, top: int | None = 1,
                   config=None) -> tuple[list[dict], list[dict]]:
    """The pass each target's best models describe, by analytics alone: every model's moca model and its
    tidal predictors (`encounter_analysis.to_moca_model`, `encounter_analysis.predictors`). No particles run.

    Args:
        source: the folder holding the trimmed `<target>.txt` files (`<data>/source`).
        targets: the targets to do. None: every one of `TARGETS` with a file in `source`.
        top: how many of each target's models, best score first (`best_first`). None: all the scored ones.
        config: the `SimulatorConfig` the orbits are traced with. None: the simulator's defaults. The pass a
            model describes depends on these settings, so say which were used beside any result.

    Returns:
        (rows, skipped).
        rows: one dict per disk, two per model, in target, rank, disk order:
            "target", "zoo_id", "score", "rank" (1 is the target's best model), "disk" (1 or 2),
            "gzm_time": the time from the moca to the moment the model describes,
            the moca model's ten numbers (`encounter_analysis.MOCA_NAMES`) and "radial_speed",
            the orbit's predictors (`encounter_analysis.ORBIT_PREDICTORS`), the same on both rows,
            that disk's predictors (`encounter_analysis.DISK_PREDICTORS`).
        skipped: one dict per model that has no moca or whose predictors can't be measured:
            "target", "zoo_id", "score", "rank", "reason".

    Raises:
        ValueError: `top` below 1, or a target with no file in `source`.
    """
    from . import encounter_analysis as ea  # here, so the rest of gzm needs no simulator
    from .simr.simulation import SimulatorConfig

    if top is not None and top < 1:
        raise ValueError(f"top must be at least 1, got {top}")
    source = Path(source)
    config = SimulatorConfig() if config is None else config
    if targets is None:
        targets = [target for target in TARGETS if (source / f"{target}.txt").exists()]
    rows, skipped = [], []
    for target in targets:
        path = source / f"{target}.txt"
        if not path.exists():
            raise ValueError(f"no model file for target {target}: {path}")
        for rank, model in enumerate(best_first(read_target(path))[:top], start=1):
            label = {"target": target, "zoo_id": model.zoo_id, "score": model.score_value, "rank": rank}
            try:
                moca, _, t_moca = ea.to_moca_model(np.array(model.parameters, dtype=np.float64), config)
                found = ea.predictors(moca, config)
            except ValueError as error:
                skipped.append({**label, "reason": str(error).splitlines()[0]})
                continue
            values = ea.moca_values(moca)
            for disk in (1, 2):
                rows.append({**label, "disk": disk, "gzm_time": -t_moca, **values, **found["orbit"],
                             **found[f"disk{disk}"]})
    return rows, skipped


def simr_config(particles: int | None = 100_000) -> dict:
    """The `simr` config for Galaxy Zoo: Mergers models, with Wallin's settings, as the models were made.

    `particles` per galaxy, saving the particles, the unperturbed disks and the timing; or None for orbits
    only (`sim.orbit`, no particles). `lnl` 0.001 and heat 0 as in the Java the project ran; Wallin's
    normalization, heat and start time; seed 0.
    """
    simulator = {"lnl": 0.001, "heat1": 0.0, "heat2": 0.0,
                 "normalization": "wallin", "heat_mode": "wallin", "start": "wallin", "seed": 0}
    if particles is None:
        return {"run": {"save": list(ORBIT_SAVE)}, "simulator": simulator}
    if particles < 1:
        raise ValueError(f"particles must be at least 1, got {particles}")
    return {"run": {"save": list(SAVE)}, "simulator": {"n1": particles, "n2": particles, **simulator}}


def particles_label(particles: int | None) -> str:
    """A particle count as a run name's part: 1000 → `1k`, 100000 → `100k`, 1000000 → `1m`, 1500 → `1500`;
    None → `orbits`."""
    if particles is None:
        return "orbits"
    if particles % 1_000_000 == 0:
        return f"{particles // 1_000_000}m"
    if particles % 1000 == 0:
        return f"{particles // 1000}k"
    return str(particles)


def run_name(per_bin: int | None = 10, bin_width: float = 0.1, seed: int = 0,
             particles: int | None = 100_000) -> str:
    """A run folder's name, from its choices: `bins10_per10_seed0_100k`, or `all_…` when `per_bin` is None
    (every scored model; the bins and seed don't apply). No dots: the bins are counted, not their width."""
    models = "all" if per_bin is None else f"bins{round(1 / bin_width)}_per{per_bin}_seed{seed}"
    return f"{models}_{particles_label(particles)}"


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_models(models: list[ZooModel], folder: str | Path, table: str, source: str) -> None:
    """Write `models.txt` and its table (`table`, e.g. `scores.csv`) into `folder`, in the models' order.

    The table is `zoo_id,score,wins,comparisons` after two `#` lines: `models.txt`'s SHA-256, and `source`.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    models_text = "".join(",".join(m.parameters) + "\n" for m in models)
    (folder / "models.txt").write_text(models_text, encoding="utf-8", newline="\n")

    rows = io.StringIO(newline="")
    writer = csv.writer(rows, lineterminator="\n")
    writer.writerow(["zoo_id", "score", "wins", "comparisons"])
    writer.writerows([m.zoo_id, m.score, m.wins, m.comparisons] for m in models)
    digest = hashlib.sha256(models_text.encode("utf-8")).hexdigest()
    header = f"# models.txt sha256: {digest}\n# source: {source}\n"
    (folder / table).write_text(header + rows.getvalue(), encoding="utf-8", newline="\n")


def write_target(target: str, data: str | Path) -> Path:
    """Write a target's folder (`models.txt`, `scores.csv`) from `data/source/<target>.txt`. Returns the folder.

    Every scored model, best first; unscored models stay only in `source/`.
    """
    data = Path(data)
    path = data / SOURCE / f"{target}.txt"
    folder = data / target_folder(target)
    write_models(best_first(read_target(path)), folder, "scores.csv",
                 f"{SOURCE}/{path.name} sha256 {sha256_file(path)}")
    return folder


def write_selection(models: list[ZooModel], folder: str | Path, config: dict, source: str,
                    force: bool = False) -> None:
    """Write `models.txt`, `selection.csv` and `config.json` into `folder` (see the module doc).

    `source` is the second `#` line's text (what the set was chosen from). Raises FileExistsError when any of
    the three files exists, unless `force`.
    """
    folder = Path(folder)
    existing = [name for name in FILES if (folder / name).exists()]
    if existing and not force:
        raise FileExistsError(f"{folder} already has {', '.join(existing)} (use --force to replace them)")
    write_models(models, folder, "selection.csv", source)
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")


def read_selection(folder: str | Path, table: str = "selection.csv") -> list[dict]:
    """A folder's table rows (`zoo_id`, `score`, `wins`, `comparisons`), after checking `models.txt`.

    `table` is `selection.csv` (a run folder) or `scores.csv` (a target's folder). Raises ValueError when
    `models.txt` isn't the file the table was written with.
    """
    folder = Path(folder)
    lines = (folder / table).read_text(encoding="utf-8").splitlines()
    expected = lines[0].removeprefix("# models.txt sha256: ").strip()
    if sha256_file(folder / "models.txt") != expected:
        raise ValueError(f"{folder / 'models.txt'} changed since {table} was written")
    rows = list(csv.DictReader(line for line in lines if not line.startswith("#")))
    for row in rows:
        row["score"] = float(row["score"])
        row["wins"], row["comparisons"] = int(row["wins"]), int(row["comparisons"])
    return rows


def read_target_folder(folder: str | Path) -> list[ZooModel]:
    """A target folder's models (`models.txt` + `scores.csv`, checked against each other), in their order.

    Scores and parameters keep the files' text, so a run folder repeats them exactly.
    """
    folder = Path(folder)
    rows = read_selection(folder, "scores.csv")  # checks the hash
    lines = (folder / "models.txt").read_text(encoding="utf-8").splitlines()
    table = [line for line in (folder / "scores.csv").read_text(encoding="utf-8").splitlines()
             if not line.startswith("#")]
    texts = list(csv.DictReader(table))
    if not len(rows) == len(lines) == len(texts):
        raise ValueError(f"{folder}: models.txt has {len(lines)} lines, scores.csv {len(rows)} rows")
    return [ZooModel(text["zoo_id"], text["score"], row["wins"], row["comparisons"], tuple(line.split(",")))
            for text, row, line in zip(texts, rows, lines)]


def select(targets: Iterable[str], data: str | Path, bin_width: float = 0.1, per_bin: int | None = 10,
           seed: int = 0, particles: int | None = 100_000, force: bool = False) -> dict[str, dict]:
    """Choose each target's set from its folder and write a run folder inside it (`run_name`).

    `per_bin` None takes every scored model; `particles` None simulates orbits only. Returns
    `{target: {"folder", "chosen", "scored", "per_bin"}}` (`folder` relative to `data`), or `{"error": ...}`
    for a target that failed (logged; the others go on).
    """
    data = Path(data)
    config = simr_config(particles)
    name = run_name(per_bin, bin_width, seed, particles)
    chosen_from = "all" if per_bin is None else f"bin_width {bin_width}, per_bin {per_bin}, seed {seed}"
    results: dict[str, dict] = {}
    for target in targets:
        try:
            folder = data / target_folder(target)
            models = read_target_folder(folder)
            chosen = choose(models, bin_width, per_bin, seed)
            note = (f"{folder.name}/scores.csv, models.txt sha256 {sha256_file(folder / 'models.txt')}; "
                    f"{chosen_from}")
            write_selection(chosen, folder / name, config, note, force)
        except Exception as error:  # one target's failure doesn't stop the others
            logger.exception("%s: failed", target)
            results[target] = {"error": f"{type(error).__name__}: {error}"}
            continue
        counts = [len(b) for b in score_bins(chosen, bin_width)]
        results[target] = {"folder": f"{folder.name}/{name}", "chosen": len(chosen), "scored": len(models),
                           "per_bin": counts}
        logger.info("%s/%s: chose %d of %d scored models; per bin %s", folder.name, name, len(chosen),
                    len(models), counts)
    return results


# ---------------------------------------------------------------------------------------------------------
# command line

def _per_bin(text: str) -> int | None:
    """`--per-bin`: a count, or `all` (None)."""
    if text == "all":
        return None
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a whole number or 'all', got {text!r}") from None


def main(argv: list[str] | None = None) -> int:
    """Run the command line (`sys.argv` by default). Returns the exit code."""
    parser = argparse.ArgumentParser(prog="python -m galactic_tidal_constraints.gzm", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("download", help="download the model files and trim them at #rejected")
    get.add_argument("--force", action="store_true", help="download again even if the .gz is already there")

    pick = commands.add_parser("select", help="write a run folder per target: which models, how to simulate")
    pick.add_argument("--per-bin", type=_per_bin, default=10,
                      help="models per score bin, or 'all' for every scored model (default 10)")
    pick.add_argument("--bin-width", type=float, default=0.1, help="score bin width (default 0.1)")
    pick.add_argument("--seed", type=int, default=0, help="seed for choosing models (default 0)")
    how = pick.add_mutually_exclusive_group()
    how.add_argument("--particles", type=int, default=100_000, help="particles per galaxy (default 100000)")
    how.add_argument("--orbits", action="store_true", help="orbits only, no particles")
    pick.add_argument("--force", action="store_true", help="replace a run folder's request files")
    for command in (get, pick):
        command.add_argument("--data", type=Path, required=True,
                             help="the data folder: source/ and one folder per target (e.g. ../data/gzm)")
        command.add_argument("--targets", nargs="+", default=list(TARGETS), metavar="T",
                             help="targets (default: all 62)")
        command.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    unknown = [t for t in args.targets if t not in TARGETS]
    if unknown:
        parser.error(f"unknown targets: {', '.join(unknown)}")
    if args.command == "download":
        results = download(args.targets, args.data, args.force)
        scored = sum(entry.get("scored", 0) for entry in results.values())
        summary = f"{scored} scored models kept"
    else:
        results = select(args.targets, args.data, args.bin_width, args.per_bin, args.seed,
                         None if args.orbits else args.particles, args.force)
        summary = f"{sum(entry.get('chosen', 0) for entry in results.values())} models chosen"
    failed = [t for t, entry in results.items() if "error" in entry]
    logger.info("done: %d targets, %d failed, %s", len(results), len(failed), summary)
    if failed:
        logger.error("failed: %s", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
