"""Galaxy Zoo: Mergers models: download them from the project's website.

    python -m galactic_tidal_constraints.gzm download --out DIR [--targets T ...] [--force] [--log-level INFO]

The 62 targets' model files come from https://data.galaxyzoo.org/mergers.html (Holincheck et al. 2016,
MNRAS 459, 720, doi:10.1093/mnras/stw649). Each file lists a target's models, the scored ones first, then a
`#rejected` line and the models volunteers rejected in the first round (no scores). For each target,
`download` keeps:

- `<target>_combined.txt.gz`: the file as downloaded, untouched.
- `<target>.txt`: its model lines above `#rejected` (blank lines dropped). Each line is
  `<model id>,<score>,<wins>,<comparisons>`, a tab and the model's 34 SPAM values; a model never shown to
  volunteers has only its ID before the tab.
- an entry in `manifest.json`: where and when it was downloaded, its size and checksum, and its line counts.

Exit codes: 0 when every target was done, 1 when any failed (the others are still kept).
"""

import argparse
import gzip
import hashlib
import json
import logging
import sys
import urllib.request
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

URL = "https://data.galaxyzoo.org/galaxy-zoo-mergers/parameter_files/{target}_combined.txt.gz"
REJECTED_MARKER = "#rejected"
MANIFEST = "manifest.json"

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


def download(targets: Iterable[str], out: Path, force: bool = False,
             fetcher: Callable[[str], bytes] = fetch) -> dict[str, dict]:
    """Download each target into `out` and update `out/manifest.json`. Returns the entries, failures included.

    A failed target is logged and recorded as `{"error": ...}`, and the rest go on. An entry that reused a file
    keeps the `downloaded` date the manifest already had.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    results: dict[str, dict] = {}
    for target in targets:
        try:
            entry = download_target(target, out, force, fetcher)
        except Exception as error:  # one target's failure doesn't stop the others
            logger.exception("%s: failed", target)
            results[target] = {"error": f"{type(error).__name__}: {error}"}
            continue
        if entry["downloaded"] is None:
            entry["downloaded"] = manifest.get(target, {}).get("downloaded")
        manifest[target] = results[target] = entry
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    """Run the command line (`sys.argv` by default). Returns the exit code."""
    parser = argparse.ArgumentParser(prog="python -m galactic_tidal_constraints.gzm", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("download", help="download the model files and trim them at #rejected")
    get.add_argument("--out", type=Path, required=True, help="folder to write into (e.g. ../data/gzm/source)")
    get.add_argument("--targets", nargs="+", default=list(TARGETS), metavar="T",
                     help="targets to download (default: all 62)")
    get.add_argument("--force", action="store_true", help="download again even if the .gz is already there")
    get.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    unknown = [t for t in args.targets if t not in TARGETS]
    if unknown:
        parser.error(f"unknown targets: {', '.join(unknown)}")
    results = download(args.targets, args.out, args.force)
    failed = [t for t, entry in results.items() if "error" in entry]
    scored = sum(entry.get("scored", 0) for entry in results.values())
    logger.info("done: %d targets, %d failed, %d scored models kept", len(results), len(failed), scored)
    if failed:
        logger.error("failed: %s", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
