"""Tests for the Galaxy Zoo: Mergers download (no network: a fake fetcher stands in for the website)."""

import gzip
import json

import pytest

from galactic_tidal_constraints import gzm

MODEL = "\t" + ",".join(["1.0"] * 34)
FILE_TEXT = (
    "aaa_0001,0.9,9,10" + MODEL + "\n"
    "bbb_0002,0.1,1,10" + MODEL + "\n"
    "ccc_0003" + MODEL + "\n"
    "\n"
    "#rejected\n"
    "ddd_0004" + MODEL + "\n"
    "eee_0005" + MODEL + "\n"
)


def fake_fetcher(text: str = FILE_TEXT):
    calls = []

    def fetcher(url: str) -> bytes:
        calls.append(url)
        return gzip.compress(text.encode())

    fetcher.calls = calls
    return fetcher


def test_targets_are_the_62():
    assert len(gzm.TARGETS) == 62 == len(set(gzm.TARGETS))
    assert gzm.model_url("hst_Arp_273").endswith("/parameter_files/hst_Arp_273_combined.txt.gz")


def test_is_scored():
    assert gzm.is_scored("aaa_0001,0.9,9,10" + MODEL)
    assert not gzm.is_scored("ccc_0003" + MODEL)


def test_split_rejected_keeps_model_lines_above_the_marker():
    kept, total = gzm.split_rejected(FILE_TEXT)
    assert [line.split(",")[0].split("\t")[0] for line in kept] == ["aaa_0001", "bbb_0002", "ccc_0003"]
    assert total == 5


def test_split_rejected_without_a_marker_keeps_everything():
    kept, total = gzm.split_rejected("x_1,0.5,1,2" + MODEL + "\n")
    assert len(kept) == total == 1


def test_download_writes_the_files_and_manifest(tmp_path):
    fetcher = fake_fetcher()
    results = gzm.download(["587722984435351614"], tmp_path, fetcher=fetcher)

    entry = results["587722984435351614"]
    assert fetcher.calls == [gzm.model_url("587722984435351614")]
    assert gzip.decompress((tmp_path / "587722984435351614_combined.txt.gz").read_bytes()).decode() == FILE_TEXT
    txt = (tmp_path / "587722984435351614.txt").read_bytes().decode()
    assert txt == "".join(FILE_TEXT.splitlines(keepends=True)[:3])
    assert (entry["models_total"], entry["models_kept"], entry["scored"], entry["unscored"]) == (5, 3, 2, 1)
    assert entry["downloaded"] is not None
    assert json.loads((tmp_path / "manifest.json").read_text()) == results


def test_download_reuses_an_existing_file_and_keeps_its_date(tmp_path):
    gzm.download(["hst_Arp_273"], tmp_path, fetcher=fake_fetcher())
    first = json.loads((tmp_path / "manifest.json").read_text())["hst_Arp_273"]["downloaded"]

    fetcher = fake_fetcher()
    results = gzm.download(["hst_Arp_273"], tmp_path, fetcher=fetcher)
    assert fetcher.calls == []
    assert results["hst_Arp_273"]["downloaded"] == first

    gzm.download(["hst_Arp_273"], tmp_path, force=True, fetcher=fetcher)
    assert len(fetcher.calls) == 1


def test_a_non_gzip_download_fails_that_target_only(tmp_path):
    def fetcher(url: str) -> bytes:
        if "hst_Arp_273" in url:
            return b"<html>302 Found</html>"
        return gzip.compress(FILE_TEXT.encode())

    results = gzm.download(["hst_Arp_273", "hst_Arp_148"], tmp_path, fetcher=fetcher)
    assert "error" in results["hst_Arp_273"]
    assert not (tmp_path / "hst_Arp_273_combined.txt.gz").exists()
    assert results["hst_Arp_148"]["scored"] == 2
    assert list(json.loads((tmp_path / "manifest.json").read_text())) == ["hst_Arp_148"]


def test_command_line_rejects_unknown_targets(tmp_path):
    with pytest.raises(SystemExit):
        gzm.main(["download", "--out", str(tmp_path), "--targets", "not_a_target"])
