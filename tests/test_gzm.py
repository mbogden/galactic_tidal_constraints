"""Tests for the Galaxy Zoo: Mergers module (no network: a fake fetcher stands in for the website)."""

import gzip
import json

import pytest

np = pytest.importorskip("numpy")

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

    source = tmp_path / "source"
    entry = results["587722984435351614"]
    assert fetcher.calls == [gzm.model_url("587722984435351614")]
    assert gzip.decompress((source / "587722984435351614_combined.txt.gz").read_bytes()).decode() == FILE_TEXT
    txt = (source / "587722984435351614.txt").read_bytes().decode()
    assert txt == "".join(FILE_TEXT.splitlines(keepends=True)[:3])
    assert (entry["models_total"], entry["models_kept"], entry["scored"], entry["unscored"]) == (5, 3, 2, 1)
    assert entry["downloaded"] is not None
    assert json.loads((source / "manifest.json").read_text()) == results


def test_download_writes_the_target_folder(tmp_path):
    gzm.download(["587722984435351614", "hst_Arp_273"], tmp_path, fetcher=fake_fetcher())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["hst_Arp_273", "sdss_587722984435351614", "source"]

    folder = tmp_path / "sdss_587722984435351614"
    assert sorted(p.name for p in folder.iterdir()) == ["models.txt", "scores.csv"]
    rows = gzm.read_selection(folder, "scores.csv")
    assert [r["zoo_id"] for r in rows] == ["aaa_0001", "bbb_0002"]  # scored only, best first
    assert (folder / "models.txt").read_text() == (",".join(["1.0"] * 14) + "\n") * 2
    lines = (folder / "scores.csv").read_text().splitlines()
    source_txt = tmp_path / "source" / "587722984435351614.txt"
    assert lines[1] == f"# source: source/587722984435351614.txt sha256 {gzm.sha256_file(source_txt)}"


def test_target_folder_names():
    assert gzm.target_folder("587722984435351614") == "sdss_587722984435351614"
    assert gzm.target_folder("hst_Arp_273") == "hst_Arp_273"
    assert len({gzm.target_folder(t) for t in gzm.TARGETS}) == 62


def test_download_reuses_an_existing_file_and_keeps_its_date(tmp_path):
    gzm.download(["hst_Arp_273"], tmp_path, fetcher=fake_fetcher())
    manifest = tmp_path / "source" / "manifest.json"
    first = json.loads(manifest.read_text())["hst_Arp_273"]["downloaded"]
    (tmp_path / "hst_Arp_273" / "scores.csv").unlink()

    fetcher = fake_fetcher()
    results = gzm.download(["hst_Arp_273"], tmp_path, fetcher=fetcher)
    assert fetcher.calls == []
    assert results["hst_Arp_273"]["downloaded"] == first
    assert (tmp_path / "hst_Arp_273" / "scores.csv").exists()  # the target folder is rewritten from source/

    gzm.download(["hst_Arp_273"], tmp_path, force=True, fetcher=fetcher)
    assert len(fetcher.calls) == 1


def test_a_non_gzip_download_fails_that_target_only(tmp_path):
    def fetcher(url: str) -> bytes:
        if "hst_Arp_273" in url:
            return b"<html>302 Found</html>"
        return gzip.compress(FILE_TEXT.encode())

    results = gzm.download(["hst_Arp_273", "hst_Arp_148"], tmp_path, fetcher=fetcher)
    assert "error" in results["hst_Arp_273"]
    assert not (tmp_path / "source" / "hst_Arp_273_combined.txt.gz").exists()
    assert not (tmp_path / "hst_Arp_273").exists()
    assert results["hst_Arp_148"]["scored"] == 2
    assert list(json.loads((tmp_path / "source" / "manifest.json").read_text())) == ["hst_Arp_148"]


@pytest.mark.parametrize("command", ["download", "select"])
def test_command_line_rejects_unknown_targets(tmp_path, command):
    with pytest.raises(SystemExit):
        gzm.main([command, "--data", str(tmp_path), "--targets", "not_a_target"])


# ---------------------------------------------------------------------------------------------------------
# select

PARAMS = [f"{v}" for v in range(1, 15)]  # 14 distinct values, so a model's line is recognizable


def model_line(zoo_id, score=None, wins=1, comparisons=2, first=1.0):
    head = zoo_id if score is None else f"{zoo_id},{score},{wins},{comparisons}"
    values = [str(first), *PARAMS[1:], *(["0.5"] * 20)]  # 34 values, as in the real files
    return head + "\t" + ",".join(values)


def zoo(zoo_id, score, first="1"):
    return gzm.ZooModel(zoo_id, str(score), 1, 2, (first, *PARAMS[1:]))


def write_source(folder, lines, target="587722984435351614"):
    (folder / f"{target}.txt").write_text("".join(line + "\n" for line in lines))
    return folder / f"{target}.txt"


def test_read_target_keeps_scored_models_and_their_text(tmp_path):
    path = write_source(tmp_path, [model_line("a_1", "0.9459459459459459", 35, 37, first=-9.93853),
                                   model_line("b_2")])
    [model] = gzm.read_target(path)
    assert (model.zoo_id, model.score, model.wins, model.comparisons) == ("a_1", "0.9459459459459459", 35, 37)
    assert model.parameters == ("-9.93853", *PARAMS[1:])


@pytest.mark.parametrize("line, message", [
    ("a_1,0.5,1,2", "values"),                          # no tab
    ("a_1,0.5,1\t" + ",".join(["1"] * 34), "fields"),   # three fields before the tab
    ("a_1,0.5,1,2\t" + ",".join(["1"] * 13), "13 values"),
    ("a_1,high,1,2\t" + ",".join(["1"] * 34), "line 2"),
])
def test_read_target_names_a_bad_line(tmp_path, line, message):
    path = write_source(tmp_path, [model_line("ok_1", 0.5), line])
    with pytest.raises(ValueError, match=message):
        gzm.read_target(path)
    with pytest.raises(ValueError, match="line 2"):
        gzm.read_target(path)


def test_score_bins_edges():
    models = [zoo("a", 0.0), zoo("b", 0.0999), zoo("c", 0.1), zoo("d", 0.3), zoo("e", 0.95), zoo("f", 1.0)]
    bins = gzm.score_bins(models, 0.1)
    assert len(bins) == 10
    assert [[m.zoo_id for m in b] for b in bins] == [["a", "b"], ["c"], [], ["d"], [], [], [], [], [], ["e", "f"]]
    assert len(gzm.score_bins(models, 0.25)) == 4


@pytest.mark.parametrize("width", [0.3, 0, 1.5])
def test_score_bins_needs_a_width_that_divides_one(width):
    with pytest.raises(ValueError, match="bin_width"):
        gzm.score_bins([zoo("a", 0.5)], width)


def test_choose_caps_each_bin_and_sorts_best_first():
    models = [zoo(f"low_{i:02}", 0.05) for i in range(30)] + [zoo("mid", 0.55), zoo("top", 0.91), zoo("top2", 0.97)]
    chosen = gzm.choose(models, 0.1, per_bin=10, seed=0)
    assert [m.zoo_id for m in chosen[:3]] == ["top2", "top", "mid"]
    assert len(chosen) == 13
    assert [len(b) for b in gzm.score_bins(chosen)] == [10, 0, 0, 0, 0, 1, 0, 0, 0, 2]
    assert len({m.zoo_id for m in chosen}) == 13


def test_choose_is_repeatable_and_the_seed_matters():
    models = [zoo(f"m_{i:03}", i / 200) for i in range(200)]
    first = gzm.choose(models, seed=0)
    assert first == gzm.choose(models, seed=0)
    assert first != gzm.choose(models, seed=1)
    assert [m.score_value for m in first] == sorted((m.score_value for m in first), reverse=True)


def test_simr_config_passes_simrs_checks():
    pytest.importorskip("jspam")
    from galactic_tidal_constraints.simr import simr

    returned, saved, simulators, *_ = simr._read_request(gzm.simr_config(4000))
    assert saved == gzm.SAVE
    [config] = simulators
    assert (config.n1, config.n2, config.lnl, config.heat1, config.heat2) == (4000, 4000, 0.001, 0.0, 0.0)
    assert (config.normalization, config.heat_mode, config.start, config.seed) == ("wallin", "wallin", "wallin", 0)


T = "587722984435351614"


def make_data(tmp_path, lines):
    """A data folder with one target: its source/ file and its target folder, as download writes them."""
    (tmp_path / "source").mkdir()
    write_source(tmp_path / "source", lines)
    return gzm.write_target(T, tmp_path)


def test_choose_all_gives_every_model_best_first():
    models = [zoo("b", 0.2), zoo("a", 0.9), zoo("c", 0.2)]
    assert [m.zoo_id for m in gzm.choose(models, per_bin=None)] == ["a", "b", "c"]


@pytest.mark.parametrize("particles, label", [(1000, "1k"), (100_000, "100k"), (1_000_000, "1m"),
                                              (1500, "1500"), (None, "orbits")])
def test_particles_label(particles, label):
    assert gzm.particles_label(particles) == label


def test_run_names():
    assert gzm.run_name() == "bins10_per10_seed0_100k"
    assert gzm.run_name(5, 0.2, 3, 4000) == "bins5_per5_seed3_4k"
    assert gzm.run_name(None, particles=1000) == "all_1k"
    assert gzm.run_name(None, seed=7, particles=None) == "all_orbits"  # the seed doesn't apply to all
    assert "." not in gzm.run_name(10, 0.25, 0, 1500)


def test_orbit_config_passes_simrs_checks():
    pytest.importorskip("jspam")
    from galactic_tidal_constraints.simr import simr

    _, saved, simulators, *_ = simr._read_request(gzm.simr_config(None))
    assert saved == ["sim.orbit"]
    assert (simulators[0].lnl, simulators[0].start) == (0.001, "wallin")


def test_read_target_folder_keeps_the_text_and_checks_the_files(tmp_path):
    folder = make_data(tmp_path, [model_line("lo", "0.10", first=-1.5), model_line("hi", "0.90", first=-2.5)])
    models = gzm.read_target_folder(folder)
    assert [(m.zoo_id, m.score, m.parameters[0]) for m in models] == [("hi", "0.90", "-2.5"), ("lo", "0.10", "-1.5")]

    (folder / "models.txt").write_text((folder / "models.txt").read_text() + ",".join(PARAMS) + "\n")
    with pytest.raises(ValueError, match="changed"):
        gzm.read_target_folder(folder)


def test_select_writes_a_run_folder_inside_the_target(tmp_path):
    folder = make_data(tmp_path, [model_line("lo", 0.1, first=-1.5), model_line("un"),
                                  model_line("hi", 0.9, first=-2.5)])
    results = gzm.select([T], tmp_path, particles=4000)
    assert results[T]["folder"] == "sdss_587722984435351614/bins10_per10_seed0_4k"
    assert results[T]["chosen"] == 2

    run = folder / "bins10_per10_seed0_4k"
    assert sorted(p.name for p in run.iterdir()) == sorted(gzm.FILES)
    assert (run / "models.txt").read_text().splitlines()[0] == ",".join(["-2.5", *PARAMS[1:]])  # best first
    lines = (run / "selection.csv").read_text().splitlines()
    assert lines[0] == f"# models.txt sha256: {gzm.sha256_file(run / 'models.txt')}"
    assert lines[1] == (f"# source: sdss_587722984435351614/scores.csv, models.txt sha256 "
                        f"{gzm.sha256_file(folder / 'models.txt')}; bin_width 0.1, per_bin 10, seed 0")
    assert lines[2:] == ["zoo_id,score,wins,comparisons", "hi,0.9,1,2", "lo,0.1,1,2"]
    assert json.loads((run / "config.json").read_text()) == gzm.simr_config(4000)
    assert [r["zoo_id"] for r in gzm.read_selection(run)] == ["hi", "lo"]


def test_select_all_orbits(tmp_path):
    folder = make_data(tmp_path, [model_line(f"m_{i}", i / 10, first=-i) for i in range(1, 6)])
    results = gzm.select([T], tmp_path, per_bin=None, particles=None)
    run = folder / "all_orbits"
    assert results[T]["chosen"] == 5
    assert (run / "models.txt").read_text() == (folder / "models.txt").read_text()  # every model, same order
    assert (run / "selection.csv").read_text().splitlines()[1].endswith("; all")
    assert json.loads((run / "config.json").read_text()) == gzm.simr_config(None)


def test_select_command_line(tmp_path):
    folder = make_data(tmp_path, [model_line("a", 0.5)])
    assert gzm.main(["select", "--data", str(tmp_path), "--targets", T, "--per-bin", "all", "--orbits"]) == 0
    assert (folder / "all_orbits" / "config.json").exists()
    assert gzm.main(["select", "--data", str(tmp_path), "--targets", T, "--particles", "1000"]) == 0
    assert (folder / "bins10_per10_seed0_1k" / "config.json").exists()
    for bad in (["--per-bin", "some"], ["--particles", "1000", "--orbits"]):
        with pytest.raises(SystemExit):
            gzm.main(["select", "--data", str(tmp_path), "--targets", T, *bad])


def test_select_fails_a_target_without_a_folder(tmp_path):
    make_data(tmp_path, [model_line("a", 0.5)])
    results = gzm.select([T, "hst_Arp_273"], tmp_path)
    assert "chosen" in results[T] and "error" in results["hst_Arp_273"]


def test_models_txt_reads_in_simr(tmp_path):
    pytest.importorskip("jspam")
    from galactic_tidal_constraints.simr import simr

    gzm.write_selection([zoo("a", 0.5)], tmp_path, gzm.simr_config(), "test")
    assert simr.read_models(tmp_path / "models.txt").shape == (1, 14)


def test_read_selection_catches_a_changed_models_file(tmp_path):
    gzm.write_selection([zoo("a", 0.5, "-1"), zoo("b", 0.4, "-2")], tmp_path, gzm.simr_config(), "test")
    lines = (tmp_path / "models.txt").read_text().splitlines()
    (tmp_path / "models.txt").write_text("\n".join(reversed(lines)) + "\n")
    with pytest.raises(ValueError, match="changed"):
        gzm.read_selection(tmp_path)


def test_select_wont_overwrite_without_force(tmp_path):
    make_data(tmp_path, [model_line("a", 0.5)])
    gzm.select([T], tmp_path)
    assert "FileExistsError" in gzm.select([T], tmp_path)[T]["error"]
    assert "chosen" in gzm.select([T], tmp_path, force=True)[T]


# --- pass_analytics ----------------------------------------------------------------------------------

# A bound pair with a pass near t = -2.9 (the simulator tests' model), and a pair still on its first approach
WITH_PASS = "-9.93853,-4.5805,15.43348,-1.54025,-2.97899,4.69234,34.41671,29.49607,2.97913,4.2501,301.0,35.5,310.80745,321.98757"
NO_PASS = "6.0,0.0,0.0,-1.0,0.0,0.0,0.01,0.01,0.5,0.5,0.0,0.0,0.0,0.0"


def analytics_source(tmp_path):
    lines = [f"low_0001,0.2,1,5\t{WITH_PASS}", f"best_0002,0.9,9,10\t{WITH_PASS}",
             f"mid_0003,0.5,5,10\t{NO_PASS}", f"unscored_0004\t{WITH_PASS}"]
    (tmp_path / "hst_Arp_273.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "hst_Arp_148.txt").write_text(f"only_0001,0.7,7,10\t{WITH_PASS}\n", encoding="utf-8")
    return tmp_path


def test_pass_analytics_gives_two_rows_per_model_best_first(tmp_path):
    pytest.importorskip("jspam")
    from galactic_tidal_constraints import encounter_analysis as ea
    source = analytics_source(tmp_path)
    rows, skipped = gzm.pass_analytics(source, ["hst_Arp_273"], top=1)
    assert skipped == [] and [(row["zoo_id"], row["rank"], row["disk"]) for row in rows] == [("best_0002", 1, 1), ("best_0002", 1, 2)]
    first = rows[0]
    assert first["target"] == "hst_Arp_273" and first["score"] == 0.9
    for name in (*ea.MOCA_NAMES, "radial_speed", *ea.ORBIT_PREDICTORS, *ea.DISK_PREDICTORS, "gzm_time"):
        assert isinstance(first[name], float), name
    # The same numbers as doing it by hand
    model = np.array(WITH_PASS.split(","), dtype=float)
    moca, _, t_moca = ea.to_moca_model(model)
    assert first["gzm_time"] == -t_moca and first["gzm_time"] == pytest.approx(2.914, abs=2e-3)
    assert first["S"] == ea.predictors(moca)["disk1"]["S"] and rows[1]["S"] == ea.predictors(moca)["disk2"]["S"]
    assert first["moca_distance"] == rows[1]["moca_distance"] and first["rout1"] == pytest.approx(2.97913)


def test_pass_analytics_lists_models_without_a_pass(tmp_path):
    pytest.importorskip("jspam")
    source = analytics_source(tmp_path)
    rows, skipped = gzm.pass_analytics(source, top=None)  # every target with a file, every scored model
    assert [row["target"] for row in rows[::2]] == ["hst_Arp_148", "hst_Arp_273", "hst_Arp_273"]  # TARGETS' order
    assert [(row["zoo_id"], row["rank"]) for row in rows[2::2]] == [("best_0002", 1), ("low_0001", 3)]
    assert [(s["zoo_id"], s["rank"]) for s in skipped] == [("mid_0003", 2)] and "no moca" in skipped[0]["reason"]
    assert len(gzm.pass_analytics(source, ["hst_Arp_273"], top=2)[0]) == 2  # the top 2: one has no pass


def test_pass_analytics_follows_the_config_and_refuses_bad_requests(tmp_path):
    pytest.importorskip("jspam")
    from galactic_tidal_constraints.simr.simulation import SimulatorConfig
    source = analytics_source(tmp_path)
    plain = gzm.pass_analytics(source, ["hst_Arp_148"])[0][0]
    falls = gzm.pass_analytics(source, ["hst_Arp_148"], config=SimulatorConfig(far_force="inverse_square"))[0][0]
    assert plain["moca_distance"] != falls["moca_distance"]  # this pair goes past r = 10, where the two differ
    with pytest.raises(ValueError, match="at least 1"):
        gzm.pass_analytics(source, top=0)
    with pytest.raises(ValueError, match="no model file"):
        gzm.pass_analytics(source, ["hst_Arp_244"])
