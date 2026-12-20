"""The whole pipeline: stream, filter, stop at the quota, write the PGN and the manifest."""

import hashlib
import json
import os
import random
from pathlib import Path

import pytest
import yaml
import zstandard
from conftest import dump_bytes, make_game

from chess_engine.data.filters import REASONS, Filters
from chess_engine.data.lichess import FetchConfig, Progress, fetch_games
from chess_engine.data.rawgames import TruncatedDumpError
from chess_engine.data.source import SourceError


def config(quota=3, source="unused", **filters):
    return FetchConfig(name="sample", source=source, quota=quota, filters=Filters(**filters))


def ids(count, start=0):
    return [f"g{start + i:07d}" for i in range(count)]


def decompress(path):
    with path.open("rb") as handle:
        return zstandard.ZstdDecompressor().stream_reader(handle, read_across_frames=True).read()


def run(tmp_path, games, quota=3, frames=1, out="out", **kwargs):
    dump = tmp_path / "dump.pgn.zst"
    dump.write_bytes(dump_bytes(games, frames))
    cfg = config(quota, source=str(dump))
    return fetch_games(cfg, tmp_path / out, **kwargs)


# --- Selection and quota ---------------------------------------------------------------------


def test_the_first_games_that_pass_are_selected_in_order(tmp_path):
    games = [make_game(i) for i in ids(10)]

    result = run(tmp_path, games, quota=3)

    assert result.manifest["game_ids"] == ids(3)
    assert decompress(result.pgn_path) == "".join(games[:3]).encode("utf-8")


def test_rejected_games_are_skipped_without_counting_towards_the_quota(tmp_path):
    games = [
        make_game("good0001"),
        make_game("lowelo01", white_elo="1800"),
        make_game("good0002"),
        make_game("noeval01", with_eval=False),
        make_game("good0003"),
        make_game("good0004"),
    ]

    result = run(tmp_path, games, quota=3)

    assert result.manifest["game_ids"] == ["good0001", "good0002", "good0003"]
    assert result.manifest["examined"] == 5


def test_it_stops_as_soon_as_the_quota_is_met(tmp_path):
    rng = random.Random(0)
    games = [
        make_game(f"{i:08d}", extra_headers=[("Noise", f"{rng.getrandbits(400):x}")])
        for i in range(20000)
    ]
    dump = tmp_path / "big.pgn.zst"
    dump.write_bytes(dump_bytes(games))

    result = fetch_games(config(1, source=str(dump)), tmp_path / "out")

    manifest = result.manifest
    assert manifest["examined"] == 1
    assert manifest["selected"] == 1
    assert manifest["source"]["bytes_read"] < dump.stat().st_size / 4
    assert manifest["status"] == "complete"


def test_a_complete_run_says_so(tmp_path):
    result = run(tmp_path, [make_game(i) for i in ids(5)], quota=5)

    assert result.manifest["status"] == "complete"
    assert result.manifest["quota"] == 5
    assert result.manifest["selected"] == 5
    assert result.complete


def test_a_file_that_ends_before_the_quota_is_marked_incomplete(tmp_path):
    result = run(tmp_path, [make_game(i) for i in ids(4)], quota=10)

    assert result.manifest["status"] == "incomplete"
    assert result.manifest["selected"] == 4
    assert result.manifest["quota"] == 10
    assert result.manifest["examined"] == 4
    assert not result.complete
    assert "ended" in result.manifest["note"]
    assert "4" in result.manifest["note"]
    assert "10" in result.manifest["note"]


def test_the_games_of_every_zstd_frame_are_read(tmp_path):
    games = [make_game(i) for i in ids(9)]

    result = run(tmp_path, games, quota=9, frames=3)

    assert result.manifest["game_ids"] == ids(9)
    assert result.manifest["status"] == "complete"


def test_a_file_cut_in_the_middle_is_an_error_not_a_short_dump(tmp_path):
    games = [make_game(i) for i in ids(5)]
    payload = "".join(games).encode("utf-8")[:-40]
    dump = tmp_path / "cut.pgn.zst"
    dump.write_bytes(zstandard.ZstdCompressor().compress(payload))

    with pytest.raises(TruncatedDumpError, match="a0000004|g0000004"):
        fetch_games(config(10, source=str(dump)), tmp_path / "out")

    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


# --- Counting --------------------------------------------------------------------------------


def test_discards_are_counted_by_reason(tmp_path):
    games = [
        make_game("a0000001"),
        make_game("a0000002", white_elo="1800"),
        make_game("a0000003", white_elo="?"),
        make_game("a0000004", time_control="60+0"),
        make_game("a0000005", time_control="60+0", white_elo="1500"),
        make_game("a0000006", white_title="BOT"),
        make_game("a0000007", result="*"),
        make_game("a0000008", termination="Abandoned"),
        make_game("a0000009", termination="Rules infraction"),
        make_game("a0000010", with_eval=False),
        make_game("a0000011", variant="Chess960"),
        make_game("a0000012", time_control="?"),
        make_game("a0000013"),
    ]

    manifest = run(tmp_path, games, quota=100).manifest

    assert manifest["discarded"] == {
        "not_standard": 1,
        "no_site": 0,
        "elo_missing": 1,
        "elo_too_low": 2,
        "bot": 1,
        "time_control_unknown": 1,
        "bullet": 1,
        "correspondence": 0,
        "result": 1,
        "termination": 2,
        "no_eval": 1,
    }
    assert manifest["examined"] == 13
    assert manifest["selected"] == 2
    assert sum(manifest["discarded"].values()) + manifest["selected"] == manifest["examined"]


def test_every_reason_appears_in_the_manifest_even_with_zero(tmp_path):
    manifest = run(tmp_path, [make_game("a0000001")], quota=1).manifest

    assert list(manifest["discarded"]) == list(REASONS)
    assert set(manifest["discarded"].values()) == {0}


def test_time_forfeits_are_kept_and_counted(tmp_path):
    games = [
        make_game("a0000001"),
        make_game("a0000002", termination="Time forfeit"),
        make_game("a0000003", termination="Time forfeit", result="0-1"),
        make_game("a0000004", termination="Abandoned"),
    ]

    manifest = run(tmp_path, games, quota=100).manifest

    assert manifest["selected"] == 3
    assert manifest["selected_terminations"] == {"Normal": 1, "Time forfeit": 2}


def test_games_with_a_missing_termination_are_counted_as_unknown(tmp_path):
    text = make_game("a0000001").replace('[Termination "Normal"]\n', "")

    manifest = run(tmp_path, [text], quota=1).manifest

    assert manifest["selected_terminations"] == {"?": 1}


def test_selected_correspondence_games_are_counted(tmp_path):
    games = [
        make_game("a0000001", time_control="-"),
        make_game("a0000002"),
        make_game("a0000003", time_control="-"),
    ]

    kept = run(tmp_path, games, quota=100, out="keep").manifest
    dump = tmp_path / "dump.pgn.zst"
    dropped = fetch_games(
        FetchConfig("sample", str(dump), 100, Filters(correspondence="drop")), tmp_path / "drop"
    ).manifest

    assert kept["selected"] == 3
    assert kept["selected_correspondence"] == 2
    assert dropped["selected"] == 1
    assert dropped["selected_correspondence"] == 0
    assert dropped["discarded"]["correspondence"] == 2


def test_selected_results_are_counted(tmp_path):
    games = [
        make_game("a0000001", result="1-0"),
        make_game("a0000002", result="0-1"),
        make_game("a0000003", result="1/2-1/2"),
        make_game("a0000004", result="1-0"),
    ]

    manifest = run(tmp_path, games, quota=100).manifest

    assert manifest["selected_results"] == {"1-0": 2, "0-1": 1, "1/2-1/2": 1}


# --- Output ----------------------------------------------------------------------------------


def test_output_files_are_named_after_the_config(tmp_path):
    result = run(tmp_path, [make_game(i) for i in ids(2)], quota=2)

    assert result.pgn_path == tmp_path / "out" / "sample.pgn.zst"
    assert result.manifest_path == tmp_path / "out" / "sample.manifest.json"
    assert result.pgn_path.is_file()
    assert result.manifest_path.is_file()


def test_the_output_directory_is_created(tmp_path):
    result = run(tmp_path, [make_game()], quota=1, out="a/b/c")

    assert result.pgn_path.parent == tmp_path / "a" / "b" / "c"


def test_selected_games_keep_their_exact_text_with_evals_and_clocks(tmp_path):
    games = [make_game("a0000001"), make_game("a0000002", with_eval=False), make_game("a0000003")]

    result = run(tmp_path, games, quota=2)

    text = decompress(result.pgn_path)
    assert text == (games[0] + games[2]).encode("utf-8")
    assert b"[%eval 0.1] [%clk 0:05:00]" in text


def test_the_manifest_on_disk_is_the_one_returned(tmp_path):
    result = run(tmp_path, [make_game(i) for i in ids(3)], quota=3)

    assert json.loads(result.manifest_path.read_text(encoding="utf-8")) == result.manifest


def test_the_manifest_records_the_filters_and_the_quota(tmp_path):
    dump = tmp_path / "dump.pgn.zst"
    dump.write_bytes(dump_bytes([make_game(i) for i in ids(3)]))
    filters = Filters(elo_above=1900, correspondence="drop")

    manifest = fetch_games(FetchConfig("sample", str(dump), 2, filters), tmp_path / "out").manifest

    assert manifest["filters"] == filters.to_dict()
    assert manifest["quota"] == 2
    assert manifest["name"] == "sample"
    assert manifest["format_version"] == 1


def test_the_manifest_describes_the_output_file(tmp_path):
    result = run(tmp_path, [make_game(i) for i in ids(3)], quota=3)

    output = result.manifest["output"]
    assert output["file"] == "sample.pgn.zst"
    assert output["bytes"] == result.pgn_path.stat().st_size
    assert output["sha256"] == hashlib.sha256(result.pgn_path.read_bytes()).hexdigest()


def test_the_manifest_describes_a_local_source(tmp_path):
    result = run(tmp_path, [make_game(i) for i in ids(3)], quota=3)

    source = result.manifest["source"]
    dump = tmp_path / "dump.pgn.zst"
    assert source["location"] == str(dump)
    assert source["etag"] is None
    assert source["size"] == dump.stat().st_size
    assert 0 < source["bytes_read"] <= source["size"]


def test_the_source_argument_overrides_the_one_in_the_config(tmp_path):
    dump = tmp_path / "real.pgn.zst"
    dump.write_bytes(dump_bytes([make_game(i) for i in ids(2)]))

    result = fetch_games(
        FetchConfig("sample", "https://invalid.example/x.pgn.zst", 2, Filters()),
        tmp_path / "out",
        source=str(dump),
    )

    assert result.manifest["source"]["location"] == str(dump)


def test_the_output_is_a_zstd_file_that_python_zstandard_reads_back(tmp_path):
    result = run(tmp_path, [make_game(i) for i in ids(2)], quota=2)

    assert decompress(result.pgn_path).startswith(b"[Event")


# --- Reproducibility and atomicity -----------------------------------------------------------


def test_the_same_input_and_config_give_the_same_files(tmp_path):
    games = [make_game(i) for i in ids(30)]

    first = run(tmp_path, games, quota=10, out="a")
    second = run(tmp_path, games, quota=10, out="b")

    assert first.pgn_path.read_bytes() == second.pgn_path.read_bytes()
    assert first.manifest_path.read_bytes() == second.manifest_path.read_bytes()


def test_a_successful_run_leaves_only_the_two_final_files(tmp_path):
    result = run(tmp_path, [make_game(i) for i in ids(3)], quota=3)

    assert sorted(p.name for p in result.pgn_path.parent.iterdir()) == [
        "sample.manifest.json",
        "sample.pgn.zst",
    ]


def test_a_failed_run_leaves_nothing_behind(tmp_path, serve):
    payload = dump_bytes([make_game(i) for i in ids(50)])
    url, _ = serve(payload, cuts=[len(payload) // 2] + [0] * 20)

    with pytest.raises(SourceError):
        fetch_games(
            FetchConfig("sample", url, 50, Filters()),
            tmp_path / "out",
            max_retries=2,
            sleep=lambda s: None,
        )

    assert not (tmp_path / "out").exists() or list((tmp_path / "out").iterdir()) == []


def test_a_failed_run_does_not_touch_the_results_of_an_earlier_one(tmp_path, serve):
    good = run(tmp_path, [make_game(i) for i in ids(3)], quota=3, out="out")
    before = good.pgn_path.read_bytes(), good.manifest_path.read_bytes()
    payload = dump_bytes([make_game(i) for i in ids(50)])
    url, _ = serve(payload, cuts=[len(payload) // 2] + [0] * 20)

    with pytest.raises(SourceError):
        fetch_games(
            FetchConfig("sample", url, 50, Filters()),
            tmp_path / "out",
            max_retries=1,
            sleep=lambda s: None,
        )

    assert (good.pgn_path.read_bytes(), good.manifest_path.read_bytes()) == before
    assert sorted(p.name for p in good.pgn_path.parent.iterdir()) == [
        "sample.manifest.json",
        "sample.pgn.zst",
    ]


def test_a_second_run_replaces_the_files_of_the_first(tmp_path):
    run(tmp_path, [make_game(i) for i in ids(3)], quota=3, out="out")

    second = run(tmp_path, [make_game(i) for i in ids(10, start=100)], quota=5, out="out")

    assert second.manifest["game_ids"] == ids(5, start=100)
    assert json.loads(second.manifest_path.read_text(encoding="utf-8"))["quota"] == 5


# --- HTTP ------------------------------------------------------------------------------------


def test_reading_over_http_gives_the_same_files_as_reading_the_file(tmp_path, serve):
    games = [make_game(i) for i in ids(20)]
    payload = dump_bytes(games, frames=2)
    url, _ = serve(payload, etag='"abc123"', last_modified="Wed, 01 Oct 2026 00:00:00 GMT")

    over_http = fetch_games(FetchConfig("sample", url, 8, Filters()), tmp_path / "http")
    local = run(tmp_path, games, quota=8, frames=2, out="local")

    assert over_http.pgn_path.read_bytes() == local.pgn_path.read_bytes()
    source = over_http.manifest["source"]
    assert source["location"] == url
    assert source["etag"] == '"abc123"'
    assert source["last_modified"] == "Wed, 01 Oct 2026 00:00:00 GMT"
    assert source["size"] == len(payload)


def test_cuts_in_the_network_do_not_change_the_result(tmp_path, serve):
    games = [make_game(i) for i in ids(40)]
    payload = dump_bytes(games, frames=4)
    url, plan = serve(payload, cuts=[300, 17, 1000, 5, None])

    cut = fetch_games(
        FetchConfig("sample", url, 40, Filters()), tmp_path / "cut", sleep=lambda s: None
    )
    local = run(tmp_path, games, quota=40, frames=4, out="local")

    assert len(plan.requests) >= 5
    assert cut.pgn_path.read_bytes() == local.pgn_path.read_bytes()
    assert cut.manifest["game_ids"] == ids(40)
    assert cut.manifest["source"]["bytes_read"] == len(payload)


def test_an_http_dump_that_ends_before_the_quota_is_incomplete(tmp_path, serve):
    url, _ = serve(dump_bytes([make_game(i) for i in ids(4)]))

    result = fetch_games(FetchConfig("sample", url, 10, Filters()), tmp_path / "out")

    assert result.manifest["status"] == "incomplete"
    assert result.manifest["selected"] == 4


# --- Progress --------------------------------------------------------------------------------


def test_progress_is_reported_periodically_and_at_the_end(tmp_path):
    games = [make_game(i) for i in ids(25)]
    seen: list[Progress] = []

    run(tmp_path, games, quota=100, progress=seen.append, progress_every=10)

    assert [p.examined for p in seen] == [10, 20, 25]
    assert [p.selected for p in seen] == [10, 20, 25]
    assert all(p.quota == 100 for p in seen)
    assert seen[-1].bytes_read > 0
    assert seen[-1].total_bytes == (tmp_path / "dump.pgn.zst").stat().st_size
    assert seen[-1].finished is True
    assert seen[0].finished is False


def test_progress_counts_only_selected_games_as_selected(tmp_path):
    games = [make_game(i, white_elo="1500" if n % 2 else "2500") for n, i in enumerate(ids(20))]
    seen: list[Progress] = []

    run(tmp_path, games, quota=100, progress=seen.append, progress_every=10)

    assert [(p.examined, p.selected) for p in seen] == [(10, 5), (20, 10), (20, 10)]


# --- FetchConfig -----------------------------------------------------------------------------


def write_yaml(tmp_path, data):
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_the_config_is_read_from_yaml(tmp_path):
    path = write_yaml(
        tmp_path,
        {
            "name": "train",
            "source": "https://database.lichess.org/standard/x.pgn.zst",
            "quota": 7,
            "filters": {"elo_above": 2100},
        },
    )

    cfg = FetchConfig.from_yaml(path)

    assert cfg == FetchConfig(
        "train", "https://database.lichess.org/standard/x.pgn.zst", 7, Filters(elo_above=2100)
    )


def test_filters_are_optional_in_the_yaml(tmp_path):
    path = write_yaml(tmp_path, {"name": "n", "source": "s", "quota": 1})

    assert FetchConfig.from_yaml(path).filters == Filters()


@pytest.mark.parametrize("missing", ["name", "source", "quota"])
def test_missing_keys_are_rejected(tmp_path, missing):
    data = {"name": "n", "source": "s", "quota": 1}
    del data[missing]

    with pytest.raises(ValueError, match=missing):
        FetchConfig.from_yaml(write_yaml(tmp_path, data))


def test_unknown_keys_are_rejected(tmp_path):
    data = {"name": "n", "source": "s", "quota": 1, "qouta": 2}

    with pytest.raises(ValueError, match="qouta"):
        FetchConfig.from_yaml(write_yaml(tmp_path, data))


@pytest.mark.parametrize("quota", [0, -5, 1.5, "10", True])
def test_the_quota_must_be_a_positive_integer(tmp_path, quota):
    data = {"name": "n", "source": "s", "quota": quota}

    with pytest.raises(ValueError, match="quota"):
        FetchConfig.from_yaml(write_yaml(tmp_path, data))


@pytest.mark.parametrize("name", ["", "a/b", "a\\b", "..", "x y"])
def test_the_name_must_be_a_safe_file_stem(tmp_path, name):
    data = {"name": name, "source": "s", "quota": 1}

    with pytest.raises(ValueError, match="name"):
        FetchConfig.from_yaml(write_yaml(tmp_path, data))


def test_a_config_that_is_not_a_mapping_is_rejected(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("- a\n", encoding="utf-8")

    with pytest.raises(ValueError, match="mapping"):
        FetchConfig.from_yaml(path)


def test_bad_filters_are_reported_with_the_config_path(tmp_path):
    path = write_yaml(tmp_path, {"name": "n", "source": "s", "quota": 1, "filters": {"bad": 1}})

    with pytest.raises(ValueError, match="bad"):
        FetchConfig.from_yaml(path)


# --- Details of the output and of the configuration ------------------------------------------


def test_a_complete_run_has_no_note(tmp_path):
    assert run(tmp_path, [make_game(i) for i in ids(2)], quota=2).manifest["note"] is None


def test_the_note_of_an_incomplete_run_gives_the_counts(tmp_path):
    note = run(tmp_path, [make_game(i) for i in ids(4)], quota=10).manifest["note"]

    assert note == (
        "The source ended after 4 selected games, before the quota of 10; 4 games were examined."
    )


def test_the_manifest_is_indented_so_that_it_can_be_read_and_diffed(tmp_path):
    result = run(tmp_path, [make_game()], quota=1)

    text = result.manifest_path.read_text(encoding="utf-8")
    assert text.startswith('{\n  "format_version": 1,\n')
    assert text.endswith("}\n")


def test_the_output_frame_carries_a_checksum(tmp_path):
    result = run(tmp_path, [make_game()], quota=1)

    assert zstandard.get_frame_parameters(result.pgn_path.read_bytes()).has_checksum


def test_nothing_looks_complete_while_the_run_is_in_progress(tmp_path):
    seen = []

    def spy(progress):
        seen.append(sorted(p.name for p in (tmp_path / "out").iterdir()))

    run(tmp_path, [make_game(i) for i in ids(6)], quota=6, progress=spy, progress_every=2)

    assert len(seen) == 4
    assert all(names == ["sample.pgn.zst.part"] for names in seen)


def test_the_manifest_is_the_last_file_to_appear(tmp_path, monkeypatch):
    calls = []
    real = os.replace

    def spy(source, destination):
        calls.append((Path(source).name, Path(destination).name))
        real(source, destination)

    monkeypatch.setattr(os, "replace", spy)

    run(tmp_path, [make_game()], quota=1)

    assert calls == [
        ("sample.pgn.zst.part", "sample.pgn.zst"),
        ("sample.manifest.json.part", "sample.manifest.json"),
    ]


def test_a_run_that_dies_before_the_manifest_does_not_look_complete(tmp_path, monkeypatch):
    run(tmp_path, [make_game(i) for i in ids(3)], quota=3)
    real = os.replace

    def die_on_the_manifest(source, destination):
        if str(destination).endswith(".manifest.json"):
            raise OSError("disk unplugged")
        real(source, destination)

    monkeypatch.setattr(os, "replace", die_on_the_manifest)

    with pytest.raises(OSError, match="disk unplugged"):
        run(tmp_path, [make_game(i) for i in ids(3, start=50)], quota=3)

    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["sample.pgn.zst"]


def test_progress_is_reported_every_hundred_thousand_games_by_default(tmp_path):
    game = '[Event "x"]\n[Site "https://lichess.org/x0000000"]\n\n1-0\n\n'
    dump = tmp_path / "many.pgn.zst"
    dump.write_bytes(zstandard.ZstdCompressor().compress((game * 100_000).encode("utf-8")))
    seen: list[Progress] = []

    fetch_games(config(1, source=str(dump)), tmp_path / "out", progress=seen.append)

    assert [(p.examined, p.finished) for p in seen] == [(100_000, False), (100_000, True)]


@pytest.mark.parametrize("name", ["X", "a.b", "lichess_2026-09_train", ".hidden"])
def test_safe_names_are_accepted(name):
    assert FetchConfig.from_mapping({"name": name, "source": "s", "quota": 1}).name == name


def test_the_error_for_a_bad_name_says_what_is_allowed():
    with pytest.raises(ValueError, match="safe file name"):
        FetchConfig.from_mapping({"name": "a/b", "source": "s", "quota": 1})


@pytest.mark.parametrize("source", [5, "", None, ["x"]])
def test_the_source_must_be_a_non_empty_string(source):
    with pytest.raises(ValueError, match="source must be a path or URL"):
        FetchConfig.from_mapping({"name": "n", "source": source, "quota": 1})


def test_the_error_for_a_bad_quota_says_what_is_allowed():
    with pytest.raises(ValueError, match="quota must be a positive integer"):
        FetchConfig.from_mapping({"name": "n", "source": "s", "quota": 0})


def test_the_yaml_is_read_as_utf8(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text(
        yaml.safe_dump(
            {"name": "n", "source": "dumps/ñandú.pgn.zst", "quota": 1}, allow_unicode=True
        ),
        encoding="utf-8",
    )

    assert FetchConfig.from_yaml(path).source == "dumps/ñandú.pgn.zst"
