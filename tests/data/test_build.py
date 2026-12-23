"""Building a dataset of positions from stored games: contents, alignment, atomicity."""

import hashlib
import json
import shutil
from collections import Counter

import numpy as np
import pytest
from dataset_helpers import (
    EVAL_COMMENTS,
    EVAL_GAME,
    Spec,
    random_specs,
    replay,
    write_specs,
)

from chess_engine.data.build import EVAL_CP, EVAL_MATE, EVAL_NONE, build_dataset
from chess_engine.data.dataset import open_dataset
from chess_engine.data.identity import position_hash
from chess_engine.data.lichess import PgnError
from chess_engine.encoding.moves import POLICY_SIZE, legal_mask, move_to_index
from chess_engine.encoding.planes import encode_board

RESULTS = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}


def test_every_position_is_exactly_what_the_encoder_and_the_mask_give(train_dir, train_specs):
    """The most important test: bit for bit, castling, en passant, promotions, repetitions."""
    dataset = open_dataset(train_dir)
    boards = [board for spec in train_specs for board, _ in replay(spec.sans)]
    assert len(dataset) == len(boards) > 400

    batch = dataset.batch(np.arange(len(dataset)))

    for index, board in enumerate(boards):
        assert batch["planes"][index].tobytes() == encode_board(board).tobytes(), index
        assert np.array_equal(batch["legal_mask"][index], legal_mask(board)), index


def test_the_special_games_really_cover_the_special_cases(train_specs):
    kinds = set()
    for spec in train_specs:
        for board, move in replay(spec.sans):
            kinds.add(("black", "move") if not board.turn else ("white", "move"))
            if board.is_en_passant(move):
                kinds.add(("ep", board.turn))
            if board.is_castling(move):
                kinds.add(("castle", board.turn, board.is_queenside_castling(move)))
            if move.promotion:
                kinds.add(("promotion", board.turn, move.promotion))
            if board.is_repetition(2):
                kinds.add("repetition")
            if board.halfmove_clock > 100:
                kinds.add("clock>100")

    for turn in (True, False):
        assert ("ep", turn) in kinds
        assert ("castle", turn, False) in kinds
    assert ("castle", True, True) in kinds
    assert ("castle", False, True) in kinds
    assert {("promotion", True, 2), ("promotion", False, 2), ("promotion", False, 5)} <= kinds
    assert {"repetition", "clock>100", ("black", "move")} <= kinds


def test_the_move_played_and_the_legal_list_are_stored_for_every_position(train_dir, train_specs):
    dataset = open_dataset(train_dir)
    moves = [(board, move) for spec in train_specs for board, move in replay(spec.sans)]

    batch = dataset.batch(np.arange(len(dataset)))

    assert batch["move_index"].dtype == np.int64
    for index, (board, move) in enumerate(moves):
        assert batch["move_index"][index] == move_to_index(move, board.turn)
        assert batch["legal_mask"][index][batch["move_index"][index]]
    legal_counts = batch["legal_mask"].sum(axis=1)
    assert legal_counts.min() >= 1
    assert batch["legal_mask"].shape[1] == POLICY_SIZE
    offsets = dataset.columns["legal_offsets"]
    assert offsets[0] == 0
    assert np.array_equal(np.diff(offsets), legal_counts)


def test_identity_game_ply_mover_and_result_per_position(train_dir, train_specs):
    dataset = open_dataset(train_dir)
    columns = dataset.columns
    expected = [
        (position_hash(board), game, ply, board.turn, RESULTS[spec.result])
        for game, spec in enumerate(train_specs)
        for ply, (board, _) in enumerate(replay(spec.sans))
    ]

    assert [int(h) for h in columns["hash"]] == [e[0] for e in expected]
    assert columns["hash"].dtype == np.uint64
    assert list(columns["game"]) == [e[1] for e in expected]
    assert list(columns["ply"]) == [e[2] for e in expected]
    assert list(columns["white_to_move"]) == [e[3] for e in expected]
    assert list(columns["result"]) == [e[4] for e in expected]  # from White's point of view


def test_the_evaluation_of_a_position_is_in_the_comment_of_the_previous_move(tmp_path):
    spec = Spec("evalgame", EVAL_GAME, "1-0", EVAL_COMMENTS)
    path = build_dataset(write_specs(tmp_path / "g.pgn.zst", [spec]), tmp_path / "out", "train")

    columns = open_dataset(path).columns

    # Position n is before move n. Position 0 has no evaluation; position 1 (Black to move)
    # takes the comment of move 0, from White's point of view and without flipping the sign.
    assert list(columns["eval_kind"]) == [
        EVAL_NONE,
        EVAL_CP,
        EVAL_CP,
        EVAL_CP,
        EVAL_MATE,
        EVAL_MATE,
    ]
    assert list(columns["eval_value"]) == [0, 30, 25, -10, 3, -2]
    assert len(columns["eval_kind"]) == 6  # the comment of the last move has no position


def test_the_eval_codes_are_distinct_small_integers():
    assert (EVAL_NONE, EVAL_CP, EVAL_MATE) == (0, 1, 2)


def test_a_game_whose_comments_are_missing_gets_no_evaluation(tmp_path):
    spec = Spec("noeval00", EVAL_GAME, "0-1", [None, "0.5", None, None, None, None])

    path = build_dataset(write_specs(tmp_path / "g.pgn.zst", [spec]), tmp_path / "o", "train")

    kinds = list(open_dataset(path).columns["eval_kind"])
    assert kinds == [EVAL_NONE, EVAL_NONE, EVAL_CP, EVAL_NONE, EVAL_NONE, EVAL_NONE]


def test_the_manifest_describes_the_dataset(tmp_path, train_specs):
    pgn = write_specs(tmp_path / "games.pgn.zst", train_specs)

    path = build_dataset(pgn, tmp_path / "lichess_train", partition="train")

    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == 1
    assert manifest["name"] == "lichess_train"
    assert manifest["partition"] == "train"
    assert manifest["source"] == {
        "file": "games.pgn.zst",
        "bytes": pgn.stat().st_size,
        "sha256": hashlib.sha256(pgn.read_bytes()).hexdigest(),
    }
    assert manifest["games"] == len(train_specs)
    assert manifest["game_ids"] == [spec.game_id for spec in train_specs]
    positions = sum(len(spec.sans) for spec in train_specs)
    assert manifest["positions"] == positions
    assert manifest["positions_without_eval"] == sum(
        1
        for spec in train_specs
        for ply in range(len(spec.sans))
        if ply == 0 or spec.evals[ply - 1] is None
    )
    for name, column in manifest["columns"].items():
        file = path / column["file"]
        assert file.stat().st_size == column["bytes"], name
        assert np.load(file, mmap_mode="r").dtype == np.dtype(column["dtype"]), name
    assert manifest["bytes"] == sum(c["bytes"] for c in manifest["columns"].values())
    assert str(tmp_path) not in json.dumps(manifest)  # no local paths in the manifest


def test_the_result_of_the_game_comes_from_the_header(tmp_path):
    specs = [Spec(f"res{i:05d}", ["e4", "e5"], r, [None, None]) for i, r in enumerate(RESULTS)]

    path = build_dataset(write_specs(tmp_path / "g.pgn.zst", specs), tmp_path / "o", "train")

    assert list(open_dataset(path).columns["result"]) == [1, 1, -1, -1, 0, 0]


def test_the_output_does_not_depend_on_the_chunk_size_or_the_number_of_workers(tmp_path):
    specs = random_specs(300, 7)
    pgn = write_specs(tmp_path / "g.pgn.zst", specs)
    variants = {
        "a": {"chunk_positions": 1},
        "b": {"chunk_positions": 1_000_000},
        "c": {"chunk_positions": 37, "workers": 2},
    }

    outputs = {}
    for key, options in variants.items():
        outputs[key] = build_dataset(pgn, tmp_path / key / "ds", partition="train", **options)

    reference = sorted(p.name for p in outputs["a"].iterdir())
    assert "manifest.json" in reference
    for key in ("b", "c"):
        assert sorted(p.name for p in outputs[key].iterdir()) == reference
        for name in reference:
            assert (outputs[key] / name).read_bytes() == (outputs["a"] / name).read_bytes(), name


def test_an_illegal_move_fails_loudly_and_leaves_nothing_behind(tmp_path):
    good = random_specs(400, 2)
    bad = Spec("badgame0", ["e4", "e5", "Ke3"], "1-0", [None, None, None])  # Ke3 is illegal
    pgn = write_specs(tmp_path / "g.pgn.zst", [*good, bad])

    with pytest.raises(PgnError, match="badgame0"):
        build_dataset(pgn, tmp_path / "out" / "ds", partition="train", chunk_positions=10)

    assert list((tmp_path / "out").iterdir()) == []


def test_an_interrupted_run_never_looks_complete(tmp_path, monkeypatch):
    pgn = write_specs(tmp_path / "g.pgn.zst", random_specs(500, 5))
    calls = []

    def stop_after_two_games(positions, games):
        calls.append(games)
        if len(calls) == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        build_dataset(
            pgn,
            tmp_path / "ds",
            partition="train",
            chunk_positions=1,
            progress=stop_after_two_games,
        )

    assert not (tmp_path / "ds").exists()
    assert list(tmp_path.iterdir()) == [pgn]


def test_progress_reports_games_and_positions(tmp_path):
    specs = random_specs(600, 4)
    pgn = write_specs(tmp_path / "g.pgn.zst", specs)
    reports = []

    build_dataset(
        pgn, tmp_path / "ds", partition="train", chunk_positions=1,
        progress=lambda positions, games: reports.append((positions, games)),
    )  # fmt: skip

    assert reports[-1] == (sum(len(s.sans) for s in specs), len(specs))
    assert [r[0] for r in reports] == sorted(r[0] for r in reports)


def test_an_existing_dataset_is_kept_unless_forced(tmp_path):
    first = write_specs(tmp_path / "a.pgn.zst", random_specs(700, 2))
    second = write_specs(tmp_path / "b.pgn.zst", random_specs(710, 3))
    path = build_dataset(first, tmp_path / "ds", partition="train")
    games = open_dataset(path).manifest["games"]

    with pytest.raises(FileExistsError):
        build_dataset(second, tmp_path / "ds", partition="train")
    assert open_dataset(path).manifest["games"] == games == 2

    build_dataset(second, tmp_path / "ds", partition="train", force=True)
    assert open_dataset(path).manifest["games"] == 3
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.pgn.zst", "b.pgn.zst", "ds"]


def test_leftovers_of_a_crashed_run_are_cleaned(tmp_path):
    pgn = write_specs(tmp_path / "g.pgn.zst", random_specs(800, 2))
    (tmp_path / "ds.part").mkdir()
    (tmp_path / "ds.part" / "junk.bin").write_bytes(b"x")

    path = build_dataset(pgn, tmp_path / "ds", partition="train")

    assert open_dataset(path).manifest["games"] == 2
    assert not (tmp_path / "ds.part").exists()


def test_a_repeated_game_id_is_an_error(tmp_path):
    twice = [Spec("samegame", ["e4", "e5"], "1-0", [None, None])] * 2
    pgn = write_specs(tmp_path / "g.pgn.zst", twice)

    with pytest.raises(ValueError, match="samegame"):
        build_dataset(pgn, tmp_path / "ds", partition="train")
    assert not (tmp_path / "ds").exists()


def test_an_unknown_partition_is_rejected(tmp_path):
    pgn = write_specs(tmp_path / "g.pgn.zst", random_specs(900, 1))

    with pytest.raises(ValueError, match="partition"):
        build_dataset(pgn, tmp_path / "ds", partition="validation")


def test_duplicates_in_train_are_counted_not_treated(tmp_path):
    specs = [
        Spec("dup00001", ["e4", "e5", "Nf3"], "1-0", [None] * 3),
        Spec("dup00002", ["e4", "c5", "Nf3"], "0-1", [None] * 3),
        Spec("dup00003", ["d4", "d5"], "1/2-1/2", [None] * 2),
    ]
    pgn = write_specs(tmp_path / "g.pgn.zst", specs)

    path = build_dataset(pgn, tmp_path / "ds", partition="train")

    dataset = open_dataset(path)
    hashes = [position_hash(b) for s in specs for b, _ in replay(s.sans)]
    counts = Counter(hashes)
    assert len(dataset) == len(hashes) == 8  # nothing was removed
    assert list(dataset.columns["train_count"]) == [counts[h] for h in hashes]
    assert dataset.manifest["duplicates"] == {
        "distinct_positions": len(counts),
        "max_repetitions": max(counts.values()),
    }
    assert counts[hashes[0]] == 3  # the start position, in all three games


def test_the_dataset_can_be_copied_and_opened_elsewhere(train_dir, tmp_path):
    shutil.copytree(train_dir, tmp_path / "moved")

    assert len(open_dataset(tmp_path / "moved")) == len(open_dataset(train_dir))


def test_one_game_in_every_k_is_taken_in_file_order_up_to_a_maximum(tmp_path):
    specs = random_specs(1000, 12)
    pgn = write_specs(tmp_path / "g.pgn.zst", specs)

    path = build_dataset(pgn, tmp_path / "ds", "val", every=3, max_games=3)

    manifest = open_dataset(path).manifest
    assert manifest["game_ids"] == [specs[i].game_id for i in (0, 3, 6)]
    assert manifest["selection"] == {"every": 3, "max_games": 3}
    assert manifest["games"] == 3
    expected = sum(len(specs[i].sans) for i in (0, 3, 6))
    assert manifest["positions"] == expected


def test_without_a_maximum_every_kth_game_is_taken_to_the_end(tmp_path):
    specs = random_specs(1100, 10)
    pgn = write_specs(tmp_path / "g.pgn.zst", specs)

    path = build_dataset(pgn, tmp_path / "ds", "val", every=4)

    manifest = open_dataset(path).manifest
    assert manifest["game_ids"] == [specs[i].game_id for i in (0, 4, 8)]
    assert manifest["selection"] == {"every": 4, "max_games": None}


def test_by_default_every_game_is_taken_and_the_selection_is_recorded(tmp_path):
    specs = random_specs(1200, 3)
    path = build_dataset(write_specs(tmp_path / "g.pgn.zst", specs), tmp_path / "ds", "train")

    manifest = open_dataset(path).manifest
    assert manifest["selection"] == {"every": 1, "max_games": None}
    assert manifest["games"] == 3


def test_a_game_that_is_not_taken_is_not_even_parsed(tmp_path):
    bad = Spec("badgame0", ["e4", "Ke3"], "1-0", [None, None])
    specs = [*random_specs(1300, 1), bad, *random_specs(1310, 1)]
    pgn = write_specs(tmp_path / "g.pgn.zst", specs)

    path = build_dataset(pgn, tmp_path / "ds", "val", every=2)  # takes games 0 and 2

    assert open_dataset(path).manifest["games"] == 2


def test_the_workers_and_the_selection_work_together(tmp_path):
    pgn = write_specs(tmp_path / "g.pgn.zst", random_specs(1400, 20))

    one = build_dataset(pgn, tmp_path / "a" / "ds", "val", every=3, max_games=5)
    two = build_dataset(pgn, tmp_path / "b" / "ds", "val", every=3, max_games=5, workers=2)

    assert (one / "hash.npy").read_bytes() == (two / "hash.npy").read_bytes()


@pytest.mark.parametrize("options", [{"every": 0}, {"every": -1}, {"max_games": 0}])
def test_a_bad_selection_is_rejected(tmp_path, options):
    pgn = write_specs(tmp_path / "g.pgn.zst", random_specs(1500, 2))

    with pytest.raises(ValueError, match="every|max_games"):
        build_dataset(pgn, tmp_path / "ds", "train", **options)
