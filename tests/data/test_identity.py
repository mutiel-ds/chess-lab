"""Position identity: a stable 64-bit hash of the oriented position (docs/decisions/0011 §4)."""

import chess
import numpy as np
import pytest
from chess_engine.data.identity import hash_packed, position_hash
from chess_engine.data.packing import pack_planes
from dataset_helpers import SPECIAL_GAMES, random_sans, replay

from chess_engine.encoding.planes import encode_board

MASK = (1 << 64) - 1


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def reference_hash(board: chess.Board) -> int:
    """The documented definition, in plain Python: fold the 17 little-endian words of the
    packed binary planes with ``h = splitmix64(h ^ word)``, starting from 0."""
    packed, _, _ = pack_planes(encode_board(board))
    value = 0
    for start in range(0, len(packed), 8):
        value = splitmix64(value ^ int.from_bytes(bytes(packed[start : start + 8]), "little"))
    return value


def positions():
    for sans in [*SPECIAL_GAMES.values(), random_sans(5, 60), random_sans(6, 60)]:
        for board, _ in replay(sans):
            yield board


def test_the_hash_follows_its_documented_definition():
    checked = 0
    for board in positions():
        assert position_hash(board) == reference_hash(board)
        checked += 1
    assert checked > 100


def test_known_values_are_pinned_so_that_the_identity_never_changes_silently():
    after_e4 = chess.Board()
    after_e4.push_san("e4")

    # Computed once; the CI checks the same numbers on Linux, macOS and Windows.
    assert position_hash(chess.Board()) == 6539585592968204414
    assert position_hash(after_e4) == 9344220575899591307


def test_the_hash_is_a_python_int_in_64_bits():
    value = position_hash(chess.Board())
    assert isinstance(value, int)
    assert 0 <= value < 1 << 64


def test_a_position_and_its_color_swapped_mirror_have_the_same_hash():
    checked = 0
    for board in positions():
        assert position_hash(board.mirror()) == position_hash(board)
        checked += 1
    assert checked > 100


def test_the_hash_ignores_the_clocks_and_the_move_history():
    board = chess.Board()
    for san in ["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6"]:
        board.push_san(san)
    bare = chess.Board(board.fen())
    other_clocks = chess.Board("rnbqkb1r/pppppppp/5n2/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 37 90")

    assert position_hash(board) == position_hash(bare) == position_hash(other_clocks)


def test_an_unplayable_en_passant_square_does_not_change_the_identity():
    with_square = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    without = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")

    assert position_hash(with_square) == position_hash(without)


def test_a_playable_en_passant_square_does_change_it():
    with_capture = chess.Board("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3")
    without = chess.Board("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 3")

    assert position_hash(with_capture) != position_hash(without)


def test_castling_rights_change_the_identity():
    full = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    partial = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1")

    assert position_hash(full) != position_hash(partial)


def test_different_positions_get_different_hashes():
    by_key: dict[bytes, int] = {}
    for board in positions():
        packed, _, _ = pack_planes(encode_board(board))
        by_key[packed.tobytes()] = position_hash(board)

    assert len(set(by_key.values())) == len(by_key)
    assert len(by_key) > 100


def test_hashing_a_packed_batch_matches_the_single_position_hash():
    boards = list(positions())[:150]
    packed = np.stack([pack_planes(encode_board(board))[0] for board in boards])

    hashes = hash_packed(packed)

    assert hashes.dtype == np.uint64
    assert hashes.shape == (len(boards),)
    assert [int(h) for h in hashes] == [position_hash(board) for board in boards]


def test_hashing_an_empty_batch_gives_an_empty_array():
    assert hash_packed(np.zeros((0, 136), dtype=np.uint8)).shape == (0,)


def test_hashing_a_batch_with_the_wrong_row_size_fails():
    with pytest.raises(ValueError, match="136"):
        hash_packed(np.zeros((3, 100), dtype=np.uint8))
