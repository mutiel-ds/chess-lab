"""Packing the 20 planes into 17 bit planes + two small integers, and back, bit for bit."""

import chess
import numpy as np
import pytest
from chess_engine.data.packing import PACKED_BYTES, pack_planes, unpack_planes
from dataset_helpers import KNIGHT_SHUFFLE, SPECIAL_GAMES, random_sans, replay

from chess_engine.encoding.planes import encode_board


def boards():
    for sans in [*SPECIAL_GAMES.values(), random_sans(1, 80), random_sans(2, 80)]:
        for board, _ in replay(sans):
            yield board


def test_packed_size_is_17_planes_of_64_bits():
    assert PACKED_BYTES == 17 * 8


def test_round_trip_is_bit_exact_for_every_position_of_special_and_random_games():
    seen = 0
    for board in boards():
        planes = encode_board(board)
        packed, halfmove, repetition = pack_planes(planes)
        restored = unpack_planes(packed[None], halfmove[None], repetition[None])[0]
        assert restored.dtype == np.float32
        assert restored.tobytes() == planes.tobytes()
        seen += 1
    assert seen > 200


def test_packed_dtypes_and_shapes():
    packed, halfmove, repetition = pack_planes(encode_board(chess.Board()))

    assert (packed.dtype, packed.shape) == (np.uint8, (PACKED_BYTES,))
    assert (halfmove.dtype, repetition.dtype) == (np.uint8, np.uint8)
    assert int(halfmove) == 0
    assert int(repetition) == 0


def test_the_halfmove_plane_is_exact_for_every_clock_including_the_float32_rounding():
    # 33/100 and 7/100 are not representable in float32: the plane holds float32(clock / 100).
    for clock in range(0, 130):
        planes = encode_board(chess.Board())
        planes[17] = np.float32(min(clock / 100, 1.0))
        packed, halfmove, repetition = pack_planes(planes)
        restored = unpack_planes(packed[None], halfmove[None], repetition[None])[0]
        assert restored.tobytes() == planes.tobytes()
        assert int(halfmove) == min(clock, 100)


def test_repetition_codes_follow_the_encoder_on_a_shuffling_game():
    codes = []
    for board, _ in replay(KNIGHT_SHUFFLE[:12]):
        _, _, repetition = pack_planes(encode_board(board))
        codes.append(int(repetition))

    # The start position comes back at ply 4 (once seen) and at ply 8 (twice seen).
    assert codes[:4] == [0, 0, 0, 0]
    assert codes[4] == 1
    assert codes[8] == 2


def test_the_unpacked_batch_keeps_the_input_order():
    items = [pack_planes(encode_board(board)) for board, _ in replay(random_sans(3, 20))]
    packed = np.stack([item[0] for item in items])
    halfmove = np.stack([item[1] for item in items])
    repetition = np.stack([item[2] for item in items])

    batch = unpack_planes(packed, halfmove, repetition)

    assert batch.shape == (len(items), 20, 8, 8)
    for row, (board, _) in zip(batch, replay(random_sans(3, 20)), strict=True):
        assert row.tobytes() == encode_board(board).tobytes()


def test_a_plane_that_is_not_binary_is_rejected():
    planes = encode_board(chess.Board())
    planes[3, 0, 0] = 0.5
    with pytest.raises(ValueError, match="binary"):
        pack_planes(planes)


def test_a_halfmove_plane_that_is_not_constant_is_rejected():
    planes = encode_board(chess.Board())
    planes[17, 0, 0] = 0.5
    with pytest.raises(ValueError, match="halfmove"):
        pack_planes(planes)


def test_a_second_repetition_without_the_first_is_rejected():
    planes = encode_board(chess.Board())
    planes[19] = 1.0
    with pytest.raises(ValueError, match="repetition"):
        pack_planes(planes)


def test_a_wrong_shape_is_rejected():
    with pytest.raises(ValueError, match="shape"):
        pack_planes(np.zeros((20, 8, 7), dtype=np.float32))
