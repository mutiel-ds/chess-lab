"""Position identity: a 64-bit hash of the oriented position (docs/decisions/0011 §4).

The identity is the hash of the 17 bit planes that ``encode_board`` produces (pieces of the
side to move and of the opponent, castling rights, legal en passant square), already seen from
the side to move. A position and its color-swapped mirror give the same planes, hence the same
identity; the clocks and the repetition planes are not part of it.

The hash does not use Python's ``hash()``, which changes between processes. The 136 packed
bytes are read as 17 little-endian 64-bit words and folded with ``h = splitmix64(h ^ word)``
starting from 0, with 64-bit wrap-around: the same number on every platform and Python version.
"""

import chess
import numpy as np

from chess_engine.data.packing import PACKED_BYTES, pack_planes
from chess_engine.encoding.planes import encode_board

_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_MUL_1 = np.uint64(0xBF58476D1CE4E5B9)
_MUL_2 = np.uint64(0x94D049BB133111EB)
_SHIFTS = (np.uint64(30), np.uint64(27), np.uint64(31))


def _splitmix64(x: np.ndarray) -> np.ndarray:
    x = x + _GAMMA  # arrays wrap around silently, as the hash needs
    x = (x ^ (x >> _SHIFTS[0])) * _MUL_1
    x = (x ^ (x >> _SHIFTS[1])) * _MUL_2
    mixed: np.ndarray = x ^ (x >> _SHIFTS[2])
    return mixed


def hash_packed(bits: np.ndarray) -> np.ndarray:
    """Identities of a batch of packed positions: ``uint8 [N, 136]`` -> ``uint64 [N]``."""
    if bits.ndim != 2 or bits.shape[1] != PACKED_BYTES:
        raise ValueError(f"expected rows of {PACKED_BYTES} bytes, got shape {bits.shape}")
    words = np.ascontiguousarray(bits, dtype=np.uint8).view("<u8").astype(np.uint64)
    value = np.zeros(len(bits), dtype=np.uint64)
    for column in range(words.shape[1]):
        value = _splitmix64(value ^ words[:, column])
    return value


def position_hash(board: chess.Board) -> int:
    """Identity of ``board`` as a Python ``int`` in ``[0, 2**64)``."""
    bits, _, _ = pack_planes(encode_board(board))
    return int(hash_packed(bits[None])[0])
