"""Pack the 20 encoder planes into 17 bit planes plus two small integers, and back.

The binary planes (12 pieces, 4 castling rights, en passant) become 17 * 64 bits = 136 bytes
(``np.packbits``, most significant bit first). The three planes that are constant over the
board are stored as numbers: the halfmove clock (0..100, where the plane saturates) and the
repetition code (0, 1 or 2 earlier occurrences, as planes 18 and 19). What is stored is always
derived from ``encode_board``'s output, so there is no second implementation of the encoding
that could drift away from the first (docs/decisions/0011 §2).
"""

import numpy as np

from chess_engine.encoding.planes import (
    EN_PASSANT,
    HALFMOVE,
    NUM_PLANES,
    REPETITION_1,
    REPETITION_2,
)

NUM_BINARY_PLANES = EN_PASSANT + 1  # planes 0..16
PACKED_BYTES = NUM_BINARY_PLANES * 64 // 8
MAX_HALFMOVE = 100  # the plane is min(clock / 100, 1)

# float32(min(clock / 100, 1)) for every stored clock, computed exactly as the encoder does
# (float64 division, then the cast to float32 when the plane is written).
HALFMOVE_TABLE: np.ndarray = np.minimum(np.arange(256) / MAX_HALFMOVE, 1.0).astype(np.float32)


def _constant(plane: np.ndarray, name: str) -> float:
    value = plane[0, 0]
    if not np.all(plane == value):
        raise ValueError(f"the {name} plane is not constant")
    return float(value)


def pack_planes(planes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack one ``[20, 8, 8]`` encoder output.

    Returns ``(bits, halfmove, repetition)``: ``bits`` is a ``uint8`` array of
    ``PACKED_BYTES``; the other two are ``uint8`` scalars (0-d arrays).

    Raises:
        ValueError: the shape is not ``[20, 8, 8]``, a piece/castling/en passant plane is not
            binary, the halfmove plane is not the constant ``min(clock / 100, 1)``, or the
            repetition planes are not constant 0/1 with plane 19 implying plane 18.
    """
    if planes.shape != (NUM_PLANES, 8, 8):
        raise ValueError(f"expected shape {(NUM_PLANES, 8, 8)}, got {planes.shape}")
    binary = planes[:NUM_BINARY_PLANES]
    if not np.all((binary == 0) | (binary == 1)):
        raise ValueError("the piece, castling and en passant planes must be binary")

    value = _constant(planes[HALFMOVE], "halfmove")
    clock = round(value * MAX_HALFMOVE)
    if not (0 <= clock <= MAX_HALFMOVE and HALFMOVE_TABLE[clock] == planes[HALFMOVE, 0, 0]):
        raise ValueError(f"the halfmove plane {value} is not min(clock / 100, 1)")

    first = _constant(planes[REPETITION_1], "repetition")
    second = _constant(planes[REPETITION_2], "repetition")
    if first not in (0.0, 1.0) or second not in (0.0, 1.0) or second > first:
        raise ValueError(f"invalid repetition planes ({first}, {second})")

    bits = np.packbits(binary.astype(np.uint8).reshape(-1))
    return bits, np.array(clock, dtype=np.uint8), np.array(int(first + second), dtype=np.uint8)


def unpack_planes(bits: np.ndarray, halfmove: np.ndarray, repetition: np.ndarray) -> np.ndarray:
    """Inverse of ``pack_planes`` for a batch: ``[B, 136]``, ``[B]``, ``[B]`` -> ``[B, 20, 8, 8]``.

    The result is bit for bit what ``encode_board`` returned (``float32``).
    """
    count = len(bits)
    planes = np.empty((count, NUM_PLANES, 8, 8), dtype=np.float32)
    unpacked = np.unpackbits(bits, axis=1).reshape(count, NUM_BINARY_PLANES, 8, 8)
    planes[:, :NUM_BINARY_PLANES] = unpacked
    planes[:, HALFMOVE] = HALFMOVE_TABLE[halfmove][:, None, None]
    planes[:, REPETITION_1] = (repetition >= 1)[:, None, None]
    planes[:, REPETITION_2] = (repetition >= 2)[:, None, None]
    return planes
