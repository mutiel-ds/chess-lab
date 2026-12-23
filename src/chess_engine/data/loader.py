"""Batches of positions for training, read by index lists from the memory-mapped dataset.

The unit of work is a whole batch: ``torch.utils.data.DataLoader`` is used with
``batch_size=None`` and a sampler that yields the index array of each batch, so a worker reads
a batch with a handful of fancy-indexing calls (not position by position) and unpacks it.

* **Shuffling** is global (a permutation of all the positions of the epoch) and depends only on
  ``(seed, epoch)``: reproducible, different in every epoch, and independent of the number of
  workers. Inside a batch the positions are read in disk order (sorted), which only changes
  the order of rows, not which positions share a batch.
* **Resuming**: ``set_epoch(epoch, start_batch)`` continues an epoch at a batch.
* **Per-game cap**: ``max_per_game`` keeps at most that many random positions of each game
  (docs/decisions/0011 §7), chosen from ``seed`` (and the epoch with ``resample_each_epoch``).
* **Workers** always use ``spawn``, the only start method of Windows and macOS, so the dataset
  pickles as a path and each process maps the files itself.
* **Unpacking** happens in the worker (``unpack_on="worker"``, float32 planes cross the process
  boundary) or on the device (``"device"``: the packed 136 bytes and the legal lists are moved
  and unpacked there; fewer bytes to copy, more work for the GPU).
"""

from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from chess_engine.data.dataset import PositionDataset
from chess_engine.data.packing import HALFMOVE_TABLE, NUM_BINARY_PLANES
from chess_engine.encoding.moves import POLICY_SIZE
from chess_engine.encoding.planes import HALFMOVE, NUM_PLANES, REPETITION_1, REPETITION_2

Batch = dict[str, torch.Tensor]
_COMPACT_ONLY = ("halfmove", "repetition", "legal_counts", "legal_flat")
_BIT_SHIFTS = torch.arange(7, -1, -1, dtype=torch.uint8)  # np.packbits: most significant first


def expand_torch(compact: Batch) -> Batch:
    """Unpack a compact batch on the device its tensors are on (``dataset.expand`` in torch)."""
    device = compact["planes"].device
    count = len(compact["planes"])
    shifts = _BIT_SHIFTS.to(device)
    bits = (compact["planes"].unsqueeze(-1) >> shifts) & 1
    planes = torch.empty((count, NUM_PLANES, 8, 8), dtype=torch.float32, device=device)
    planes[:, :NUM_BINARY_PLANES] = bits.reshape(count, NUM_BINARY_PLANES, 8, 8)
    table = torch.from_numpy(HALFMOVE_TABLE).to(device)
    planes[:, HALFMOVE] = table[compact["halfmove"].long()][:, None, None]
    planes[:, REPETITION_1] = (compact["repetition"] >= 1)[:, None, None]
    planes[:, REPETITION_2] = (compact["repetition"] >= 2)[:, None, None]

    rows = torch.repeat_interleave(torch.arange(count, device=device), compact["legal_counts"])
    mask = torch.zeros((count, POLICY_SIZE), dtype=torch.bool, device=device)
    mask[rows, compact["legal_flat"].long()] = True

    batch = {name: tensor for name, tensor in compact.items() if name not in _COMPACT_ONLY}
    batch["planes"] = planes
    batch["legal_mask"] = mask
    return batch


class _BatchSource(Dataset[Batch]):
    """Map-style dataset whose "index" is the index array of a whole batch."""

    def __init__(self, dataset: PositionDataset, unpack_in_worker: bool) -> None:
        self.dataset = dataset
        self.unpack_in_worker = unpack_in_worker

    def __getitem__(self, indices: Any) -> Batch:
        compact = {k: torch.from_numpy(v) for k, v in self.dataset.compact(indices).items()}
        return expand_torch(compact) if self.unpack_in_worker else compact


class BatchLoader:
    """Iterate over the batches of an epoch. ``len()`` counts the batches still to come.

    Args:
        dataset: an open dataset (a test partition must have been opened on purpose).
        batch_size: positions per batch; the last one of an epoch may be shorter.
        seed: seeds the shuffle and the per-game selection.
        shuffle: global shuffle every epoch; without it, positions come in stored order.
        max_per_game: keep at most this many positions of each game, or ``None`` for all.
        resample_each_epoch: choose the per-game positions again every epoch (default: one
            fixed subset for the whole run).
        drop_last: drop the incomplete last batch.
        num_workers: processes reading batches (0 = in this process).
        device: where the batches are delivered.
        unpack_on: ``"worker"`` or ``"device"`` (see the module docstring).
    """

    def __init__(
        self,
        dataset: PositionDataset,
        batch_size: int,
        seed: int,
        *,
        shuffle: bool = True,
        max_per_game: int | None = None,
        resample_each_epoch: bool = False,
        drop_last: bool = False,
        num_workers: int = 0,
        device: str | torch.device = "cpu",
        unpack_on: str = "worker",
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive: {batch_size}")
        if max_per_game is not None and max_per_game < 1:
            raise ValueError(f"max_per_game must be positive: {max_per_game}")
        if num_workers < 0:
            raise ValueError(f"num_workers cannot be negative: {num_workers}")
        if unpack_on not in ("worker", "device"):
            raise ValueError(f"unpack_on must be 'worker' or 'device': {unpack_on!r}")
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.max_per_game = max_per_game
        self.resample_each_epoch = resample_each_epoch
        self.drop_last = drop_last
        self.num_workers = num_workers
        self.device = torch.device(device)
        self.unpack_on = unpack_on
        self.start_method = "spawn"
        self._batches: list[np.ndarray] = []
        self._start = 0
        self._loader: DataLoader[Batch] | None = None
        self.set_epoch(0)

    def _selection(self, epoch: int) -> np.ndarray:
        """Positions that take part in ``epoch``, ascending."""
        total = len(self.dataset)
        if self.max_per_game is None:
            return np.arange(total)
        games = np.asarray(self.dataset.columns["game"])
        keys = np.random.default_rng([self.seed, epoch if self.resample_each_epoch else 0]).random(
            total
        )
        order = np.lexsort((keys, games))  # by game, random within a game
        position = np.arange(total)
        first = np.ones(total, dtype=np.bool_)
        first[1:] = games[order][1:] != games[order][:-1]
        rank = position - np.maximum.accumulate(np.where(first, position, 0))
        return np.sort(order[rank < self.max_per_game])

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        """Choose the epoch to iterate (its shuffle) and the batch to start at.

        Raises:
            ValueError: ``start_batch`` is negative or beyond the end of the epoch.
        """
        positions = self._selection(epoch)
        if self.shuffle:
            positions = positions[
                np.random.default_rng([self.seed, epoch, 1]).permutation(len(positions))
            ]
        full = len(positions) // self.batch_size
        count = full if self.drop_last else -(-len(positions) // self.batch_size)
        if not 0 <= start_batch <= count:
            raise ValueError(f"start_batch {start_batch} is outside [0, {count}]")
        batches = [positions[i * self.batch_size : (i + 1) * self.batch_size] for i in range(count)]
        self._batches = [np.sort(batch) for batch in batches]
        self._start = start_batch

    def __len__(self) -> int:
        return len(self._batches) - self._start

    def _torch_loader(self) -> "DataLoader[Batch]":
        """The ``DataLoader``, created once so that its workers survive from epoch to epoch
        (starting a ``spawn`` process costs seconds: it imports torch and python-chess)."""
        if self._loader is None:
            source = _BatchSource(self.dataset, unpack_in_worker=self.unpack_on == "worker")
            self._loader = DataLoader(
                source,
                sampler=_CurrentBatches(self),
                batch_size=None,
                num_workers=self.num_workers,
                multiprocessing_context=self.start_method if self.num_workers else None,
                persistent_workers=self.num_workers > 0,
                pin_memory=self.device.type == "cuda",
            )
        return self._loader

    def __iter__(self) -> Iterator[Batch]:
        for batch in self._torch_loader():
            if self.unpack_on == "device":
                yield expand_torch({k: v.to(self.device) for k, v in batch.items()})
            else:
                yield {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}


class _CurrentBatches:
    """Sampler that yields the index arrays of whatever epoch the loader is set to."""

    def __init__(self, owner: BatchLoader) -> None:
        self.owner = owner

    def __iter__(self) -> Iterator[np.ndarray]:
        return iter(self.owner._batches[self.owner._start :])
