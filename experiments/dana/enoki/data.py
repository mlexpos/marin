# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The PyTorch study's token readers (adana src/data/utils.py: DataReader, MultiFileDataReader), numpy only, one worker.

Sampling is copied verbatim so that a Levanter run sees the same batches, in the same order, as the PyTorch run with the same
data_seed: without replacement, an epoch is a permutation of the (len // seq - 1) windows of seq + 1 tokens, all shifted by one
random offset; each train file has its own seed (data_seed + 1000 * file index) and the reader moves to the next file once the
current one has no full batch left. The validation reader is reset to step 0 before every evaluation (as PyTorch's eval does).
"""

from pathlib import Path

import numpy as np


class DataReader:
    def __init__(self, data, local_batch_size, sequence_length, seed=1337):
        self.data = data
        self.local_batch_size = local_batch_size
        self.sequence_length = sequence_length
        self.seed = seed
        self.num_tokens = len(data)
        self.world_size, self.rank = 1, 0
        self.last_epoch = None
        self.order = None
        self.epoch_offset = None
        self.step = 0
        self._shuffle_epoch(0)

    def __len__(self):
        return self.num_tokens - self.sequence_length - 1

    def set_step(self, step):
        self.step = step

    def sample_batch(self):
        idxs = self._sample_without_replacement(self.step)
        self.step += 1
        xy = np.stack([self.data[i: i + self.sequence_length + 1] for i in idxs]).astype(np.int32)
        return xy[:, :-1], xy[:, 1:]

    def _shuffle_epoch(self, epoch):
        rng = np.random.default_rng(self.seed + epoch)
        self.order = rng.permutation(len(self) // self.sequence_length - 1)
        self.epoch_offset = rng.integers(self.sequence_length)
        self.last_epoch = epoch
        self.total_possible_local_batches = len(self.order) // self.local_batch_size
        self.num_batches_of_seqlen = self.total_possible_local_batches

    def _sample_without_replacement(self, step):
        batch_idx = self.world_size * step + self.rank
        epoch_length = self.total_possible_local_batches
        epoch = batch_idx // epoch_length
        if epoch != self.last_epoch:
            self._shuffle_epoch(epoch)
        epoch_idx = batch_idx % epoch_length
        start = epoch_idx * self.local_batch_size
        return self.order[start: start + self.local_batch_size] * self.sequence_length + self.epoch_offset

    def num_batches_for_switching(self):
        return self.num_batches_of_seqlen


def load_tokens(path):
    return np.array(np.memmap(path, dtype=np.uint16, mode="r"))


class MultiFileDataReader:
    def __init__(self, file_paths, local_batch_size, sequence_length, seed=1337):
        self.file_paths = sorted(Path(p) for p in file_paths)
        self.local_batch_size = local_batch_size
        self.sequence_length = sequence_length
        self.seed = seed
        self.current_file_idx = 0
        self._load_current_file()
        self.step = 0

    def _reader(self, data):
        return DataReader(data, self.local_batch_size, self.sequence_length, seed=self.seed + self.current_file_idx * 1000)

    def _load_current_file(self):
        self.current_reader = self._reader(load_tokens(self.file_paths[self.current_file_idx]))

    def _switch_to_next_file(self):
        self.current_file_idx = (self.current_file_idx + 1) % len(self.file_paths)
        self._load_current_file()

    def sample_batch(self):
        if len(self.file_paths) == 1:
            self.step += 1
            return self.current_reader.sample_batch()
        if self.step >= self.current_reader.num_batches_for_switching():
            self._switch_to_next_file()
            self.step = 0
        self.step += 1
        return self.current_reader.sample_batch()

    def state(self):
        return dict(file_idx=self.current_file_idx, step=self.step, reader_step=self.current_reader.step)

    def restore(self, st):
        self.current_file_idx = st["file_idx"]
        self._load_current_file()
        self.step = st["step"]
        self.current_reader.set_step(st["reader_step"])
