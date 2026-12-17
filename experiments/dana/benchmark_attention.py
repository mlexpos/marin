# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run 40 Delphi updates with the full optimizer schedule, timing updates 11 through 40."""

import hashlib
import itertools

import jax
import numpy as np
from levanter.main import train_lm
from levanter.trainer import Trainer

from experiments.dana import delphi_train


class BenchmarkTrainer(Trainer):
    def train(self, state, train_loader):
        if int(state.step) or self.num_train_steps <= 40:
            raise ValueError("Use a fresh run ID and the full schedule without --steps")
        elapsed = 0.0
        tokens = 0
        digest = hashlib.sha256()
        for step, batch in enumerate(itertools.islice(train_loader, 40)):
            for leaf in jax.tree.leaves(batch):
                if hasattr(leaf, "dtype"):
                    digest.update(np.asarray(leaf).tobytes())
            info = self.train_step(state, batch)
            state = info.state
            if step >= 10:
                elapsed += info.step_duration
                tokens += batch.tokens.array.size
            print(f"step={step} loss={info.loss:.9f} seconds={info.step_duration:.6f}", flush=True)
            if step == 39:
                print(f"batch_sha256={digest.hexdigest()} tokens_per_second={tokens / elapsed:.1f}")
                return info
        raise RuntimeError("Insufficient data for 40 steps")


if __name__ == "__main__":
    train_lm.Trainer = BenchmarkTrainer
    delphi_train.main()
