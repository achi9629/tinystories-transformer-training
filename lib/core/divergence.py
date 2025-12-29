
import math
from collections import deque

class DivergenceDetector:
    def __init__(
        self,
        loss_window=50,
        loss_increase_steps=20,
        max_train_valid_gap=0.5,
        max_bad_valids=3,
        ppl_patience_tokens=2_000_000,
    ):
        self.loss_window = loss_window
        self.loss_increase_steps = loss_increase_steps
        self.max_train_valid_gap = max_train_valid_gap
        self.max_bad_valids = max_bad_valids
        self.ppl_patience_tokens = ppl_patience_tokens

        self.train_loss_hist = deque(maxlen=loss_window)
        self.bad_loss_steps = 0

        self.bad_valid_count = 0
        self.best_valid_ppl = float("inf")
        self.best_valid_tokens = 0

    def update_train(self, train_loss):
        self.train_loss_hist.append(train_loss)

        if len(self.train_loss_hist) == self.loss_window:
            if self.train_loss_hist[-1] > self.train_loss_hist[0]:
                self.bad_loss_steps += 1
            else:
                self.bad_loss_steps = 0

        if self.bad_loss_steps >= self.loss_increase_steps:
            return "DIVERGED: train loss increasing consistently"

        return None

    def update_valid(self, train_loss, valid_loss, tokens_seen):
        gap = valid_loss - train_loss
        valid_ppl = math.exp(valid_loss)

        # Train–valid gap check
        if gap > self.max_train_valid_gap:
            self.bad_valid_count += 1
        else:
            self.bad_valid_count = 0

        if self.bad_valid_count >= self.max_bad_valids:
            return "DIVERGED: train-valid gap exploding"

        # PPL improvement check
        if valid_ppl < self.best_valid_ppl:
            self.best_valid_ppl = valid_ppl
            self.best_valid_tokens = tokens_seen
        else:
            if tokens_seen - self.best_valid_tokens > self.ppl_patience_tokens:
                return "STALLED: validation PPL not improving"

        return None
    
# detector = DivergenceDetector()

# # inside training loop
# signal = detector.update_train(train_loss=loss.item())
# if signal:
#     print(signal)
#     break

# signal = detector.update_valid(
#     train_loss=train_loss.item(),
#     valid_loss=valid_loss,
#     tokens_seen=tokens_seen,
# )

# if signal:
#     print(signal)
#     break

