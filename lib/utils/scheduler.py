import math, torch # type: ignore
from builtins import float, int, max # type: ignore


def get_lr_scheduler(config, optimizer, batch_size, mode, max_length, max_tokens):
    warmup_fraction = config.modes[mode].scheduler.warmup_fraction
    tokens_per_step = batch_size * (max_length - 1)
    total_steps = max_tokens // tokens_per_step
    warmup_steps = int(warmup_fraction * total_steps)
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        # Cosine decay
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
