import torch


class EarlyStopper:
    """
    Stop training when validation loss hasn’t improved for *patience*
    consecutive epochs by at least *min_delta*.

    Examples
    --------
    stopper = EarlyStopper(patience=8, min_delta=0.001)
    ...
    for epoch in range(1, num_epochs+1):
        ...
        if stopper(val_loss, model, optimizer, path):
            break          # ← training stops here
    """
    def __init__(self, patience=10, min_delta=0.0):
        self.patience  = patience
        self.min_delta = min_delta
        self.best      = float("inf")
        self.counter   = 0

    def __call__(self, val_loss, model, optimizer, ckpt_dir):
        improved = val_loss < self.best - self.min_delta
        if improved:
            self.best = val_loss
            self.counter = 0
            torch.save(
                {"model": model.state_dict(),
                 "optim": optimizer.state_dict(),
                 "val"  : val_loss},
                f"{ckpt_dir}/best.pt"
            )
        else:
            self.counter += 1

        return self.counter >= self.patience