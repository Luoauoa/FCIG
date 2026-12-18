import numpy as np
import torch


class EarlyStopping:
    def __init__(self, patience=10, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        model_to_save = model._orig_mod if hasattr(model, '_orig_mod') else model
        torch.save(model_to_save.state_dict(), path + '/' + 'checkpoint.pth')
        # torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss



def ema_update(updated_value, new_value, decay=0.996, type='model'):
    if type == 'model':
        if decay == 0.0:
            updated_value.load_state_dict(new_value.state_dict())
            return updated_value

        new_state_dict = new_value.state_dict()
        old_state_dict = updated_value.state_dict()
        for key in old_state_dict.keys():
            old_state_dict[key].data.copy_(
                old_state_dict[key].data * decay + new_state_dict[key].data * (1 - decay)
            )
        return updated_value
    else:
        return updated_value * decay + new_value * (1 - decay)

