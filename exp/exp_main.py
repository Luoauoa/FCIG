import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from thop import profile

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models.FCIG import Model
from utils.tools import EarlyStopping, ema_update


class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

        _, self.train_loader = self._get_data(flag='train')
        self.vali_data, self.vali_loader = self._get_data(flag='val')
        self.test_data, self.test_loader = self._get_data(flag='test')
        # Preserve the original pre-model batch draw and profiling forward:
        # changing their order changes initialization/training RNG consumption.
        batch_x0, _, batch_x_mark0, _ = next(iter(self.train_loader))
        B, T, V = batch_x0.shape
        L = 1
        self.d_inputs = [T, L, V]
        self.model = self._build_model().to(self.device)

        input = torch.zeros(1, T, V).to(self.device)
        input_mark = torch.zeros(1, T, batch_x_mark0.shape[-1]).to(self.device)
        flops, params = profile(self.model, inputs=(input, input_mark))
        for module in self.model.modules():
            for name in ('total_ops', 'total_params'):
                module._buffers.pop(name, None)
        print('Flops: % .4fG'%(flops / 1e9))
        print('params: % .4fM'% (params / 1e6)) 

    def _build_model(self):
        model = Model(self.args, d_inputs=self.d_inputs).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag, pred_len=None, seed=self.args.random_seed)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _update_model_ema(self, model_pre, model, decay=0.998):
        return ema_update(model_pre, model, decay)

    def _unwrap_model(self, model):
        return model._orig_mod if hasattr(model, '_orig_mod') else model

    def load_checkpoint(self, path):
        state = torch.load(path, map_location=self.device, weights_only=True)
        state = {key: value for key, value in state.items()
                 if key.rsplit('.', 1)[-1] not in ('total_ops', 'total_params')}
        return self._unwrap_model(self.model).load_state_dict(state, strict=True)

    def vali(self, vali_data, vali_loader, criterion, epoch=None, total_epochs=None):
        total_loss = []
        model_pre_was_training = self.model_pre.training
        model_was_training = self.model.training
        self.model_pre.eval()
        self.model.eval()
        iter_count = 0
        time_now = time.time()

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                iter_count += 1
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                outputs = self.model_pre(batch_x, batch_x_mark)
                
                if (i + 1) % 500 == 0:
                    speed = (time.time() - time_now) / iter_count
                    print('\tinference speed: {:.4f}s/iter'.format(speed))
                    iter_count = 0
                    time_now = time.time()

                f_dim = -1 if self.args.features == 'MS' else 0

                pred = outputs[-1][:, -self.args.pred_len:, f_dim:].detach().cpu()
                true = batch_y[:, -self.args.pred_len:, f_dim:].detach().cpu()

                loss = criterion(pred, true)
                total_loss.append(loss)
    
        total_loss = np.mean(total_loss)
        if model_pre_was_training:
            self.model_pre.train()
        if model_was_training:
            self.model.train()
        return total_loss

    def time_freq_loss(self, y_hat, y, alpha_freq):
        fft_hat = torch.fft.rfft(y_hat.float(), dim=1)
        fft_y = torch.fft.rfft(y.float(), dim=1)
        freq_loss = ((fft_hat[:, :, :] - fft_y[:, :, :]).abs()).mean()
        time_loss = (y_hat - y).abs().mean()
        return alpha_freq * freq_loss + (1 - alpha_freq) * time_loss

    def phase_const_loss_train(self, x_y_hat, x_y, p=1):
        """First-order temporal difference loss, including the shared history prefix."""
        if p != 1:
            raise ValueError('The paper uses p=1 temporal differences.')
        if x_y.shape != x_y_hat.shape:
            raise ValueError(f'Difference-loss shape mismatch: {x_y.shape} vs {x_y_hat.shape}')
        dy = x_y[:, 1:, :] - x_y[:, :-1, :]
        dy_hat = x_y_hat[:, 1:, :] - x_y_hat[:, :-1, :]
        return (dy_hat - dy).abs().mean()

    def train(self, setting):
        path = self.args.output_dir
        if not os.path.exists(path):
            os.makedirs(path)
        history = []
        time_now = time.time()

        train_steps = len(self.train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion_val = nn.MSELoss()
        criterion_val2 = nn.L1Loss()

        scheduler = torch.optim.lr_scheduler.StepLR(model_optim, step_size=2, gamma=self.args.gamma)
       
        if self.args.compile:
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead")
                print("Model compiled successfully with torch.compile")
            except RuntimeError as exc:
                print(f"torch.compile unavailable: {exc}; continuing without compilation")

        self.model.train()
        self.model_pre = copy.deepcopy(self._unwrap_model(self.model)).requires_grad_(False)
        snapshot_epochs = set(getattr(self.args, 'snapshot_epochs', []))
        if any(epoch < 0 or epoch > self.args.train_epochs for epoch in snapshot_epochs):
            raise ValueError(
                f'snapshot_epochs must lie in [0, {self.args.train_epochs}], got '
                f'{sorted(snapshot_epochs)}')
        stop_after_epoch = int(getattr(self.args, 'stop_after_epoch', 0))
        if stop_after_epoch < 0 or stop_after_epoch > self.args.train_epochs:
            raise ValueError(
                f'stop_after_epoch must lie in [0, {self.args.train_epochs}], got '
                f'{stop_after_epoch}')
        fixed_phase = getattr(self.args, 'fixed_optimization_phase', None)
        if self.args.alter and fixed_phase:
            raise ValueError('fixed_optimization_phase cannot be combined with alter=1')
        saved_snapshots = set()
        if 0 in snapshot_epochs:
            snapshot_path = os.path.join(path, 'checkpoint_epoch_000.pth')
            torch.save(self.model_pre.state_dict(), snapshot_path)
            saved_snapshots.add(0)
            print(f'Saved training snapshot: {snapshot_path}')

        for epoch in range(self.args.train_epochs):
            
            if fixed_phase:
                train_physics = fixed_phase == 'koopman'
                label = 'Koopman matrix' if train_physics else 'representation'
                print(f"Epoch {epoch + 1}: Fixed phase - Optimizing {label} through Koopman loss")
                self._unwrap_model(self.model).set_train_physics(train_physics)
            elif self.args.alter:
                if epoch % 2 == 0:
                    print(f"Epoch {epoch + 1}: Phase B - Training Koopman Matrix (Freeze CNN Targets)")
                    self._unwrap_model(self.model).set_train_physics(True)
                else:
                    print(f"Epoch {epoch + 1}: Phase A - Training CNN (Freeze Koopman Matrix)")
                    self._unwrap_model(self.model).set_train_physics(False)

            iter_count = 0
            train_loss = []

            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(self.train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                    outputs, _, loss_p = self.model(batch_x, batch_x_mark, True)
                    n = len(outputs)
                    k = self.args.pred_len // n
                    f_dim = -1 if self.args.features == 'MS' else 0

                    loss = 0.
                    beta = self.args.beta_jacob
                    warmup_weight = min(1.0, epoch / self.args.curr_epoch) if self.args.curr_epoch > 0 else 1
                    for j in range(n):
                        loss += (1 - beta) / (j + 1) * self.time_freq_loss(outputs[j][:, :(j + 1) * k, f_dim:], batch_y[:, :(j + 1) * k, f_dim:], self.args.alpha_freq)
                        x_y_hat = torch.cat([batch_x[:, -48:, f_dim:], outputs[j][:, :(j + 1) * k, f_dim:]], dim=1)
                        x_y = torch.cat([batch_x[:, -48:, f_dim:], batch_y[:, :(j + 1) * k, f_dim:]], dim=1)
                        loss += beta / (j + 1) * self.phase_const_loss_train(x_y_hat, x_y, p=1)
                        loss += self.args.koopman_loss_weight * warmup_weight * loss_p[j] 
                    train_loss.append(loss.item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._unwrap_model(self.model).parameters(), max_norm=10.0)
                model_optim.step()
                with torch.no_grad():
                    self.model_pre = self._update_model_ema(
                        self.model_pre, self._unwrap_model(self.model), decay=self.args.r_ema)

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

            
            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.mean(train_loss)
            vali_loss = self.vali(self.vali_data, self.vali_loader, criterion_val2, epoch=epoch, total_epochs=self.args.train_epochs)
            test_loss = self.vali(self.test_data, self.test_loader, criterion_val, epoch=epoch, total_epochs=self.args.train_epochs)
            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(epoch + 1, \
                train_steps, train_loss, vali_loss, test_loss))
            completed_epoch = epoch + 1
            if completed_epoch in snapshot_epochs:
                snapshot_path = os.path.join(
                    path, f'checkpoint_epoch_{completed_epoch:03d}.pth')
                torch.save(self.model_pre.state_dict(), snapshot_path)
                saved_snapshots.add(completed_epoch)
                print(f'Saved training snapshot: {snapshot_path}')
            early_stopping(vali_loss, self.model_pre, path)
            if early_stopping.counter == 0:
                self.best_epoch = completed_epoch
            history.append({
                'epoch': completed_epoch,
                'train_loss': float(train_loss),
                'validation_mae': float(vali_loss),
                'online_test_mse_batch_mean': float(test_loss),
                'learning_rate': float(model_optim.param_groups[0]['lr']),
                'best_epoch': self.best_epoch,
            })
            with open(os.path.join(path, 'history.json'), 'w') as handle:
                json.dump(history, handle, indent=2)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if stop_after_epoch and completed_epoch >= stop_after_epoch:
                print(f'Stopping after requested epoch {completed_epoch}')
                break

            scheduler.step()
            print('Updating learning rate to {:.6f}'.format(scheduler.get_last_lr()[0]))

        missing_snapshots = snapshot_epochs - saved_snapshots
        if missing_snapshots:
            raise RuntimeError(
                f'Training ended before snapshots {sorted(missing_snapshots)} were saved')
    
        best_model_path = path + '/' + 'checkpoint.pth'
        self.load_checkpoint(best_model_path)

        return self.model

    def test(self, setting=None, checkpoint=None):
        """Evaluate the final head on all test windows in standardized space."""
        if checkpoint is not None:
            self.load_checkpoint(checkpoint)
            print(f'Loaded checkpoint: {checkpoint}')
            history_path = os.path.join(os.path.dirname(checkpoint), 'history.json')
            if os.path.basename(checkpoint) == 'checkpoint.pth' and os.path.isfile(history_path):
                with open(history_path) as handle:
                    history = json.load(handle)
                if history:
                    self.best_epoch = history[-1].get('best_epoch')

        all_preds, all_trues = [], []
        collect_arrays = bool(self.args.save_test_arrays or self.args.eval_geometry)
        absolute_error_sum = 0.0
        squared_error_sum = 0.0
        num_elements = 0
        num_windows = 0
        geometry_reps = {}
        if self.args.eval_geometry:
            from utils.geometry_eval import (
                compute_geometry_metrics, get_geometry_modes,
                get_geometry_mode_source, get_metric_representation,
                print_geometry_metrics,
            )
            modes = get_geometry_modes(self.args.d_layers, self.args.geometry_ltc_mode)
            geometry_reps = {mode: [] for mode in modes}

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(self.test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                if self.args.eval_geometry:
                    outputs, reps, _, latents = self.model(
                        batch_x, batch_x_mark, return_rep=True, return_latents=True)
                    for mode in modes:
                        geometry_reps[mode].append(get_metric_representation(
                            latents[get_geometry_mode_source(mode, len(latents))], mode))
                else:
                    outputs, reps, _ = self.model(batch_x, batch_x_mark, return_rep=True)

                f_dim = -1 if self.args.features == 'MS' else 0
                pred = outputs[-1][:, -self.args.pred_len:, f_dim:].detach().cpu().numpy()
                true = batch_y[:, -self.args.pred_len:, f_dim:].detach().cpu().numpy()
                error = pred - true
                absolute_error_sum += float(np.sum(np.abs(error), dtype=np.float64))
                squared_error_sum += float(np.sum(error ** 2, dtype=np.float64))
                num_elements += error.size
                num_windows += len(pred)
                if self.args.save_test_arrays:
                    all_preds.append(pred)
                if collect_arrays:
                    all_trues.append(true)
                if self.args.plot and i == 0:
                    import matplotlib
                    matplotlib.use('Agg')
                    import matplotlib.pyplot as plt
                    fig, ax = plt.subplots(figsize=(9, 3))
                    ax.plot(true[0, :, -1], label='Target')
                    ax.plot(pred[0, :, -1], label='Forecast')
                    ax.legend()
                    fig.tight_layout()
                    fig.savefig(os.path.join(self.args.output_dir, 'forecast.pdf'))
                    plt.close(fig)

        # Weight every forecast element equally, including the final partial batch.
        # Float64 summation bounds memory and avoids batch-mean weighting bias.
        mae = absolute_error_sum / num_elements
        mse = squared_error_sum / num_elements
        results = {
            'mse': mse, 'mae': mae, 'rmse': float(np.sqrt(mse)),
            'sample_count': num_windows, 'num_elements': num_elements,
            'best_epoch': getattr(self, 'best_epoch', None),
        }
        print(f'mse:{mse}, mae:{mae}')
        preds = np.concatenate(all_preds, axis=0) if self.args.save_test_arrays else None
        if collect_arrays:
            trues = np.concatenate(all_trues, axis=0)
        if self.args.eval_geometry:
            geometry_reps = {key: np.concatenate(value, axis=0) for key, value in geometry_reps.items()}
            geometry = compute_geometry_metrics(preds, trues, geometry_reps, self.args)
            print_geometry_metrics(geometry)
            results['geometry'] = geometry
        with open(os.path.join(self.args.output_dir, 'metrics.json'), 'w') as handle:
            json.dump(results, handle, indent=2, default=lambda value: value.item())
        if self.args.save_test_arrays:
            np.savez(os.path.join(self.args.output_dir, 'predictions.npz'), pred=preds, true=trues)
        return results

