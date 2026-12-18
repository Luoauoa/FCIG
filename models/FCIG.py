"""FCIG with explicit choices for the components used in the paper.

Inputs use [batch, time, variate]; block states use [batch * variate,
coordinate, time]. Dataset configurations select components without separate
model implementations. Module names and construction order retain checkpoint
and random-initialization compatibility with the research implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.RevIN import RevIN

__all__ = ['Model']


class Model(nn.Module):
    def __init__(self, configs, d_inputs, pe='zeros', learn_pe=True):
        super().__init__()
        self.rev_in = configs.revin
        self.pred_len = configs.pred_len
        self.L = configs.level_dim
        self.train_physics = False
        self.forecast_form = getattr(configs, 'forecast_form', 'absolute')
        if self.rev_in:
            self.revin_layer = RevIN(self.pred_len, d_inputs[-1], affine=True,
                                     subtract_last=False)
        self.decoder = Decoder(
            configs, d_inputs, self.pred_len, n_c=configs.d_layers,
            d_ff=configs.d_ff, dropout=configs.dropout, pe=configs.pe,
            exv_use=configs.exv_use,
        )

    def set_train_physics(self, train_physics):
        self.train_physics = train_physics
        self.decoder.set_train_physics(train_physics)

    def forward(self, x, x_mark=None, return_rep=False, return_latents=False):
        if self.rev_in:
            x = self.revin_layer(x, 'norm')
        result = self.decoder(x, x_mark, return_rep, return_latents)
        if return_rep and return_latents:
            ys, reps, k_loss, latents = result
        elif return_rep:
            ys, reps, k_loss = result
        else:
            ys = result

        if self.forecast_form != 'absolute':
            x_last = x[:, -1:, :]
            if self.forecast_form == 'residual':
                ys = [x_last + y for y in ys]
            elif self.forecast_form == 'cum_delta':
                ys = [x_last + torch.cumsum(y, dim=1) for y in ys]
            else:
                raise ValueError(f'Unsupported forecast_form: {self.forecast_form}')
        if self.rev_in:
            yp = [self.revin_layer(y, 'denorm') for y in ys[:-1]]
            yp.append(self.revin_layer(ys[-1], 'denorm', hoc=True))
        else:
            yp = ys
        if return_rep and return_latents:
            return yp, reps, k_loss, latents
        if return_rep:
            return yp, reps, k_loss
        return yp


class Decoder(nn.Module):
    def __init__(self, configs, d_inputs, d_pred, n_c=2, d_ff=256,
                 dropout=0., pe=False, exv_use=0):
        super().__init__()
        self.receiver = DecoderBlock(
            configs, d_ff, d_inputs[0], d_pred, n_c, drop_ff=dropout,
            n_vars=d_inputs[-1],
        )
        self.d_inputs = d_inputs
        self.pred_len = d_pred
        self.pe = pe
        # Retained even when disabled: its initialization affects the RNG state.
        W_pos = torch.empty((d_inputs[0], d_inputs[-1]))
        nn.init.uniform_(W_pos, -0.02, 0.02)
        self.embedding = nn.Parameter(W_pos)
        self.exv_use = exv_use
        if exv_use:
            self.fea_proj = nn.Sequential(
                nn.Linear(4, 16, bias=False),
                nn.Linear(16, d_inputs[-1], bias=False),
            )
            self.calendar_gate = nn.Parameter(torch.ones(1, 1, d_inputs[-1]) * 0.5)

    def set_train_physics(self, train_physics):
        self.receiver.set_train_physics(train_physics)

    def forward(self, x, x_mark=None, return_rep=False, return_latents=False):
        if self.pe:
            x = x + self.embedding
        if x_mark is not None and self.exv_use:
            x = x + self.fea_proj(x_mark) * self.calendar_gate
        result = self.receiver(x.transpose(1, 2), x_mark, return_rep, return_latents)
        if return_rep and return_latents:
            ys, reps, k_loss, latents = result
        elif return_rep:
            ys, reps, k_loss = result
        else:
            ys = result
        ys = [y.transpose(-1, -2) for y in ys]
        if return_rep and return_latents:
            return ys, reps, k_loss, latents
        if return_rep:
            return ys, reps, k_loss
        return ys


class DecoderBlock(nn.Module):
    def __init__(self, configs, d_ff, d_in, d_out, n_c=2, drop_ff=0.,
                 n_vars=None):
        super().__init__()
        if n_c < 1 or d_out % n_c:
            raise ValueError('pred_len must be divisible by the number of BDO blocks')
        self.pred_base = d_out // n_c
        self.n_c = n_c
        self.d_in = d_in
        self.cascade = nn.ModuleList([
            ForeBlock(configs, d_in, self.pred_base, d_ff, drop_ff, n_vars)
        ])
        for i in range(1, n_c):
            self.cascade.append(MidBlock(
                configs, d_in + self.pred_base * i,
                self.pred_base * (i + 1), d_ff, drop_ff, n_vars,
            ))

    def set_train_physics(self, train_physics):
        for layer in self.cascade:
            layer.set_train_physics(train_physics)

    def forward(self, x0, x_mark=None, return_rep=False, return_latents=False):
        out, reps, k_losses, latents = [], [], [], []
        x_k, rep = x0, None
        for k, layer in enumerate(self.cascade):
            result = layer(x_k, x_mark, rep, return_latent=return_latents)
            if return_latents:
                y_k, rep, k_loss, latent = result
            else:
                y_k, rep, k_loss = result
            out.append(y_k)
            if return_rep:
                reps.append(rep)
                k_losses.append(k_loss)
                if return_latents:
                    latents.append(latent)
            if k < self.n_c - 1:
                x_k = torch.cat([x0, y_k * 1.0], dim=-1)
        if return_rep and return_latents:
            return out, reps, k_losses, latents
        if return_rep:
            return out, reps, k_losses
        return out


class CausalConv1d(nn.Module):
    """Left-replicated, unit-dilation convolution used by the MidBlock.

    The original MidBlock did not apply its second dilation argument; paper
    reproduction therefore uses dilation 1 explicitly.
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.pad_size = kernel_size - 1
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              bias=False, padding='valid')
        nn.init.orthogonal_(self.conv.weight)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad_size, 0), mode='replicate'))


class ResidualCausalBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilation, norm='channel_layernorm'):
        super().__init__()
        self.pad_size = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size,
                              dilation=dilation, padding='valid', bias=False)
        self.gelu = nn.GELU(approximate='tanh')
        self.norm_type = norm
        if norm == 'channel_layernorm':
            self.norm = nn.LayerNorm(channels)
        elif norm == 'window_groupnorm':
            self.norm = nn.GroupNorm(num_groups=1, num_channels=channels)
        else:
            raise ValueError(f'Unknown encoder_norm: {norm}')

    def forward(self, x):
        out = self.gelu(self.conv(F.pad(x, (self.pad_size, 0), mode='replicate')))
        if self.norm_type == 'channel_layernorm':
            out = self.norm(out.transpose(-1, -2)).transpose(-1, -2)
        else:
            # This variant normalizes across channels AND the observed window.
            out = self.norm(out)
        return out + x


class CausalConv1dStack(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 dilation_base=2, num_layers=4, norm='channel_layernorm',
                 width_factor=1):
        super().__init__()
        if width_factor not in (1, 2):
            raise ValueError('encoder_width_factor must be 1 or 2')
        width = out_channels * width_factor
        self.input_proj = nn.Conv1d(in_channels, width, kernel_size=1)
        self.layers = nn.ModuleList([
            ResidualCausalBlock(width, kernel_size, dilation_base ** i, norm)
            for i in range(num_layers)
        ])
        self.final_proj = nn.Conv1d(width, out_channels, kernel_size=1, bias=False)
        nn.init.orthogonal_(self.final_proj.weight)

    def forward(self, x):
        x = self.input_proj(x)
        for layer in self.layers:
            x = layer(x)
        return self.final_proj(x)


def _koopman_loss(z, matrix, train_physics, stride):
    """One- and two-step KAR, preserving the original detach semantics.

    Operator phases detach the target states only. The training loop controls
    which parameters are updated; this function does not freeze the encoder.
    """
    z = z[:, :, ::stride]
    z_t, z_n, z_nn = z[:, :, :-1], z[:, :, 1:], z[:, :, 2:]
    if train_physics:
        K = matrix
        z_n, z_nn = z_n.detach(), z_nn.detach()
    else:
        K = matrix.detach()
    pred_n = torch.einsum('ij,bjk->bik', K, z_t)
    pred_nn = torch.einsum('ij,bjk->bik', K, pred_n[:, :, :-1])
    return (F.mse_loss(pred_n, z_n) + F.mse_loss(pred_nn, z_nn)) / 2


def _koopman_rollout(matrix, z0, pred_len):
    K_h, powers = matrix, []
    for _ in range(pred_len):
        powers.append(K_h)
        K_h = torch.matmul(matrix, K_h)
    return torch.einsum('hij,bj->bih', torch.stack(powers, dim=0), z0)


class ForeBlock(nn.Module):
    def __init__(self, configs, d_in, d_out, d_ff, drop_ff=0., n_vars=None):
        super().__init__()
        self.R = configs.dim_conv[0]
        self.d_out = self.pred_len = d_out
        self.n_vars = n_vars
        self.train_physics = False
        self.compr = getattr(configs, 'compress', 0)
        self.koopman_stride = getattr(configs, 'koopman_stride', [1, 1])[0]
        self.use_rollout_decoder = getattr(configs, 'use_rollout_decoder', False)
        self.rollout_mode = getattr(configs, 'rollout_mode', 'direct')
        if self.rollout_mode not in ('direct', 'rollout'):
            raise ValueError(f'Unknown rollout_mode: {self.rollout_mode}')
        if self.rollout_mode == 'rollout' and not self.use_rollout_decoder:
            raise ValueError('rollout_mode=rollout requires use_rollout_decoder=True')
        width_factor = getattr(configs, 'encoder_width_factor', 1)
        self.conv = CausalConv1dStack(
            1, self.R, configs.kernel_conv[0], configs.dial_conv[0],
            configs.layer_conv, getattr(configs, 'encoder_norm', 'channel_layernorm'),
            width_factor,
        )
        if width_factor == 2:
            # Kept for module compatibility; the paper ForeBlock does not use it.
            self.norm = nn.RMSNorm(d_ff, elementwise_affine=False)
        self.w_koop = nn.Parameter(torch.empty(self.R, self.R))
        nn.init.orthogonal_(self.w_koop)
        if self.compr:
            self.v_c = getattr(configs, 'compression_dim', 16)
            self.compressor = nn.Parameter(torch.empty(n_vars, self.v_c))
            nn.init.orthogonal_(self.compressor)
            self.expander = nn.Conv1d(1, self.R, kernel_size=1)
        self.bottom = nn.Sequential(nn.Linear(d_in, d_ff * 2), nn.GLU())
        activation = getattr(configs, 'fore_activation', 'tanh')
        if activation not in ('tanh', 'gelu'):
            raise ValueError(f'Unknown fore_activation: {activation}')
        self.MLP = nn.Sequential(
            nn.Linear(d_ff, d_ff, bias=False),
            nn.Tanh() if activation == 'tanh' else nn.GELU(),
            nn.Dropout(drop_ff),
        )
        self.head = nn.Linear(d_ff, d_out)
        self.w_r = nn.Linear(self.R, 1, bias=False)
        if self.use_rollout_decoder:
            # Also retained in direct mode for original initialization parity.
            self.rollout_decoder = nn.Sequential(
                nn.Conv1d(self.R, self.R, kernel_size=1), nn.GELU(),
                nn.Conv1d(self.R, 1, kernel_size=1),
            )

    def set_train_physics(self, train_physics):
        self.train_physics = train_physics

    def _calculate_koopman_loss(self, x_):
        return _koopman_loss(x_, self.w_koop, self.train_physics, self.koopman_stride)

    def _koopman_rollout(self, z0, pred_len):
        return _koopman_rollout(self.w_koop, z0, pred_len)

    def _decode_rollout_forecast(self, x_lat, b, v_eff, w_c=None):
        if w_c is not None:
            raise ValueError('Compressed Koopman rollout is not a supported paper configuration')
        z_roll = self._koopman_rollout(x_lat[:, :, -1], self.pred_len)
        y_roll = self.rollout_decoder(z_roll).squeeze(1).view(b, v_eff, self.pred_len)
        return y_roll, z_roll

    def forward(self, x, x_mark=None, rep=None, return_latent=False):
        b, v, t = x.shape
        w_c, v_eff = None, v
        if self.compr:
            w_c, v_eff = self.compressor, self.v_c
            x_s = torch.einsum('ij,bit->bjt', w_c, x)
            x_s = x_s.reshape(-1, t).unsqueeze(-2)
        else:
            x_s = x.reshape(-1, t).unsqueeze(-2)
        x_lat = self.conv(x_s)
        koopman_loss = self._calculate_koopman_loss(x_lat)
        rollout_output, z_roll = None, None
        if self.use_rollout_decoder and (self.rollout_mode == 'rollout' or return_latent):
            rollout_output, z_roll = self._decode_rollout_forecast(x_lat, b, v_eff, w_c)
        if self.compr:
            x_ = x_lat.reshape(b, v_eff, self.R, -1)
            x_ = torch.einsum('ij,birt->bjrt', w_c.T, x_).reshape(-1, self.R, t)
            x_ = x_ + self.expander(x.reshape(-1, t).unsqueeze(1))
        else:
            x_ = x_lat
        rep_forecast = self.MLP(self.bottom(x_))
        prediction = self.head(rep_forecast)
        direct_output = self.w_r(prediction.transpose(-2, -1)).view(b, -1, self.d_out)
        output = rollout_output if self.rollout_mode == 'rollout' else direct_output
        if return_latent:
            # Historical analysis uses the expanded states for compressed models.
            # KAR itself is computed on x_lat, before this expansion.
            v_out = x_.shape[0] // b
            latent = {
                'koopman_state': x_.view(b, v_out, self.R, t),
                'forecast_rep': rep_forecast.view(b, v_out, self.R, -1),
            }
            if self.use_rollout_decoder:
                latent.update(direct_output=direct_output,
                              rollout_output=rollout_output, z_roll=z_roll)
            return output, rep_forecast, koopman_loss, latent
        return output, rep_forecast, koopman_loss


class MidBlock(nn.Module):
    def __init__(self, configs, d_in, d_out, d_ff, drop_ff=0., n_vars=None):
        super().__init__()
        self.r = configs.dim_conv[1]
        self.dim, self.tao = configs.kernel_conv[1], 1
        self.d_out = self.pred_len = d_out
        self.n_vars = n_vars
        self.train_physics = False
        self.koopman_stride = getattr(configs, 'koopman_stride', [1, 1])[1]
        self.cross_block_skip = getattr(configs, 'cross_block_skip', False)
        self.mid_head = getattr(configs, 'mid_head', 'plain')
        self.mid_encoder = getattr(configs, 'mid_encoder', 'linear')
        self.use_rollout_decoder = getattr(configs, 'use_rollout_decoder', False)
        self.rollout_mode = getattr(configs, 'rollout_mode', 'direct')
        depth = getattr(configs, 'mid_head_depth', 1)
        if self.mid_head not in ('plain', 'residual_rms') or depth not in (1, 2):
            raise ValueError('Unsupported MidBlock head or depth')
        if self.mid_head == 'residual_rms':
            self.norm = nn.RMSNorm(d_ff, elementwise_affine=True)

        if self.mid_encoder == 'linear':
            conv = CausalConv1d(1, self.r, self.dim)
            # Preserve original checkpoint keys for both single-conv variants.
            self.conv = conv if self.mid_head == 'plain' else nn.Sequential(conv)
        elif self.mid_encoder in ('factorized_linear', 'nonlinear'):
            layers = [CausalConv1d(1, self.r * 2, self.dim)]
            if self.mid_encoder == 'nonlinear':
                layers.append(nn.GELU())
            layers.append(nn.Conv1d(self.r * 2, self.r, kernel_size=1, bias=False))
            self.conv = nn.Sequential(*layers)
        else:
            raise ValueError(f'Unknown mid_encoder: {self.mid_encoder}')
        self.w_koop = nn.Parameter(torch.empty(self.r, self.r))
        nn.init.xavier_uniform_(self.w_koop)
        self.bottom = nn.Sequential(nn.Linear(d_in, d_ff))
        if depth == 2:
            layers = [nn.Linear(d_ff, d_ff, bias=False), nn.Dropout(drop_ff),
                      nn.Linear(d_ff, d_ff, bias=False), nn.GELU()]
        else:
            layers = [nn.Linear(d_ff, d_ff, bias=False), nn.GELU()]
        if self.mid_head == 'residual_rms':
            layers.append(nn.Dropout(drop_ff))
        self.MLP = nn.Sequential(*layers)
        self.head = nn.Linear(d_ff, d_out)
        self.w_r = nn.Linear(self.r, 1, bias=False)
        if self.use_rollout_decoder:
            self.rollout_decoder = nn.Conv1d(self.r, 1, kernel_size=1)
        if self.mid_head == 'residual_rms':
            self.drop = nn.Dropout(0.1)

    def set_train_physics(self, train_physics):
        self.train_physics = train_physics

    def _calculate_koopman_loss(self, x_):
        return _koopman_loss(x_, self.w_koop, self.train_physics, self.koopman_stride)

    def _koopman_rollout(self, z0, pred_len):
        return _koopman_rollout(self.w_koop, z0, pred_len)

    def _decode_rollout_forecast(self, x_lat, b, v):
        z_roll = self._koopman_rollout(x_lat[:, :, -1], self.pred_len)
        y_roll = self.rollout_decoder(z_roll).squeeze(1)
        return y_roll.view(b, v, self.pred_len), z_roll

    def forward(self, x, x_mark=None, rep_prev=None, return_latent=False):
        b, v, t = x.shape
        x_s = self.conv(x.reshape(b * v, t).unsqueeze(-2))
        koopman_loss = self._calculate_koopman_loss(x_s)
        rollout_output, z_roll = None, None
        if self.use_rollout_decoder and (self.rollout_mode == 'rollout' or return_latent):
            rollout_output, z_roll = self._decode_rollout_forecast(x_s, b, v)
        highway = self.bottom(x_s)
        if self.cross_block_skip and rep_prev is not None:
            highway = highway + rep_prev
        if self.mid_head == 'residual_rms':
            transformed = self.MLP(self.norm(highway))
            if self.mid_encoder == 'linear':
                rep_final = self.drop(transformed) + highway
            else:
                rep_final = highway + self.drop(transformed)
        else:
            rep_final = self.MLP(highway)
        prediction = self.head(rep_final).transpose(-1, -2)
        direct_output = self.w_r(prediction).reshape(b, v, -1)
        output = rollout_output if self.rollout_mode == 'rollout' else direct_output
        if return_latent:
            latent = {
                'koopman_state': x_s.view(b, v, self.r, t),
                'forecast_rep': rep_final.view(b, v, self.r, -1),
            }
            if self.use_rollout_decoder:
                latent.update(direct_output=direct_output,
                              rollout_output=rollout_output, z_roll=z_roll)
            return output, rep_final, koopman_loss, latent
        return output, rep_final, koopman_loss
