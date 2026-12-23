"""Causal WaveNet and per-second autoregressive WaveNet for HR estimation.

Every second the autoregressive model feeds back three streams:
    HR     1 ch  @ 1 Hz  (tiled to 25 Hz)
    PPG    3 ch  @ 25 Hz (predicted clean PPG waveform)
    hidden 16 ch @ 25 Hz (last 25 samples of the 16-D skip features)
giving a 20-channel recurrent state.  The HR head is biased to start at
100 bpm so the model can be trained from scratch in a realistic range.
"""

from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F


def Conv1d(*args, **kwargs):
    layer = nn.Conv1d(*args, **kwargs)
    nn.init.kaiming_normal_(layer.weight)
    return layer


class CausalConv1d(nn.Module):
    def __init__(self, in_size, out_size, kernel_size, dilation=1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_size, out_size, kernel_size,
                               padding=self.pad, dilation=dilation)

    def forward(self, x):
        x = self.conv1(x)
        x = x[..., :-self.pad]
        return x


class CausalResidualBlock(nn.Module):
    def __init__(self, residual_channels, dilation):
        super().__init__()
        self.dilated_conv = CausalConv1d(
            residual_channels, 2 * residual_channels, 3, dilation=dilation
        )
        self.output_projection = Conv1d(
            residual_channels, 2 * residual_channels, 1
        )

    def forward(self, x):
        y = self.dilated_conv(x)
        gate, filt = torch.chunk(y, 2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filt)
        y = self.output_projection(y)
        residual, skip = torch.chunk(y, 2, dim=1)
        return (x + residual) / sqrt(2.0), skip


class WaveNet(nn.Module):
    def __init__(self, in_channels=57, out_channels=3, residual_channels=48,
                 residual_layers=24, dilation_cycle_length=8, sr=25,
                 hr_bias=100.0, use_bin=False, n_bins=8):
        super().__init__()
        self.use_bin = use_bin
        self.n_bins = n_bins
        self.input_projection = Conv1d(in_channels, residual_channels, 1)
        self.residual_layers = nn.ModuleList([
            CausalResidualBlock(residual_channels,
                                2 ** (i % dilation_cycle_length))
            for i in range(residual_layers)
        ])
        self.skip_projection = Conv1d(residual_channels // 3,
                                      residual_channels // 3, 1)
        self.skip_projection_ppg = Conv1d(residual_channels // 3,
                                          out_channels, 1)
        self.max_pool = nn.AvgPool1d(kernel_size=sr, stride=sr, padding=0)
        self.output_projection = Conv1d(residual_channels // 3, 1, 1)
        # initialise the HR head around hr_bias for from-scratch training
        nn.init.zeros_(self.output_projection.weight)
        nn.init.constant_(self.output_projection.bias, hr_bias)
        if use_bin:
            # 8-class HR-bin probability head, fed back like the PPG head
            self.bin_projection = Conv1d(residual_channels, n_bins, 1)
            self.bin_pool = nn.AvgPool1d(kernel_size=sr, stride=sr, padding=0)

    def forward(self, x):
        # x: (N, C, L) at 25 Hz
        x = F.relu(self.input_projection(x))
        skip = None
        for layer in self.residual_layers:
            x, skip_connection = layer(x)
            skip = skip_connection if skip is None else skip_connection + skip
        x = skip / sqrt(len(self.residual_layers))
        N, C, L = x.shape

        ppg = self.skip_projection_ppg(x[:, 2 * C // 3:, :])
        hidden = x[:, C // 3:2 * C // 3, :]
        y = F.relu(self.skip_projection(x[:, :C // 3, :]))
        y = self.max_pool(y)
        hr = self.output_projection(y)
        if self.use_bin:
            bin_logits = self.bin_pool(self.bin_projection(x))  # (N,8,L/sr)
            bin_prob = torch.softmax(bin_logits, dim=1)
            return hr, ppg, hidden, bin_prob, bin_logits
        return hr, ppg, hidden


def init_bin_sequence(hr_init, length, bin_min=60.0, bin_width=20.0,
                      n_bins=8):
    """One-hot prior for the HR-bin feedback buffer.

    hr_init : (B,) initial HR in bpm; length : L*25.
    Returns (B, n_bins, length).
    """
    B = hr_init.shape[0]
    idx = torch.clamp(((hr_init - bin_min) / bin_width).long(), 0, n_bins - 1)
    seq = torch.zeros(B, n_bins, length, device=hr_init.device)
    seq.scatter_(1, idx.view(B, 1, 1).expand(B, 1, length), 1.0)
    return seq


class CNN_Autoregressive(nn.Module):
    def __init__(self, in_channels=57, out_channels=3, residual_channels=48,
                 residual_layers=24, dilation_cycle_length=8,
                 window_size=350, step_size=25, hr_bias=100.0,
                 detach_feedback=False, use_bin=False, n_bins=8,
                 use_ppg_feedback=True):
        super().__init__()
        self.window_size = window_size
        self.step_size = step_size
        self.detach_feedback = detach_feedback
        self.use_ppg_feedback = use_ppg_feedback
        self.use_bin = use_bin
        self.n_bins = n_bins
        self.wavenet = WaveNet(
            in_channels=in_channels, out_channels=out_channels,
            residual_channels=residual_channels,
            residual_layers=residual_layers,
            dilation_cycle_length=dilation_cycle_length,
            hr_bias=hr_bias, use_bin=use_bin, n_bins=n_bins,
        )

    def forward(self, input_sequence, hr_sequence, ppg_sequence,
                hidden_sequence, bin_sequence=None):
        # input_sequence : (N, 37, L*25)
        # hr_sequence    : (N, 1, L*25)  initial HR (raw bpm) everywhere
        # ppg_sequence   : (N, 3, L*25)  zeros
        # hidden_sequence: (N, 16, L*25) zeros
        # bin_sequence   : (N, 8, L*25)  initial bin prior, then feedback
        output_hr = []
        output_ppg = []
        output_bin = []
        N, C, L = input_sequence.shape
        for end_time in range(self.step_size, L + self.step_size,
                              self.step_size):
            a = max(end_time - self.window_size, 0)
            parts = [
                input_sequence[:, :, a:end_time],
                (hr_sequence[:, :, a:end_time] - 120.0) / 120.0,
                ppg_sequence[:, :, a:end_time],
                hidden_sequence[:, :, a:end_time],
            ]
            if self.use_bin:
                parts.append(bin_sequence[:, :, a:end_time])
            x = torch.cat(parts, dim=1)

            if self.use_bin:
                hr, ppg, hidden, bin_prob, bin_logits = self.wavenet(x)
                output_bin.append(bin_logits[:, :, -1:])
            else:
                hr, ppg, hidden = self.wavenet(x)
            output_hr.append(hr[:, :, -self.step_size // 25:])
            output_ppg.append(ppg[:, :, -self.step_size:])
            if end_time < L:
                # clamp only the fed-back values; the loss path stays raw.
                hr_fb = hr[:, :, -1:].clamp(30.0, 230.0)
                if self.use_ppg_feedback:
                    ppg_fb = ppg[:, :, -self.step_size:].clamp(-10.0, 10.0)
                else:
                    ppg_fb = torch.zeros_like(ppg[:, :, -self.step_size:])
                hid_fb = hidden[:, :, -self.step_size:].clamp(-10.0, 10.0)
                if self.detach_feedback:
                    hr_fb, ppg_fb, hid_fb = (
                        hr_fb.detach(), ppg_fb.detach(), hid_fb.detach()
                    )
                hr_sequence[:, :, end_time:end_time + self.step_size] = \
                    hr_fb.expand(N, 1, 25)
                ppg_sequence[:, :, end_time:end_time + self.step_size] = ppg_fb
                hidden_sequence[:, :, end_time:end_time + self.step_size] = hid_fb
                if self.use_bin:
                    bin_fb = bin_prob[:, :, -1:]
                    if self.detach_feedback:
                        bin_fb = bin_fb.detach()
                    bin_sequence[:, :, end_time:end_time + self.step_size] = \
                        bin_fb.expand(N, self.n_bins, 25)

        pred_hr = torch.cat(output_hr, dim=2)[:, 0, :]
        pred_ppg = torch.cat(output_ppg, dim=2)
        if self.use_bin:
            pred_bin = torch.cat(output_bin, dim=2)  # (N,8,L) logits
            return pred_ppg, pred_hr, pred_bin
        return pred_ppg, pred_hr
