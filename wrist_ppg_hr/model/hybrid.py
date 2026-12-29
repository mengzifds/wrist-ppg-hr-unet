"""Hybrid WESAD model: spectral limited-D2 U-Net + continuous 2 s BVP CNN-LSTM branch."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .spectral_unet import FreqUNet


class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, stride=1, dilation=1, bias=True):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, k, stride=stride,
                              dilation=dilation, bias=bias)

    def forward(self, x):
        if self.pad:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class ContinuousBVPBranch(nn.Module):
    """Continuous 25 Hz BVP stream -> 5 Hz causal CNN -> aligned 2 s frames -> LSTM.

    Frame k (2 s grid) feature is sampled at raw time 2k+8 s, matching the
    8 s target window of WESAD frequency frame k.  When fed the whole session,
    the LSTM carries its state continuously across all 2 s steps.
    """

    def __init__(self, quality_dim=6, spec_emb=32, hidden=64, out_bins=80):
        super().__init__()
        self.quality_dim = int(quality_dim)
        self.conv1 = CausalConv1d(1, 32, k=15, stride=5)   # 25 Hz -> 5 Hz
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = CausalConv1d(32, 32, k=5, dilation=1)
        self.bn2 = nn.BatchNorm1d(32)
        self.conv3 = CausalConv1d(32, 32, k=5, dilation=4)
        self.bn3 = nn.BatchNorm1d(32)
        self.conv4 = CausalConv1d(32, 32, k=5, dilation=8)
        self.bn4 = nn.BatchNorm1d(32)
        self.spec_proj = nn.Linear(out_bins, spec_emb)
        # 32 time feat + 1 activity + Q quality + spec_emb + entropy + maxprob
        self.lstm = nn.LSTM(32 + 1 + self.quality_dim + spec_emb + 2,
                            hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden, out_bins)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, bvp, activity, quality, spec_logits):
        # bvp: (B, N raw samples), activity: (B,T,1), quality: (B,T,Q),
        # spec_logits: (B,T,out_bins)
        B, N = bvp.shape
        T = spec_logits.shape[1]
        x = bvp.unsqueeze(1)
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.relu(self.bn2(self.conv2(h)))
        h = F.relu(self.bn3(self.conv3(h)))
        h = F.relu(self.bn4(self.conv4(h)))
        need = 40 + 10 * (T - 1) + 1
        if h.shape[-1] < need:
            pad = need - h.shape[-1]
            h = F.pad(h, (0, pad), mode='replicate')
        idx = torch.arange(40, 40 + 10 * T, 10, device=h.device)
        ht = h[:, :, idx].transpose(1, 2)  # B,T,32
        p = torch.softmax(spec_logits, dim=-1)
        spec_emb = self.spec_proj(p)
        ent = -(p * torch.log(p + 1e-8)).sum(-1, keepdim=True)
        maxp = p.max(dim=-1, keepdim=True).values
        z = torch.cat([ht, activity, quality, spec_emb, ent, maxp], dim=-1)
        h2, _ = self.lstm(z)
        h2 = self.drop(h2)
        tlog = self.head(h2)
        return spec_logits + tlog, spec_logits


class HybridWESADNet(nn.Module):
    def __init__(self, quality_dim=6, spec_emb=32, time_hidden=64,
                 out_bins=80, spec_in_channels=3, spec_bottleneck_lstm=True,
                 spec_limited_lookahead=2):
        super().__init__()
        self.spec_bottleneck_lstm = bool(spec_bottleneck_lstm)
        self.spec_limited_lookahead = int(spec_limited_lookahead)
        self.spec = FreqUNet(
            in_channels=int(spec_in_channels), base=16, max_channels=32, down_stages=4,
            n_bins=out_bins, hr_min=35.0, hr_step=2.5,
            norm_type='window_groupnorm', norm_window=40, window_mode='steps',
            bottleneck_lstm=self.spec_bottleneck_lstm, lstm_hidden=16, bottleneck_type='lstm',
            limited_lookahead=self.spec_limited_lookahead)
        self.time_branch = ContinuousBVPBranch(
            quality_dim=quality_dim, spec_emb=spec_emb,
            hidden=time_hidden, out_bins=out_bins)

    def forward(self, fd, motion, bvp, activity, quality):
        _, slog = self.spec(fd, motion)
        flog, slog = self.time_branch(bvp, activity, quality, slog)
        return flog, slog
