"""Lightweight 2D U-Net over 40-bin x T time-frequency image for HR ridge."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PixelLayerNorm2d(nn.Module):
    """LayerNorm over channels only at each spatial pixel (no global coupling)."""
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


class WindowGroupNorm2d(nn.Module):
    """GroupNorm whose statistics are computed over a local time window (centered).

    For a feature map (B,C,H,T), each group is normalized using mean/var over
    channels-in-group x H x time window of length ``window`` seconds.  At
    training crop T<=window this reduces to standard GroupNorm over the crop;
    for long full-file input it avoids global whole-recording statistics.
    """
    def __init__(self, num_groups, channels, window=120, eps=1e-5,
                 temporal_stride=1, causal=False, right_steps=None):
        super().__init__()
        self.groups = int(num_groups)
        self.channels = int(channels)
        self.window_seconds = int(window)
        self.temporal_stride = int(temporal_stride)
        self.causal = bool(causal)
        self.right_steps = right_steps
        # window is specified in input seconds; convert to feature-map steps
        self.window = max(0, int(math.ceil(self.window_seconds / self.temporal_stride)))
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        B, C, H, T = x.shape
        G = self.groups
        xg = x.view(B, G, C // G, H, T)
        if self.right_steps is not None and not self.causal:
            W = self.window
            r = int(self.right_steps)
            if r < 0 or r > W - 1:
                raise ValueError('right_steps out of range')
            pad_l = W - 1 - r
            pad_r = r
            m_f = xg.mean(dim=(2, 3))
            e2_f = xg.pow(2).mean(dim=(2, 3))
            def slide(a):
                a = a.reshape(B * G, 1, T)
                a = F.pad(a, (pad_l, pad_r), mode="replicate")
                return F.avg_pool1d(a, kernel_size=W, stride=1).reshape(B, G, T)
            m = slide(m_f)
            e2 = slide(e2_f)
            var = (e2 - m * m).clamp_min(self.eps)
            mean = m[:, :, None, None, :]
            var = var[:, :, None, None, :]
        elif self.causal:
            W = self.window
            m_f = xg.mean(dim=(2, 3))  # B,G,T
            e2_f = xg.pow(2).mean(dim=(2, 3))
            cs = F.pad(m_f.cumsum(dim=-1), (1, 0))  # B,G,T+1
            cs2 = F.pad(e2_f.cumsum(dim=-1), (1, 0))
            t = torch.arange(T, device=x.device)
            lo = (t - W + 1).clamp(min=0)
            cnt = (t + 1).clamp(max=W).to(m_f.dtype)
            m = (cs[..., 1:] - cs[..., lo]) / cnt
            e2 = (cs2[..., 1:] - cs2[..., lo]) / cnt
            var = (e2 - m * m).clamp_min(self.eps)
            mean = m[:, :, None, None, :]
            var = var[:, :, None, None, :]
        elif self.window >= T:
            mean = xg.mean(dim=(2, 3, 4), keepdim=True)
            var = xg.var(dim=(2, 3, 4), unbiased=False, keepdim=True)
        else:
            W = self.window
            # per-time mean/var over group channels and H
            m_f = xg.mean(dim=(2, 3))  # B,G,T
            e2_f = xg.pow(2).mean(dim=(2, 3))
            pad_l = W // 2
            pad_r = W - 1 - pad_l
            def slide(a):
                a = a.reshape(B * G, 1, T)
                a = F.pad(a, (pad_l, pad_r), mode="replicate")
                return F.avg_pool1d(a, kernel_size=W, stride=1).reshape(B, G, T)
            m = slide(m_f)
            e2 = slide(e2_f)
            var = (e2 - m * m).clamp_min(self.eps)
            mean = m[:, :, None, None, :]
            var = var[:, :, None, None, :]
        xn = (xg - mean) / torch.sqrt(var + self.eps)
        xn = xn.view(B, C, H, T)
        return xn * self.weight.view(1, C, 1, 1) + self.bias.view(1, C, 1, 1)


class DSConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, stride=1, groups_norm=4,
                 norm_type="groupnorm", norm_window=120, temporal_stride=1,
                 causal=False, right_pad=None, wgn_right_steps=None):
        super().__init__()
        pad = k // 2
        self.k = int(k); self.stride = int(stride)
        self.causal = bool(causal)
        self.right_pad = right_pad
        self.dw = nn.Conv2d(in_ch, in_ch, k, stride=stride,
                            padding=(0 if (self.causal or right_pad is not None) else pad),
                            groups=in_ch, bias=True)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=True)
        if norm_type == "groupnorm":
            self.norm = nn.GroupNorm(min(groups_norm, out_ch), out_ch)
        elif norm_type == "window_groupnorm":
            self.norm = WindowGroupNorm2d(min(groups_norm, out_ch), out_ch,
                                          window=norm_window,
                                          temporal_stride=temporal_stride,
                                          causal=causal, right_steps=wgn_right_steps)
        else:
            self.norm = PixelLayerNorm2d(out_ch)

    def forward(self, x):
        if self.right_pad is not None and not self.causal:
            pad_f = self.k // 2
            r = int(self.right_pad)
            if r < 0 or r > self.k - 1:
                raise ValueError('right_pad out of range')
            l = self.k - 1 - r
            x = F.pad(x, (l, r, pad_f, pad_f), mode="replicate")
        elif self.causal:
            pad_f = self.k // 2
            pad_t = self.k - 1
            x = F.pad(x, (pad_t, 0, pad_f, pad_f), mode="replicate")
        return self.norm(self.pw(self.dw(x)))


class TimeBVPBranch(nn.Module):
    """BeliefPPG-style 20 s time-domain BVP CNN-LSTM branch (per frame window)."""

    def __init__(self, hidden=64, dropout=0.1):
        super().__init__()
        self.hidden = int(hidden)
        self.conv1 = nn.Conv1d(1, 16, kernel_size=10, dilation=2)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv2 = nn.Conv1d(16, 16, kernel_size=10, dilation=2)
        self.bn2 = nn.BatchNorm1d(16)
        self.lstm1 = nn.LSTM(16, self.hidden, num_layers=1, batch_first=True)
        self.lstm2 = nn.LSTM(self.hidden, self.hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, w):
        # w: (B, T, L) flattened 20 s BVP windows for every frame.
        B, T, L = w.shape
        x = w.reshape(B * T, 1, L)
        x = F.pad(x, (18, 0))
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.leaky_relu(x, negative_slope=0.1)
        x = F.max_pool1d(x, 4, 4)
        x = F.pad(x, (18, 0))
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.leaky_relu(x, negative_slope=0.1)
        x = F.max_pool1d(x, 4, 4)
        h, _ = self.lstm1(x.permute(0, 2, 1))
        h = self.drop(h)
        h, _ = self.lstm2(h)
        return h[:, -1, :].reshape(B, T, self.hidden)


class FreqUNet(nn.Module):
    def __init__(self, in_channels=5, base=16, max_channels=32,
                 down_stages=3, n_bins=40, hr_min=35.0, hr_step=5.0,
                 dropout=0.0, norm_type="groupnorm",
                 input_norm="none", norm_window=30, window_mode="steps",
                 bottleneck_lstm=False, lstm_hidden=16,
                 bottleneck_type="lstm", causal=False, dec_channels=None,
                 lookahead=0, limited_lookahead=0, limited_schedule=None,
                 time_branch=False, time_hidden=64, time_dropout=0.1,
                 aux_dim=0):
        super().__init__()
        self.n_bins = n_bins
        self.input_norm = input_norm
        self.norm_window = int(norm_window)
        self.window_mode = window_mode
        self.bottleneck_lstm = bool(bottleneck_lstm)
        self.bottleneck_type = str(bottleneck_type).lower()
        self.limited_lookahead = int(limited_lookahead)
        self.time_branch = bool(time_branch)
        self.time_hidden = int(time_hidden)
        self.time_dropout = float(time_dropout)
        self.aux_dim = int(aux_dim)
        self.causal = bool(causal) and self.limited_lookahead == 0
        self.lookahead = int(lookahead)
        if self.limited_lookahead > 0 and self.lookahead > 0:
            raise ValueError('use lookahead or limited_lookahead, not both')
        self.base_in_channels = int(in_channels)
        self.down_stages = int(down_stages)
        if isinstance(dec_channels, str):
            dec_channels = [int(x) for x in dec_channels.split(',')] if dec_channels else None
        self.dec_channels = (None if dec_channels is None else [int(x) for x in dec_channels])
        if self.dec_channels is not None and len(self.dec_channels) != self.down_stages:
            raise ValueError('dec_channels must have down_stages entries')
        hr_vals = torch.arange(hr_min, hr_min + hr_step * n_bins, hr_step,
                               dtype=torch.float32)
        self.register_buffer("hr_grid", hr_vals)
        # channel progression, capped at max_channels
        ch = [int(base)]
        for _ in range(self.down_stages):
            ch.append(min(int(max_channels), ch[-1] * 2))
        self.channels = ch
        D = self.limited_lookahead
        if D > 0:
            # right temporal budgets per layer (feature-map steps; scaled by level stride)
            kcount = self.down_stages
            # Budget schedule (for D=5): measured structural future reach = 5 s
            down_r = [0] * kcount
            down_wgn_r = [0] * kcount
            mid_r = 0; mid_wgn_r = 0
            up_r = [0] * kcount
            up_wgn_r = [0] * kcount
            if D == 1:
                stem_r = 1; stem_wgn_r = 0
            elif D == 2:
                # verified max future reach = 2 frames (4 s on 2 s-step grid)
                stem_r = 1; stem_wgn_r = 0
                if kcount >= 1: up_r[-1] = 1
            elif D == 3:
                stem_r = 1; stem_wgn_r = 1
                if kcount >= 1: up_r[-1] = 1
            else:
                # verified max future reach = 5 frames (for 1 s step grid)
                stem_r = 1; stem_wgn_r = 1
                if kcount >= 1:
                    up_r[-1] = 1; up_wgn_r[-1] = 1
                if kcount >= 2:
                    down_r[1] = 1
        else:
            stem_r = stem_wgn_r = mid_r = mid_wgn_r = None
            down_r = down_wgn_r = up_r = up_wgn_r = None
        if limited_schedule is not None:
            stem_r, stem_wgn_r, down_r, down_wgn_r, mid_r, mid_wgn_r, up_r, up_wgn_r = limited_schedule
        self._lim_sched = (stem_r, stem_wgn_r, down_r, down_wgn_r,
                           mid_r, mid_wgn_r, up_r, up_wgn_r)
        if norm_type == "groupnorm":
            stem_norm = nn.GroupNorm(min(4, ch[0]), ch[0])
        elif norm_type == "window_groupnorm":
            stem_norm = WindowGroupNorm2d(min(4, ch[0]), ch[0],
                                          window=norm_window,
                                          temporal_stride=1, causal=self.causal,
                                          right_steps=(stem_wgn_r if D > 0 else None))
        else:
            stem_norm = PixelLayerNorm2d(ch[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels * (self.lookahead + 1) + self.aux_dim, ch[0], 3,
                      padding=(0 if (self.causal or self.limited_lookahead > 0) else 1), bias=True),
            stem_norm, nn.SiLU(),
        )
        self.downs = nn.ModuleList()
        for i in range(self.down_stages):
            stride_out = 2 ** (i + 1)
            self.downs.append(nn.Sequential(
                DSConv2d(ch[i], ch[i + 1], 3, stride=2, norm_type=norm_type,
                         norm_window=norm_window,
                         temporal_stride=stride_out, causal=self.causal,
                         right_pad=(down_r[i] if D > 0 else None),
                         wgn_right_steps=(down_wgn_r[i] if D > 0 else None)), nn.SiLU()))
        deepest_stride = 2 ** self.down_stages
        self.mid = nn.Sequential(
            DSConv2d(ch[-1], ch[-1], 3, norm_type=norm_type,
                     norm_window=norm_window,
                     temporal_stride=deepest_stride, causal=self.causal,
                     right_pad=(mid_r if D > 0 else None),
                     wgn_right_steps=(mid_wgn_r if D > 0 else None)), nn.SiLU(),
            nn.Dropout2d(dropout),
            DSConv2d(ch[-1], ch[-1], 3, norm_type=norm_type,
                     norm_window=norm_window,
                     temporal_stride=deepest_stride, causal=self.causal,
                     right_pad=(mid_r if D > 0 else None),
                     wgn_right_steps=(mid_wgn_r if D > 0 else None)), nn.SiLU(),
        )
        self.ups = nn.ModuleList()
        cur = ch[-1]
        for j, i in enumerate(range(self.down_stages - 1, -1, -1)):
            stride_out = 2 ** i
            out_ch = ch[i] if self.dec_channels is None else self.dec_channels[j]
            self.ups.append(nn.Sequential(
                DSConv2d(cur + ch[i], out_ch, 3, norm_type=norm_type,
                         norm_window=norm_window,
                         temporal_stride=stride_out, causal=self.causal,
                         right_pad=(up_r[j] if D > 0 else None),
                         wgn_right_steps=(up_wgn_r[j] if D > 0 else None)), nn.SiLU()))
            cur = out_ch
        self.head = nn.Conv2d(cur, 1, 1)
        if self.time_branch:
            self.time_branch_module = TimeBVPBranch(
                hidden=self.time_hidden, dropout=self.time_dropout)
            self.time_feat_proj = nn.Linear(self.time_hidden, cur)
            self.time_gate_proj = nn.Linear(self.time_hidden, cur)
            nn.init.zeros_(self.time_feat_proj.weight)
            nn.init.zeros_(self.time_feat_proj.bias)
        else:
            self.time_branch_module = None
            self.time_feat_proj = None
            self.time_gate_proj = None
        if self.bottleneck_lstm:
            mult = 2 ** self.down_stages
            self.bottleneck_h = (n_bins + mult - 1) // mult
            in_dim = ch[-1] * self.bottleneck_h
            if self.bottleneck_type == "gru":
                self.bottleneck_lstm_module = nn.GRU(
                    input_size=in_dim, hidden_size=int(lstm_hidden),
                    num_layers=1, batch_first=True)
            else:
                self.bottleneck_lstm_module = nn.LSTM(
                    input_size=in_dim, hidden_size=int(lstm_hidden),
                    num_layers=1, batch_first=True)
            self.bottleneck_out = nn.Linear(int(lstm_hidden), in_dim)
            nn.init.zeros_(self.bottleneck_out.weight)
            nn.init.zeros_(self.bottleneck_out.bias)
        else:
            self.bottleneck_lstm_module = None
            self.bottleneck_out = None
        if window_mode == "steps":
            for mod in self.modules():
                if isinstance(mod, WindowGroupNorm2d):
                    mod.window = mod.window_seconds

    def _prep_input(self, fd, motion=None, aux=None):
        x = fd.permute(0, 3, 2, 1)  # B,4,F,T
        if motion is not None and motion.shape[-1] == 1:
            mo = motion.permute(0, 2, 1).unsqueeze(2)
            mo = mo.expand(-1, -1, x.shape[2], -1)
            x = torch.cat([x, mo], dim=1)
        if self.aux_dim > 0:
            if aux is None:
                raise ValueError('aux_dim > 0 but aux is None')
            au = aux.permute(0, 2, 1).unsqueeze(2)
            au = au.expand(-1, -1, x.shape[2], -1)
            x = torch.cat([x, au], dim=1)
        if self.lookahead > 0:
            B, C, Fb, T = x.shape
            parts = [x]
            last = x[..., -1:]
            for j in range(1, self.lookahead + 1):
                if j < T:
                    xj = torch.cat([x[..., j:], last.expand(B, C, Fb, j)], dim=-1)
                else:
                    xj = last.expand(B, C, Fb, T)
                parts.append(xj)
            x = torch.cat(parts, dim=1)
        return x

    def _sliding_channel_norm(self, fd):
        # fd: (B,T,F,4) -> normalize each of the 4 channels independently over
        # a centered sliding window of norm_window seconds x all F bins.
        xb = fd.permute(0, 3, 2, 1).float()  # B,4,F,T
        B, C, Fb, T = xb.shape
        W = self.norm_window
        if W >= T:
            m = xb.mean(dim=(2, 3), keepdim=False)[:, :, None, None]
            var = xb.var(dim=(2, 3), unbiased=False, keepdim=False)[:, :, None, None]
            xb = (xb - m) / torch.sqrt(var.clamp_min(1e-5))
            return xb.to(fd.dtype)
        m_f = xb.mean(dim=2)  # B,4,T
        e2_f = xb.pow(2).mean(dim=2)
        pad_left = W // 2
        pad_right = W - 1 - pad_left
        def slide(a):
            a = a.reshape(B * C, 1, T)
            a = F.pad(a, (pad_left, pad_right), mode="replicate")
            return F.avg_pool1d(a, kernel_size=W, stride=1).reshape(B, C, T)
        m = slide(m_f)
        e2 = slide(e2_f)
        var = (e2 - m * m).clamp_min(1e-5)
        xb = (xb - m[:, :, None, :]) / torch.sqrt(var[:, :, None, :])
        return xb.to(fd.dtype)

    def forward(self, fd, motion=None, ar_init=None, state=None,
                return_state=False, aligned_last=False, bvp_win=None, aux=None):
        # fd: (B,T,F,C); motion: (B,T,1); optional LSTM hidden state
        if self.input_norm == "sliding":
            x = self._sliding_channel_norm(fd)
            if motion is not None and motion.shape[-1] == 1:
                mo = motion.permute(0, 2, 1).unsqueeze(2)
                mo = mo.expand(-1, -1, x.shape[2], -1)
                x = torch.cat([x, mo], dim=1)
            if self.aux_dim > 0:
                if aux is None:
                    raise ValueError('aux_dim > 0 but aux is None')
                au = aux.permute(0, 2, 1).unsqueeze(2)
                au = au.expand(-1, -1, x.shape[2], -1)
                x = torch.cat([x, au], dim=1)
            if self.lookahead > 0:
                raise ValueError('lookahead not supported with sliding input_norm')
        else:
            x = self._prep_input(fd, motion, aux)
        T = x.shape[-1]
        mult = 2 ** self.down_stages
        pad_t = (mult - T % mult) % mult
        pad_f = (mult - x.shape[2] % mult) % mult
        if pad_t or pad_f:
            x = F.pad(x, (0, pad_t, 0, pad_f), mode="replicate")
        if self.limited_lookahead > 0:
            r = int(self._lim_sched[0]); l = 2 - r
            x = F.pad(x, (l, r, 1, 1), mode="replicate")
        elif self.causal:
            x = F.pad(x, (2, 0, 1, 1), mode="replicate")
        x = self.stem(x)
        skips = [x]
        for down in self.downs:
            x = down(x)
            if len(skips) < self.down_stages:  # keep x0..x_{n-1}, not deepest
                skips.append(x)
        x = self.mid(x)
        if self.bottleneck_lstm_module is not None:
            Bx, Cx, Hx, Tx = x.shape
            seq = x.permute(0, 3, 1, 2).reshape(Bx, Tx, Cx * Hx)
            if aligned_last and state is not None:
                # Streaming alignment: only advance the recurrent state on
                # the newest 16-s bottleneck step of the trailing window.
                lstm_last, new_state = self.bottleneck_lstm_module(
                    seq[:, -1:, :], state)
                lstm_out = self.bottleneck_out(lstm_last[:, 0, :])
                lstm_out = lstm_out.reshape(Bx, Cx, Hx)
                x = x.clone()
                x[:, :, :, -1] = x[:, :, :, -1] + lstm_out
            else:
                lstm_out, new_state = self.bottleneck_lstm_module(seq, state)
                lstm_out = self.bottleneck_out(lstm_out).reshape(
                    Bx, Tx, Cx, Hx).permute(0, 2, 3, 1)
                x = x + lstm_out
            state = new_state
        else:
            new_state = None
        for up, skip in zip(self.ups, reversed(skips)):
            x = self._upsample_to(x, skip)
            x = up(torch.cat([x, skip], dim=1))
        if self.time_branch_module is not None:
            if bvp_win is None:
                raise ValueError('time_branch enabled but bvp_win is None')
            z = self.time_branch_module(bvp_win)  # B,T,H
            feat = F.leaky_relu(self.time_feat_proj(z), negative_slope=0.1)
            gate = torch.tanh(self.time_gate_proj(z))
            mod = (gate * feat).permute(0, 2, 1).unsqueeze(2)  # B,C,1,T
            if mod.shape[-1] != x.shape[-1]:
                d = x.shape[-1] - mod.shape[-1]
                mod = torch.cat([mod, mod[..., -1:].expand(-1, -1, -1, d)], dim=-1)
            x = x + mod
        logits = self.head(x)[:, 0, :self.n_bins, :T]
        logits = logits.permute(0, 2, 1)  # B,T,40
        prob = torch.softmax(logits, dim=-1)
        hr_bpm = (prob * self.hr_grid.to(logits.dtype)).sum(dim=-1)
        hr_norm = hr_bpm / 100.0 - 1.0
        if return_state:
            return hr_norm, logits, new_state
        return hr_norm, logits

    def _upsample_to(self, x, skip):
        if self.limited_lookahead > 0:
            if x.shape[-2] != skip.shape[-2]:
                x = F.interpolate(x, size=(skip.shape[-2], x.shape[-1]),
                                  mode="bilinear", align_corners=False)
            if x.shape[-1] != skip.shape[-1]:
                x = F.interpolate(x, size=(skip.shape[-2], skip.shape[-1]),
                                  mode="nearest")
            return x
        if not self.causal:
            return F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                                 align_corners=False)
        if x.shape[-2] != skip.shape[-2]:
            x = F.interpolate(x, size=(skip.shape[-2], x.shape[-1]),
                              mode="bilinear", align_corners=False)
        if x.shape[-1] != skip.shape[-1]:
            x = F.interpolate(x, size=(skip.shape[-2], skip.shape[-1]),
                              mode="nearest")
        return x

    def stream_window(self, fd, motion=None, state=None):
        """One trailing-window step of streaming state-aligned inference.

        Returns (logits, next_boundary_state): logits for the whole window;
        state to use at the next stride step (LSTM state after the window's
        first bottleneck step, matching sliding_replay_logits).
        """
        if self.input_norm == "sliding":
            x = self._sliding_channel_norm(fd)
            if motion is not None and motion.shape[-1] == 1:
                mo = motion.permute(0, 2, 1).unsqueeze(2)
                mo = mo.expand(-1, -1, x.shape[2], -1)
                x = torch.cat([x, mo], dim=1)
            if self.aux_dim > 0:
                if aux is None:
                    raise ValueError('aux_dim > 0 but aux is None')
                au = aux.permute(0, 2, 1).unsqueeze(2)
                au = au.expand(-1, -1, x.shape[2], -1)
                x = torch.cat([x, au], dim=1)
            if self.lookahead > 0:
                raise ValueError('lookahead not supported with sliding input_norm')
        else:
            x = self._prep_input(fd, motion, aux)
        T = x.shape[-1]
        mult = 2 ** self.down_stages
        pad_t = (mult - T % mult) % mult
        pad_f = (mult - x.shape[2] % mult) % mult
        if pad_t or pad_f:
            x = F.pad(x, (0, pad_t, 0, pad_f), mode="replicate")
        if self.limited_lookahead > 0:
            r = int(self._lim_sched[0]); l = 2 - r
            x = F.pad(x, (l, r, 1, 1), mode="replicate")
        elif self.causal:
            x = F.pad(x, (2, 0, 1, 1), mode="replicate")
        x = self.stem(x)
        skips = [x]
        for down in self.downs:
            x = down(x)
            if len(skips) < self.down_stages:
                skips.append(x)
        x = self.mid(x)
        next_state = None
        if self.bottleneck_lstm_module is not None:
            Bx, Cx, Hx, Tx = x.shape
            seq = x.permute(0, 3, 1, 2).reshape(Bx, Tx, Cx * Hx)
            lstm_out, _ = self.bottleneck_lstm_module(seq, state)
            res = self.bottleneck_out(lstm_out).reshape(
                Bx, Tx, Cx, Hx).permute(0, 2, 3, 1)
            x = x + res
            # boundary state after the first bottleneck step of this window
            _, next_state = self.bottleneck_lstm_module(seq[:, :1, :], state)
        for up, skip in zip(self.ups, reversed(skips)):
            x = self._upsample_to(x, skip)
            x = up(torch.cat([x, skip], dim=1))
        logits = self.head(x)[:, 0, :self.n_bins, :T]
        logits = logits.permute(0, 2, 1)
        return logits, next_state
