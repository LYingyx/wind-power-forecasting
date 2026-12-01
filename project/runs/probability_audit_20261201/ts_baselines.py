"""Deterministic time-series baselines with the future weather as covariates, adapted to the day-ahead 96 x 15-min task.
Structures follow runs/independent_single_farm_20261021_v1 (BASELINE_IMPLEMENTATION_NOTES_CN.md; 'adapted', not official code),
re-written for history length 96, horizon 96 and Fw covariate channels per 15-min step. Inputs: hist [B, 96] (power, last value =
observed initial power), W [B, 96, Fw] (station weather linearly interpolated from the hourly knots + farm one-hot + season +
lead / hour-of-day). Output: [B, 96] power. Trained in det_joint.py with MSE like the other deterministic controls.
  Transformer : 2-layer history encoder, 2-layer future-weather decoder with cross attention, positional encoding, last-value anchor
  TFT         : weather variable selection, history / future LSTMs, causal multi-head attention, gated residuals, point head
  TiDE        : per-step covariate projection, dense residual encoder / decoder, temporal decoder, linear history skip
  TimeXer     : patched history + learnable global token, variate tokens for the exogenous series, self / cross attention
  DLinear     : moving-average trend / seasonal decomposition, two linear maps, linear regression on the future weather
  NBEATSx     : 4 generic backcast / forecast blocks, each re-reading the remaining history and the exogenous trajectory
  TCN         : dilated history convolutions -> summary; non-causal dilated convolutions over the known future covariates"""
import math, torch, torch.nn as nn, torch.nn.functional as Fn

L = 96


class PE(nn.Module):
    def __init__(self, d, n=2 * L):
        super().__init__(); pos = torch.arange(n)[:, None]; div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(n, d); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div); self.register_buffer('pe', pe)

    def forward(self, x, off=0): return x + self.pe[off:off + x.shape[1]][None]


def enc(d, n, h=4): return nn.TransformerEncoder(nn.TransformerEncoderLayer(d, h, 2 * d, 0.1, batch_first=True), n)


def clock(h): return torch.linspace(-1, 0, L, device=h.device)[None].expand(len(h), -1)


class Transformer(nn.Module):
    def __init__(self, fw, d=64):
        super().__init__(); self.hin = nn.Linear(2, d); self.win = nn.Linear(fw, d); self.pe = PE(d); self.enc = enc(d, 2)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, 4, 2 * d, 0.1, batch_first=True), 2); self.out = nn.Linear(d, 1)

    def forward(self, h, W):
        mem = self.enc(self.pe(self.hin(torch.stack([h, clock(h)], -1))))
        z = self.dec(self.pe(self.win(W), L), mem); return h[:, -1:] + self.out(z)[..., 0]


class GRN(nn.Module):
    def __init__(self, din, d, dout=None):
        super().__init__(); dout = dout or d; self.a = nn.Linear(din, d); self.b = nn.Linear(d, 2 * dout); self.skip = nn.Linear(din, dout) if din != dout else nn.Identity(); self.ln = nn.LayerNorm(dout)

    def forward(self, x): return self.ln(self.skip(x) + Fn.glu(self.b(Fn.elu(self.a(x))), -1))


class TFT(nn.Module):
    def __init__(self, fw, d=64):
        super().__init__(); self.vs = nn.Linear(fw, fw); self.wproj = GRN(fw, d); self.hproj = nn.Linear(2, d)
        self.lh = nn.LSTM(d, d, batch_first=True); self.lf = nn.LSTM(d, d, batch_first=True); self.g1 = GRN(d, d)
        self.att = nn.MultiheadAttention(d, 4, batch_first=True); self.g2 = GRN(d, d); self.out = nn.Linear(d, 1)

    def forward(self, h, W):
        wsel = W * torch.softmax(self.vs(W), -1) * W.shape[-1]
        eh, st = self.lh(self.hproj(torch.stack([h, clock(h)], -1))); ef, _ = self.lf(self.wproj(wsel), st)
        seq = self.g1(torch.cat([eh, ef], 1)); n = seq.shape[1]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=h.device), 1)
        a, _ = self.att(seq, seq, seq, attn_mask=mask); z = self.g2(seq + a)[:, L:]; return self.out(z)[..., 0]


class TiDE(nn.Module):
    def __init__(self, fw, d=128, r=8, p=8):
        super().__init__(); self.p = p; self.proj = nn.Sequential(nn.Linear(fw, d), nn.ReLU(), nn.Linear(d, r))
        def res(i, o): return nn.ModuleDict(dict(m=nn.Sequential(nn.Linear(i, d), nn.ReLU(), nn.Linear(d, o), nn.Dropout(0.1)), s=nn.Linear(i, o), ln=nn.LayerNorm(o) if o > 1 else nn.Identity()))
        self.encs = nn.ModuleList([res(L + L * r, d), res(d, d)]); self.decs = nn.ModuleList([res(d, d), res(d, L * p)])
        self.tdec = res(p + r, 1); self.skip = nn.Linear(L, L)

    @staticmethod
    def blk(b, x): return b['ln'](b['m'](x) + b['s'](x))

    def forward(self, h, W):
        pw = self.proj(W); x = torch.cat([h, pw.flatten(1)], -1)
        for b in self.encs: x = self.blk(b, x)
        for b in self.decs: x = self.blk(b, x)
        z = torch.cat([x.view(len(h), L, self.p), pw], -1); return self.blk(self.tdec, z)[..., 0] + self.skip(h)


class TimeXer(nn.Module):
    def __init__(self, fw, d=64, patch=8):
        super().__init__(); self.patch = patch; n = L // patch; self.pin = nn.Linear(patch, d); self.pe = PE(d); self.glob = nn.Parameter(torch.randn(1, 1, d) * .02)
        self.exo = nn.Linear(L, d); self.self_att = nn.ModuleList([nn.MultiheadAttention(d, 4, batch_first=True) for _ in range(2)])
        self.cross = nn.ModuleList([nn.MultiheadAttention(d, 4, batch_first=True) for _ in range(2)]); self.ff = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(2)])
        self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(6)]); self.head = nn.Linear((n + 1) * d, L)

    def forward(self, h, W):
        mu, sd = h.mean(1, keepdim=True), h.std(1, keepdim=True) + 1e-3; x = (h - mu) / sd
        tok = torch.cat([self.pe(self.pin(x.view(len(h), -1, self.patch))), self.glob.expand(len(h), -1, -1)], 1); ex = self.exo(W.transpose(1, 2))
        for i in range(2):
            tok = self.ln[3 * i](tok + self.self_att[i](tok, tok, tok)[0])
            g = tok[:, -1:]; g = self.ln[3 * i + 1](g + self.cross[i](g, ex, ex)[0]); tok = torch.cat([tok[:, :-1], g], 1)
            tok = self.ln[3 * i + 2](tok + self.ff[i](tok))
        return self.head(tok.flatten(1)) * sd + mu


class DLinear(nn.Module):
    def __init__(self, fw):
        super().__init__(); self.trend = nn.Linear(L, L); self.season = nn.Linear(L, L); self.wl = nn.Linear(L * fw, L)

    def forward(self, h, W):
        t = Fn.avg_pool1d(Fn.pad(h[:, None], (2, 2), mode='replicate'), 5, 1)[:, 0]
        return self.trend(t) + self.season(h - t) + self.wl(W.flatten(1))


class NBEATSx(nn.Module):
    def __init__(self, fw, d=256, r=8):
        super().__init__(); self.proj = nn.Linear(fw, r)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(L + L * r, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 2 * L)) for _ in range(4)])

    def forward(self, h, W):
        ex = self.proj(W).flatten(1); r = h; f = 0
        for b in self.blocks: o = b(torch.cat([r, ex], -1)); r = r - o[:, :L]; f = f + o[:, L:]
        return f


class TCN(nn.Module):
    def __init__(self, fw, d=64):
        super().__init__()
        self.h = nn.Sequential(nn.Conv1d(2, d, 3, padding=1), nn.GELU(), nn.Conv1d(d, d, 3, padding=2, dilation=2), nn.GELU(),
                               nn.Conv1d(d, d, 3, padding=4, dilation=4), nn.GELU(), nn.AdaptiveAvgPool1d(1))
        self.inp = nn.Conv1d(fw + d + 1, d, 1)
        self.f = nn.ModuleList([nn.Conv1d(d, d, 3, padding=k, dilation=k) for k in (1, 2, 4, 8)]); self.out = nn.Conv1d(d, 1, 1)

    def forward(self, h, W):
        hs = self.h(torch.stack([h, clock(h)], 1)).expand(-1, -1, L)
        z = self.inp(torch.cat([W.transpose(1, 2), hs, h[:, -1:, None].expand(-1, 1, L)], 1))
        for c in self.f: z = z + Fn.gelu(c(z))
        return self.out(z)[:, 0]


FAMILIES = {'J_TS_Transformer': Transformer, 'J_TS_TFT': TFT, 'J_TS_TiDE': TiDE, 'J_TS_TimeXer': TimeXer, 'J_TS_DLinear': DLinear,
            'J_TS_NBEATSx': NBEATSx, 'J_TS_TCN': TCN}


def build(v, fw): return FAMILIES[v](fw)
