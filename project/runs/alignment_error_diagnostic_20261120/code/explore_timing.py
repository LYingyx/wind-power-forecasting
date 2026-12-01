"""Exploration: how much of the day-ahead power error is a TIMING (phase) error vs an AMPLITUDE error?
Forecast = Pangu-decoupled power-curve value (dataset2 feature gpow_dec), 15 min, v2 cleaned farm-days, split = test.
Oracle per farm-day (central 72 steps, edges excluded so shifts stay inside the 96-step window):
  shift  : best constant time shift tau in [-3 h, +3 h]
  local  : best shift per 6 h segment (4 segments)
  amp    : best affine a*f + b for the day
  both   : best shift followed by best affine
CONTROL: errors shuffled across farm-days (pseudo-truth f + e_other) -> reduction obtainable by fitting generic
autocorrelated errors; only the excess over the control is timing structure.
Report MSE reduction vs no correction, distribution of tau (is it predictable from the forecast? corr with features),
and the same on the training years to check stability.  Oracle numbers bound how much a probabilistic timing model could explain."""
import numpy as np
from common import *

if __name__ == '__main__':
    Z = np.load(OUT / 'proto/dataset2.npz'); MK = np.load(OUT / 'proto/sample_masks2.npz')
    keep = MK['nan_free'] & (MK['opfrac'] == 0) & ~MK['ophist']; keep[:, [40, 47, 51]] = False
    res = {}
    rng = np.random.default_rng(0)
    for nm, sp in [('train', 0), ('test', 2), ('test_CONTROL_shuffled_errors', 2)]:
        d, s = np.nonzero((Z['split'] == sp)[:, None] & keep)
        f = Z['cond'][d, s, :, 11]; y = Z['y'][d, s]
        if 'CONTROL' in nm:   # same forecasts, errors taken from another random farm-day: same error autocorrelation, no relation to this day's timing
            y = np.clip(f + (y - f)[rng.permutation(len(y))], 0, 1.05)
        C = slice(12, 84); L = np.arange(-12, 13)
        e0 = np.mean((f[:, C] - y[:, C]) ** 2, 1)
        es = np.stack([np.mean((f[:, 12 + k:84 + k] - y[:, C]) ** 2, 1) for k in L], 1)   # forecast shifted by k steps
        kbest = L[np.argmin(es, 1)]; e_shift = es.min(1)
        # local shifts per 18-step segment of the central window
        seg = []
        for a in range(12, 84, 18):
            ys = y[:, a:a + 18]
            ek = np.stack([np.mean((f[:, a + k:a + 18 + k] - ys) ** 2, 1) for k in L], 1); seg.append(ek.min(1) * 18)
        e_local = np.sum(seg, 0) / 72
        def affine(F, Y):
            Fm, Ym = F.mean(1, keepdims=True), Y.mean(1, keepdims=True)
            a = ((F - Fm) * (Y - Ym)).sum(1) / (((F - Fm) ** 2).sum(1) + 1e-9)
            return np.mean((Fm + a[:, None] * (F - Fm) - Y) ** 2, 1)
        e_amp = affine(f[:, C], y[:, C])
        fb = np.stack([f[i, 12 + k:84 + k] for i, k in enumerate(kbest)]); e_both = affine(fb, y[:, C])
        tot = e0.mean()
        res[nm] = dict(n=len(d), rmse_raw=float(np.sqrt(tot)),
                       mse_reduction_pct=dict(shift_day=float(100 * (1 - e_shift.mean() / tot)), shift_6h_segments=float(100 * (1 - e_local.mean() / tot)),
                                              amplitude_affine=float(100 * (1 - e_amp.mean() / tot)), shift_then_affine=float(100 * (1 - e_both.mean() / tot))),
                       tau_hours=dict(mean=float(kbest.mean() / 4), std=float(kbest.std() / 4), frac_zero=float((kbest == 0).mean()),
                                      frac_abs_ge_1h=float((np.abs(kbest) >= 4).mean()), frac_at_edge=float((np.abs(kbest) == 12).mean())))
        # is the optimal shift related to forecast features (predictability)?
        ramp = np.abs(np.diff(f[:, C], axis=1)).sum(1); lev = f[:, C].mean(1)
        res[nm]['corr_tau_with'] = dict(forecast_total_ramp=float(np.corrcoef(kbest, ramp)[0, 1]), forecast_level=float(np.corrcoef(kbest, lev)[0, 1]))
        # share of the error variance in days with large timing errors
        big = np.abs(kbest) >= 8
        res[nm]['days_abs_tau_ge_2h'] = dict(frac=float(big.mean()), share_of_mse=float(e0[big].sum() / e0.sum()),
                                             mse_reduction_within_pct=float(100 * (1 - e_shift[big].mean() / e0[big].mean())))
    save_json('proto/explore_timing.json', res)
    import json; print(json.dumps(res, indent=1))
