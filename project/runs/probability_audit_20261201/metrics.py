"""Pure NumPy ensemble metrics, in P/C units. No training or parameter selection."""
import numpy as np


def crps(e, y, ordered=None):
    m = e.shape[1]
    z = np.sort(e, axis=1) if ordered is None else ordered
    weights = (2 * np.arange(1, m + 1) - m - 1).reshape(1, m, 1)
    return np.abs(e - y[:, None]).mean(1) - (z * weights).sum(1) / (m * (m - 1))


def metrics(e, y):
    e = np.asarray(e, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    assert e.ndim == 3 and e.shape[0] == len(y) and e.shape[2] == y.shape[1]
    assert e.shape[1] > 1 and np.isfinite(e).all()
    valid = np.isfinite(y)
    ordered = np.sort(e, axis=1)
    def q(p):
        pos = (e.shape[1] - 1) * p
        lo, hi = int(np.floor(pos)), int(np.ceil(pos))
        return (1 - (pos - lo)) * ordered[:, lo] + (pos - lo) * ordered[:, hi]
    mean = e.mean(1)
    out = dict(CRPS=float(crps(e, np.nan_to_num(y), ordered)[valid].mean()),
               MAE=float(np.abs(q(.5) - y)[valid].mean()),
               RMSE=float(np.sqrt(((mean - y) ** 2)[valid].mean())))
    errors = []
    for level in (.1, .2, .3, .4, .5, .6, .7, .8, .9, .95):
        lo, hi = q((1 - level) / 2), q((1 + level) / 2)
        coverage = float(((y >= lo - 1e-6) & (y <= hi + 1e-6))[valid].mean())
        errors.append(abs(coverage - level))
        if level == .8:
            score = hi - lo + 2 / (1 - level) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
            out.update(cover80=coverage, width80=float((hi - lo)[valid].mean()), IS80=float(score[valid].mean()))
    out['ACE'] = float(np.mean(errors))
    out['spread_skill'] = float(e.std(1)[valid].mean() / out['RMSE'])
    complete = valid.all(1)
    out['daily_CRPS'] = float(crps(e[complete].mean(-1, keepdims=True), y[complete].mean(-1, keepdims=True)).mean())
    for lag in (24, 48):
        observed = np.abs(y[:, lag:] - y[:, :-lag]) ** .5
        predicted = (np.abs(e[:, :, lag:] - e[:, :, :-lag]) ** .5).mean(1)
        out[f'VS_{lag//4}h'] = float(np.nanmean((observed - predicted) ** 2))
    return out
