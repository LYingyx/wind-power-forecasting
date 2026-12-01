"""Does the full model J_SW_cdeaU produce real fluctuations, and do they lag the observed ones?
(1) sample plots per province: past 24 h + future 24 h observed power (one continuous line), forecast origin (grey dashed),
    80 % interval (light blue), 3 members (medium blue) + ensemble mean of 50 members (dark), seed 0. 4 high-variability days + 4 random days.
(2) lag statistics (seeds 0-4, JL 18 eval farms, FJ 37 farms, test 2024 even months):
    fluctuation = series minus its centred 3 h moving average (removes the slow level, keeps 15 min - ~3 h variations);
    cross-correlation corr(fc_hp[t + k], obs_hp[t]) for k = -12..12 steps (15 min), pooled over days;
    k > 0 at the peak means the forecast fluctuations come k*15 min AFTER the observed ones (lag).
    Same for single members, for the Pangu spd925 input (hourly knots linearly interpolated), and for 1 h-averaged increments.
    Also the size of fluctuations: std of 15-min increments and of the fluctuation component, forecast / observed.
Output: output/lag_check_20261127.json, output/fig_lag/*.png"""
import json, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/'
P = {'JL': (D + 'proto/', [0, 2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 17, 19, 22, 26, 27, 37, 46]),
     'FJ': ('/shared_data_ssd3/liying/fujian_proto/output/proto/', list(range(37)))}
TAG = 'J_SW_cdeaU_roll_esw_nt'; K = np.arange(-12, 13); os.makedirs(D + 'fig_lag', exist_ok=True); rng = np.random.default_rng(0)


def hp(x, w=12):   # minus centred moving average over w steps (3 h), edges trimmed
    k = np.ones(w + 1) / (w + 1); m = np.apply_along_axis(lambda r: np.convolve(r, k, 'valid'), -1, x)
    return x[..., w // 2:-w // 2] - m


def xcorr(F, O):   # F, O: [N, T]; corr(F[t+k], O[t])
    r = []
    for k in K:
        a, b = (F[:, k:], O[:, :F.shape[1] - k]) if k >= 0 else (F[:, :k], O[:, -k:])
        a, b = a.ravel(), b.ravel(); ok = np.isfinite(a) & np.isfinite(b); r.append(float(np.corrcoef(a[ok], b[ok])[0, 1]))
    return r


out = {}
for reg, (base, farms) in P.items():
    Z = np.load(base + 'dataset2.npz'); fn = list(Z['feat_names']); W = Z['cond'][..., fn.index('spd925')]; H = Z['hist']; S = base + 'swode/'
    Os, Ms, M1, Ws, info = [], [], [], [], []
    for f in farms:
        d = np.load(S + f'testdays_f{f}.npy'); o = np.load(S + f'testobs_f{f}.npy').astype(np.float32)
        for s in range(5):
            E = np.load(S + f'ens_f{f}_{TAG}_s{s}.npy').astype(np.float32)
            Os.append(o); Ms.append(E.mean(1)); M1.append(E[:, :3]); Ws.append(W[d, f])
            if s == 0: info += [(f, d[i], E[i, :3], E[i].mean(0), o[i], H[d[i], f], Z['origin_unix'][d[i]], np.quantile(E[i], [0.1, 0.9], 0)) for i in range(len(d))]
    O = np.concatenate(Os); Mu = np.concatenate(Ms); M3 = np.concatenate(M1); Wi = np.concatenate(Ws)
    ok = np.isfinite(O).all(1); O, Mu, M3, Wi = O[ok], Mu[ok], M3[ok], Wi[ok]
    hk = Wi[:, 3::4]; Wl = np.stack([np.interp(np.arange(96), np.arange(3, 96, 4), r) for r in hk])   # hourly knots -> linear
    Oh, Mh, Wh = hp(O), hp(Mu), hp(Wl); M3h = np.concatenate([hp(M3[:, j]) for j in range(3)]); O3h = np.tile(Oh, (3, 1))
    hr = lambda x: x.reshape(len(x), 24, 4).mean(-1); dO, dM = np.diff(hr(O), axis=1), np.diff(hr(Mu), axis=1)
    Kh = np.arange(-4, 5); xh = []
    for k in Kh:
        a, b = (dM[:, k:], dO[:, :dM.shape[1] - k]) if k >= 0 else (dM[:, :k], dO[:, -k:]); xh.append(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
    r = dict(n_days=int(len(O)), lags_15min=K.tolist(), xc_mean=xcorr(Mh, Oh), xc_member=xcorr(M3h, O3h), xc_weather=xcorr(Wh, Oh),
             lags_h=Kh.tolist(), xc_mean_hourly_increment=xh)
    for k in ('xc_mean', 'xc_member', 'xc_weather'): r[k + '_peak_lag_min'] = int(15 * K[int(np.argmax(r[k]))])
    r['xc_mean_hourly_increment_peak_lag_h'] = int(Kh[int(np.argmax(xh))])
    sd = lambda x: float(np.std(np.diff(x, axis=-1)))
    r['inc15_std'] = dict(obs=sd(O), member=sd(M3.reshape(-1, 96)), mean=sd(Mu))
    r['hp_std'] = dict(obs=float(Oh.std()), member=float(M3h.std()), mean=float(Mh.std()))
    out[reg] = r
    # sample plots: 4 high-variability days + 4 random days
    v = np.array([np.nanstd(np.diff(x[4])) if np.isfinite(x[4]).all() else -1 for x in info])
    top = np.argsort(-v)[:200]; pick = list(rng.choice(top, 4, replace=False)) + list(rng.choice(np.flatnonzero(v >= 0), 4, replace=False))
    fig, ax = plt.subplots(4, 2, figsize=(15, 13), sharey=True)
    for a, i in zip(ax.T.ravel(), pick):
        f, day, m3, mu, o, h, t0, qq = info[i]; th = np.arange(-96, 0) / 4; tf = np.arange(1, 97) / 4
        a.plot(np.r_[th, tf], np.r_[h, o], color='k', lw=1.3, label='observed')
        a.axvline(0, color='grey', ls='--', lw=1)
        a.fill_between(tf, qq[0], qq[1], color='#c6dbef', lw=0, label='80% interval (10-90%)')
        for j in range(3): a.plot(tf, m3[j], color='#4292c6', lw=0.9, label='3 members' if j == 0 else None)
        a.plot(tf, mu, color='#d94801', lw=2.0, label='ensemble mean (50)')
        a.set_title(f"{reg} farm {f}  origin {np.datetime64(int(t0), 's')}  {'high-var' if i in pick[:4] else 'random'}", fontsize=9)
        a.set_xlim(-24, 24); a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8, loc='upper left'); [a.set_xlabel('hours from forecast origin') for a in ax[-1]]; [a.set_ylabel('power / capacity') for a in ax[:, 0]]
    fig.suptitle('left column: high-variability days, right column: random days', fontsize=10)
    fig.tight_layout(); fig.savefig(D + f'fig_lag/samples_{reg}.png', dpi=110); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a, reg in zip(ax, out):
    r = out[reg]; L = 15 * K
    for k, c, lb in (('xc_mean', 'navy', 'ensemble mean'), ('xc_member', 'tab:blue', 'single member'), ('xc_weather', 'tab:orange', 'Pangu spd925 (input)')):
        a.plot(L, r[k], color=c, label=f"{lb} (peak {r[k + '_peak_lag_min']:+d} min)")
    a.axvline(0, color='grey', ls='--'); a.set_title(f'{reg}: corr(forecast fluct.[t+lag], observed fluct.[t])'); a.set_xlabel('lag (min), >0 = forecast later'); a.legend(fontsize=8); a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(D + 'fig_lag/xcorr.png', dpi=110)
json.dump(out, open(D + 'lag_check_20261127.json', 'w'), indent=1)
for reg, r in out.items():
    print(reg, r['n_days'], 'peak lag (min): mean', r['xc_mean_peak_lag_min'], 'member', r['xc_member_peak_lag_min'], 'weather', r['xc_weather_peak_lag_min'],
          '| hourly-increment peak (h)', r['xc_mean_hourly_increment_peak_lag_h'])
    for k in ('xc_mean', 'xc_member', 'xc_weather'): print('  ', k, ' '.join(f'{L*15:+d}:{x:.3f}' for L, x in zip(K, r[k]) if L % 2 == 0))
    print('   hourly inc', ' '.join(f'{L:+d}h:{x:.3f}' for L, x in zip(r['lags_h'], r['xc_mean_hourly_increment'])))
    print('   inc15 std', r['inc15_std'], ' hp std', r['hp_std'])
