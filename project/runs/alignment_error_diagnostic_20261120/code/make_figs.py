"""Paper figures from output_summary/fig_data.json -> PDF files in the directory given as argv[1] (default ../output/figs_paper).
Palette: categorical slots of the reference palette (blue, orange, aqua, yellow, magenta, green), validated for adjacent-pair
CVD separation; our model is always slot 1 (blue), baselines without a slot are neutral gray. Lines also carry distinct markers.
Language: argv[2] = en | zh (labels)."""
import json, sys, os, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

B = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/'
OUT = sys.argv[1] if len(sys.argv) > 1 else B + 'output/figs_paper'; LANG = sys.argv[2] if len(sys.argv) > 2 else 'en'
os.makedirs(OUT, exist_ok=True)
D = json.load(open(B + 'output_summary/fig_data.json'))

for p in ['/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf', '/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-bold.otf',
          '/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-italic.otf']:
    if os.path.exists(p): fm.fontManager.addfont(p)
for p in ['/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc']:
    if os.path.exists(p): fm.fontManager.addfont(p)
ZHF = [f.fname for f in fm.fontManager.ttflist if any(k in f.name for k in ('Noto Sans CJK', 'Noto Serif CJK', 'WenQuanYi', 'AR PL', 'Source Han'))]
fam = ['TeX Gyre Termes', 'DejaVu Serif']
if LANG == 'zh' and ZHF:
    fam = ['TeX Gyre Termes', fm.FontProperties(fname=ZHF[0]).get_name(), 'DejaVu Serif']
plt.rcParams.update({'font.family': fam, 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.linewidth': 0.6, 'xtick.color': '#444444', 'ytick.color': '#444444',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'pdf.fonttype': 42, 'savefig.bbox': 'tight',
                     'savefig.pad_inches': 0.02, 'axes.unicode_minus': False})
C = {'blue': '#257de0', 'orange': '#f47230', 'aqua': '#00b894', 'yellow': '#f2a600', 'magenta': '#ee7fac', 'green': '#008a17',
     'gray': '#9a9a9a', 'dark': '#333333', 'ink2': '#666666'}
W1, W2 = 3.45, 7.1   # IEEE column / page width (in)

T = {'en': dict(JL='Jilin (18 farms)', FJ='Fujian (37 farms)', dcrps='CRPS difference to our model (%)', ours='Ours',
                seeds='seed', crps='CRPS', nominal='Nominal coverage', excess='Empirical $-$ nominal coverage',
                hour='Hour of forecast day (lead time from 23:00, h)', abl='CRPS change when removed (%)',
                ms='Degradation when removed (%)', short='Short-time diffusion', slow='Slow offset',
                obs='Observed', median='Median', power='Normalized power', tmed='Typical day (median CRPS)', tp90='Difficult day (90th pct. CRPS)',
                tf='Transformer + noise', offscale='off scale'),
     'zh': dict(JL='吉林（18 个风电场）', FJ='福建（37 个风电场）', dcrps='相对本文模型的 CRPS 差（%）', ours='本文',
                seeds='种子', crps='CRPS', nominal='名义覆盖率', excess='实际 $-$ 名义覆盖率',
                hour='预测日的时刻（自 23:00 起报，h）', abl='去掉后 CRPS 的变化（%）',
                ms='去掉后变差（%）', short='短时扩散', slow='慢偏移',
                obs='实测', median='中位数', power='归一化功率', tmed='典型日（CRPS 中位数）', tp90='困难日（CRPS 第 90 百分位）',
                tf='Transformer + 噪声', offscale='超出坐标范围')}[LANG]
NAME_ZH = {'Gaussian+copula': '高斯 + copula', 'QR+copula': '分位数回归 + copula', 'WODE+copula': 'WODE + copula', 'Det. CDE+noise': '确定性 CDE + 噪声',
           'GRU (15 min)+noise': 'GRU（15 分钟）+ 噪声', 'GRU (hourly)+noise': 'GRU（小时级）+ 噪声', 'Transformer+noise': 'Transformer + 噪声',
           'TCN+noise': 'TCN + 噪声', 'TiDE+noise': 'TiDE + 噪声', 'TFT+noise': 'TFT + 噪声', 'N-BEATSx+noise': 'N-BEATSx + 噪声',
           'TimeXer+noise': 'TimeXer + 噪声', 'DLinear+noise': 'DLinear + 噪声', 'Residual diffusion': '残差扩散', 'DeepAR': 'DeepAR', 'Ours': '本文',
           'Drift independent of power state': '漂移不依赖功率状态', 'No short-time diffusion': '去掉短时扩散', 'No autonomous term': '去掉自主演化项',
           'No weather-driven term': '去掉天气驱动项', 'Single drift network': '单一漂移网络', 'Spline weather path': '样条天气路径',
           'Constant diffusion shape': '扩散形状不随功率变化', 'No slow offset': '去掉慢偏移'}
nm = lambda s: NAME_ZH.get(s, s) if LANG == 'zh' else s.replace('+', ' + ')


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)


# ---------------------------------------------------------------- 1 baselines: CRPS difference with seed dots
bl = D['baselines']; names = [m for m in bl['JL'] if bl['JL'][m] and bl['FJ'][m]]
names.sort(key=lambda m: bl['JL'][m]['rel'] + bl['FJ'][m]['rel'])
XMAX = 15.0
fig, axs = plt.subplots(1, 2, figsize=(W2, 3.0), sharey=True)
for ax, reg in zip(axs, ('JL', 'FJ')):
    y = np.arange(len(names))
    for i, m in enumerate(names):
        r = bl[reg][m]; v = min(r['rel'], XMAX)
        ax.barh(i, v, height=0.62, color=C['gray'], edgecolor='white', linewidth=0.8, zorder=2)
        if r['rel'] <= XMAX:
            lo, hi = r['ci']; ax.plot([lo, min(hi, XMAX)], [i, i], color=C['dark'], lw=0.8, zorder=3)
            ps = np.array(r['per_seed']); ax.scatter(np.clip(ps, None, XMAX), i + (rng_j := np.linspace(-0.18, 0.18, len(ps))), s=4,
                                                    color=C['blue'], alpha=0.75, linewidths=0, zorder=4)
            ax.text(XMAX + 0.4, i, f'{r["rel"]:+.1f}', va='center', fontsize=6.3, color=C['ink2'])
        else:
            ax.text(XMAX - 0.2, i, f'{r["rel"]:+.0f}% →', va='center', ha='right', fontsize=6.3, color='white', zorder=5)
            ax.text(XMAX + 0.4, i, f'{r["rel"]:+.0f}', va='center', fontsize=6.3, color=C['ink2'])
    ax.axvline(0, color=C['dark'], lw=0.7, zorder=3)
    ax.set_xlim(-2.5, XMAX + 2.4); ax.set_title(T[reg]); ax.set_xlabel(T['dcrps']); ax.grid(axis='y', visible=False)
    ax.set_yticks(np.arange(len(names))); ax.set_yticklabels([nm(m) for m in names])
fig.text(0.99, 0.005, ('Bars: mean over seeds 0–4 and the second seed set; whiskers: 95% CI (seeds × farms); dots: individual seeds.'
                       if LANG == 'en' else '柱：种子 0–4 与第二组种子的均值；须线：95% 置信区间（种子 × 风场）；点：单个种子。'),
         ha='right', fontsize=6.3, color=C['ink2'])
fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, 'fig_baselines')

# ---------------------------------------------------------------- 2 seed variability: per-seed CRPS
show = ['Ours', 'Gaussian+copula', 'QR+copula', 'WODE+copula', 'Det. CDE+noise', 'Transformer+noise', 'TCN+noise']
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.2), sharey=False)
for ax, reg in zip(axs, ('JL', 'FJ')):
    for i, m in enumerate(show):
        v = np.array(D['seed_crps'][reg][m]); v = v[np.isfinite(v)]
        col = C['blue'] if m == 'Ours' else C['gray']
        ax.scatter(np.full(len(v), i) + np.linspace(-0.2, 0.2, len(v)), v, s=9, color=col, linewidths=0, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=C['dark'], lw=1.0, zorder=4)
    ax.set_xticks(range(len(show))); ax.set_xticklabels([nm(m) for m in show], rotation=30, ha='right')
    ax.set_title(T[reg]); ax.set_ylabel(T['crps']); ax.grid(axis='x', visible=False)
fig.tight_layout(); save(fig, 'fig_seeds')

# ---------------------------------------------------------------- 3 coverage (empirical - nominal)
LV = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
CM = [('CAR', 'Ours', C['blue'], 'o'), ('HET', 'Gaussian+copula', C['orange'], 's'), ('Transformer', 'Transformer+noise', C['aqua'], '^'),
      ('CDIF', 'Residual diffusion', C['magenta'], 'D')]
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.1), sharey=True)
for ax, reg in zip(axs, ('JL', 'FJ')):
    mods = D['cover'][reg]['models']
    for k, lab, col, mk in CM:
        cv = [mods[k][f'cov{int(a * 100)}'] - a for a in LV]
        ax.plot([100 * a for a in LV], [100 * c for c in cv], color=col, lw=1.6, marker=mk, ms=3.6, label=nm(lab),
                markeredgecolor='white', markeredgewidth=0.5, zorder=4 if k == 'CAR' else 3)
    ax.axhline(0, color=C['dark'], lw=0.7); ax.set_title(T[reg]); ax.set_xlabel(T['nominal'] + ' (%)')
axs[0].set_ylabel(T['excess'] + ' (pp)'); axs[1].legend(frameon=False, loc='lower left', ncol=2)
fig.tight_layout(); save(fig, 'fig_coverage')

# ---------------------------------------------------------------- 4 CRPS by lead time
LM = [('Ours', C['blue'], 'o'), ('Gaussian+copula', C['orange'], 's'), ('QR+copula', C['aqua'], 'v'), ('Det. CDE+noise', C['yellow'], 'P'),
      ('Transformer+noise', C['magenta'], '^'), ('Residual diffusion', C['green'], 'D')]
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.2), sharey=True)
for ax, reg in zip(axs, ('JL', 'FJ')):
    for m, col, mk in LM:
        v = D['lead'][reg][m]
        ax.plot(np.arange(24) + 0.5, v, color=col, lw=1.9 if m == 'Ours' else 1.2, marker=mk, ms=3, markevery=3, label=nm(m),
                markeredgecolor='white', markeredgewidth=0.4, zorder=5 if m == 'Ours' else 3)
    ax.set_title(T[reg]); ax.set_xlabel(T['hour']); ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 4))
axs[0].set_ylabel(T['crps'])
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, 'fig_leadtime')

# ---------------------------------------------------------------- 5 ablations: dot + CI, JL and FJ
ab = D['ablations']; an = [m for m in ab['JL'] if ab['JL'][m] and ab['FJ'][m]]
an.sort(key=lambda m: -(ab['JL'][m]['rel'] + ab['FJ'][m]['rel']))
fig, ax = plt.subplots(figsize=(W1, 2.5))
for j, (reg, col, mk, off) in enumerate((('JL', C['blue'], 'o', -0.15), ('FJ', C['orange'], 's', 0.15))):
    for i, m in enumerate(an):
        r = ab[reg][m]; ax.plot(r['ci'], [i + off] * 2, color=col, lw=1.2, solid_capstyle='round')
        ax.scatter(r['rel'], i + off, color=col, marker=mk, s=16, edgecolor='white', linewidths=0.5, zorder=4,
                   label=(T[reg].split('（')[0].split(' (')[0] if i == 0 else None))
ax.axvline(0, color=C['dark'], lw=0.7)
ax.set_yticks(range(len(an))); ax.set_yticklabels([nm(m) + f' ({ab["JL"][m]["n_seeds"]})' for m in an]); ax.invert_yaxis()
ax.set_xlabel(T['abl']); ax.grid(axis='y', visible=False); ax.legend(frameon=False, loc='lower right')
save(fig, 'fig_ablation')

# ---------------------------------------------------------------- 6 two stochastic components across scores
keys = [('CRPS', 'CRPS'), ('MAE', 'MAE'), ('ES', 'ES'), ('VS', 'VS'), ('IS80', 'IS$_{80}$'), ('IS90', 'IS$_{90}$'),
        ('day_CRPS', 'Daily CRPS' if LANG == 'en' else '日均 CRPS')]
fig, ax = plt.subplots(figsize=(W1, 2.1)); x = np.arange(len(keys)); w = 0.38
for j, (comp, lab, col) in enumerate((('short_diffusion', T['short'], C['blue']), ('slow_offset', T['slow'], C['orange']))):
    r = D['multiscale'][comp]; v = [r[k]['rel'] for k, _ in keys]; lo = [r[k]['ci'][0] for k, _ in keys]; hi = [r[k]['ci'][1] for k, _ in keys]
    xs = x + (j - 0.5) * w
    ax.bar(xs, v, width=w - 0.04, color=col, label=lab, zorder=2, edgecolor='white', linewidth=0.6)
    ax.errorbar(xs, v, yerr=[np.array(v) - lo, np.array(hi) - v], fmt='none', ecolor=C['dark'], elinewidth=0.7, capsize=1.5, zorder=3)
    for xi, vi, hi_ in zip(xs, v, hi): ax.text(xi, hi_ + 0.15, f'{vi:.2f}', ha='center', va='bottom', fontsize=5.6, color=C['ink2'])
ax.axhline(0, color=C['dark'], lw=0.7)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in keys]); ax.set_ylabel(T['ms']); ax.grid(axis='x', visible=False)
ax.legend(frameon=False, loc='upper left')
save(fig, 'fig_components')

# ---------------------------------------------------------------- 7 example trajectories
fig, axs = plt.subplots(2, 2, figsize=(W2, 3.4), sharex=True, sharey=True)
t = (np.arange(96) + 1) / 4
for r_, k in enumerate(('median', 'p90')):
    e = D['examples'][k]; o = np.array(e['obs'])
    for c_, (key, col, ttl, cr) in enumerate((('ours', C['blue'], T['ours'], e['crps_ours']), ('transformer', C['gray'], T['tf'], e['crps_transformer']))):
        ax = axs[r_, c_]; q = np.array(e[key])
        ax.fill_between(t, q[0], q[6], color=col, alpha=0.18, linewidth=0, label='90%')
        ax.fill_between(t, q[1], q[5], color=col, alpha=0.30, linewidth=0, label='80%')
        ax.fill_between(t, q[2], q[4], color=col, alpha=0.45, linewidth=0, label='50%')
        ax.plot(t, q[3], color=col if key == 'ours' else C['dark'], lw=1.2, label=T['median'])
        ax.plot(t, o, color='black', lw=1.0, ls=(0, (3, 1.5)), label=T['obs'])
        ax.set_title(f'{ttl} — {T["tmed"] if k == "median" else T["tp90"]}, CRPS {cr:.3f}', fontsize=7.5)
        ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 4)); ax.set_ylim(0, 1.05)
        if c_ == 0: ax.set_ylabel(T['power'])
        if r_ == 1: ax.set_xlabel(T['hour'])
axs[0, 0].legend(frameon=False, loc='upper left', ncol=5, fontsize=6.3)
fig.tight_layout(); save(fig, 'fig_examples')
print('FIGS_DONE', OUT)
