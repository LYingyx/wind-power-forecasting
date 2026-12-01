"""Single-panel paper figures pooled over all evaluated farms (fig_data_pooled.json): fig_baselines, fig_seeds, fig_coverage,
fig_leadtime, fig_ablation. usage: python make_figs_pooled.py OUTDIR en|zh. Palette and style as make_figs.py."""
import json, sys, os, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

B = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/'
OUT, LANG = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
D = json.load(open(B + 'output_summary/fig_data_pooled.json'))
for p in ['/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf', '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc']:
    if os.path.exists(p): fm.fontManager.addfont(p)
fam = ['TeX Gyre Termes', 'Noto Serif CJK JP', 'DejaVu Serif'] if LANG == 'zh' else ['TeX Gyre Termes', 'DejaVu Serif']
plt.rcParams.update({'font.family': fam, 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 6.8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.linewidth': 0.6, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'axes.unicode_minus': False})
C = {'blue': '#257de0', 'orange': '#f47230', 'aqua': '#00b894', 'yellow': '#f2a600', 'magenta': '#ee7fac', 'green': '#008a17',
     'gray': '#9a9a9a', 'dark': '#333333', 'ink2': '#666666'}
W1 = 3.45
ZH = {'Gaussian+copula': '高斯 + copula', 'QR+copula': '分位数回归 + copula', 'WODE+copula': 'WODE + copula', 'Det. CDE+noise': '确定性 CDE + 噪声',
      'GRU (15 min)+noise': 'GRU（15 分钟）+ 噪声', 'GRU (hourly)+noise': 'GRU（小时级）+ 噪声', 'Transformer+noise': 'Transformer + 噪声',
      'TCN+noise': 'TCN + 噪声', 'TiDE+noise': 'TiDE + 噪声', 'TFT+noise': 'TFT + 噪声', 'N-BEATSx+noise': 'N-BEATSx + 噪声',
      'TimeXer+noise': 'TimeXer + 噪声', 'DLinear+noise': 'DLinear + 噪声', 'Residual diffusion': '残差扩散', 'DeepAR': 'DeepAR', 'Ours': '本文',
      'State-independent drift': '漂移不依赖于状态', 'Without diffusion term': '去掉扩散项', 'Without autonomous term': '去掉自主项',
      'Without weather forcing term': '去掉天气强迫项', 'Single drift network': '单一漂移网络', 'Spline weather path': '样条天气路径',
      'Constant diffusion shape': '扩散形状不随功率变化', 'Without CAR(2) perturbation': '去掉 CAR(2) 水平扰动'}
nm = lambda s: ZH.get(s, s) if LANG == 'zh' else s.replace('+', ' + ')
T = {'en': dict(d='CRPS difference to the proposed model (%)', crps='CRPS', nom='Nominal coverage (%)', exc='Empirical $-$ nominal coverage (pp)',
                hour='Hour of forecast day (h)', abl='CRPS change when removed (%)', ev='Evaluation period', dv='Development period'),
     'zh': dict(d='相对本文模型的 CRPS 差（%）', crps='CRPS', nom='名义覆盖率（%）', exc='实际 $-$ 名义覆盖率（百分点）',
                hour='预测日的时刻（h）', abl='去掉后 CRPS 的变化（%）', ev='评价期', dv='开发期')}[LANG]


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)


# baselines
bl = D['baselines']; names = sorted(bl, key=lambda m: bl[m]['rel']); XMAX = 15.0
fig, ax = plt.subplots(figsize=(W1, 3.3))
for i, m in enumerate(names):
    r = bl[m]; v = min(r['rel'], XMAX)
    ax.barh(i, v, height=0.62, color=C['gray'], edgecolor='white', linewidth=0.8, zorder=2)
    if r['rel'] <= XMAX:
        ax.plot([r['ci'][0], min(r['ci'][1], XMAX)], [i, i], color=C['dark'], lw=0.8, zorder=3)
        ps = np.array(r['per_seed']); ax.scatter(ps, i + np.linspace(-0.18, 0.18, len(ps)), s=4, color=C['blue'], alpha=0.75, linewidths=0, zorder=4)
        ax.text(XMAX + 0.4, i, f'{r["rel"]:+.1f}', va='center', fontsize=6.2, color=C['ink2'])
    else:
        ax.text(XMAX - 0.2, i, f'{r["rel"]:+.0f}% →', va='center', ha='right', fontsize=6.2, color='white', zorder=5)
        ax.text(XMAX + 0.4, i, f'{r["rel"]:+.0f}', va='center', fontsize=6.2, color=C['ink2'])
ax.axvline(0, color=C['dark'], lw=0.7); ax.set_xlim(-1.5, XMAX + 2.6); ax.set_yticks(range(len(names))); ax.set_yticklabels([nm(m) for m in names])
ax.set_xlabel(T['d']); ax.grid(axis='y', visible=False)
save(fig, 'fig_baselines')

# seeds
show = ['Ours', 'Gaussian+copula', 'QR+copula', 'WODE+copula', 'Det. CDE+noise', 'Transformer+noise', 'TCN+noise']
fig, ax = plt.subplots(figsize=(W1, 2.2))
for i, m in enumerate(show):
    v = np.array(D['seed_crps'][m]); v = v[np.isfinite(v)]
    ax.scatter(np.full(len(v), i) + np.linspace(-0.2, 0.2, len(v)), v, s=9, color=C['blue'] if m == 'Ours' else C['gray'], linewidths=0, zorder=3)
    ax.plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=C['dark'], lw=1.0, zorder=4)
ax.set_xticks(range(len(show))); ax.set_xticklabels([nm(m) for m in show], rotation=30, ha='right'); ax.set_ylabel(T['crps']); ax.grid(axis='x', visible=False)
save(fig, 'fig_seeds')

# coverage
LV = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
CM = [('Ours', C['blue'], 'o'), ('Gaussian+copula', C['orange'], 's'), ('Transformer+noise', C['aqua'], '^'), ('Residual diffusion', C['magenta'], 'D')]
fig, ax = plt.subplots(figsize=(W1, 2.2))
for m, col, mk in CM:
    cv = D['main'][m]['cover']
    ax.plot(LV, [100 * c - l for c, l in zip(cv, LV)], color=col, lw=1.6, marker=mk, ms=3.6, label=nm(m), markeredgecolor='white', markeredgewidth=0.5,
            zorder=4 if m == 'Ours' else 3)
ax.axhline(0, color=C['dark'], lw=0.7); ax.set_xlabel(T['nom']); ax.set_ylabel(T['exc']); ax.legend(frameon=False, loc='lower left', ncol=2)
save(fig, 'fig_coverage')

# lead time
LM = [('Ours', C['blue'], 'o'), ('Gaussian+copula', C['orange'], 's'), ('QR+copula', C['aqua'], 'v'), ('Det. CDE+noise', C['yellow'], 'P'),
      ('Transformer+noise', C['magenta'], '^'), ('Residual diffusion', C['green'], 'D')]
fig, ax = plt.subplots(figsize=(W1, 2.4))
for m, col, mk in LM:
    ax.plot(np.arange(24) + 0.5, D['lead'][m], color=col, lw=1.9 if m == 'Ours' else 1.2, marker=mk, ms=3, markevery=3, label=nm(m),
            markeredgecolor='white', markeredgewidth=0.4, zorder=5 if m == 'Ours' else 3)
ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 4)); ax.set_xlabel(T['hour']); ax.set_ylabel(T['crps'])
h, l = ax.get_legend_handles_labels(); fig.legend(h, l, frameon=False, loc='lower center', ncol=3, bbox_to_anchor=(0.55, -0.02))
fig.tight_layout(rect=(0, 0.13, 1, 1)); save(fig, 'fig_leadtime')

# ablations
ab = D['ablations']; an = sorted(ab, key=lambda m: -ab[m]['odd']['rel'])
fig, ax = plt.subplots(figsize=(W1, 2.4))
for j, (p, col, mk, off) in enumerate((('odd', C['blue'], 'o', -0.15), ('even', C['orange'], 's', 0.15))):
    for i, m in enumerate(an):
        r = ab[m][p]; ax.plot(r['ci'], [i + off] * 2, color=col, lw=1.2, solid_capstyle='round')
        ax.scatter(r['rel'], i + off, color=col, marker=mk, s=16, edgecolor='white', linewidths=0.5, zorder=4,
                   label=(T['ev'] if p == 'odd' else T['dv']) if i == 0 else None)
ax.axvline(0, color=C['dark'], lw=0.7); ax.set_yticks(range(len(an))); ax.set_yticklabels([nm(m) + f' ({ab[m]["odd"]["n_seeds"]})' for m in an])
ax.invert_yaxis(); ax.set_xlabel(T['abl']); ax.grid(axis='y', visible=False); ax.legend(frameon=False, loc='lower right')
save(fig, 'fig_ablation')
print('POOLED_FIGS_DONE', OUT)
