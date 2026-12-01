"""Figures of the Jiangxi regional diagnosis (region_phys_diag.py, region_nwp_diag.py, sde_jx_diag.py).
Output: <cf_proto>/phys_diag/fig_{regions,jx_physics,sde_jx}.png"""
import json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'SimHei', 'DejaVu Sans']; plt.rcParams['axes.unicode_minus'] = False
for k, v in {'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
             'axes.edgecolor': '#9c9c9c', 'axes.labelcolor': '#333333', 'xtick.color': '#555555', 'ytick.color': '#555555', 'font.size': 10}.items():
    plt.rcParams[k] = v
D = Path('/shared_data_ssd3/liying/cf_proto/phys_diag')
G = ['JL', 'FJ', 'JX', 'JXREF']; NAME = {'JL': '吉林 53', 'FJ': '福建 37', 'JX': '江西目标 29', 'JXREF': '江西参考 8'}
COL = {'JL': '#257de0', 'FJ': '#f47230', 'JX': '#00b894', 'JXREF': '#f2a600'}; MK = {'JL': 'o', 'FJ': 's', 'JX': 'D', 'JXREF': '^'}
P = {g: json.load(open(D / f'{g}.json')) for g in G}
BL = ['0–3', '3–6', '6–9', '9–12', '12–15', '15–18', '18–21', '21–24']

# ---- figure 1: the four groups
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
a = ax[0, 0]
for i, g in enumerate(G):
    s = np.array([x['s'] for x in P[g]]); j = np.random.default_rng(i).uniform(-0.18, 0.18, len(s))
    a.scatter(i + j, s, s=22, color=COL[g], marker=MK[g], edgecolor='white', linewidth=0.8, zorder=3)
    a.plot([i - 0.28, i + 0.28], [np.median(s)] * 2, color='#333333', lw=2, zorder=4); a.text(i + 0.32, np.median(s), f'{np.median(s):.2f}', va='center', fontsize=9, color='#333333')
a.axhline(1, color='#9c9c9c', lw=1, ls='--'); a.set_xticks(range(4)); a.set_xticklabels([NAME[g] for g in G]); a.grid(axis='x', visible=False)
a.set_ylabel('等效风速放大系数 s'); a.set_title('(a) 每个风场的 s（横线 = 中位数；s = 1 即符合吉林+福建共享曲线）', fontsize=10, loc='left')
a = ax[0, 1]
for g in G:
    y = np.nanmedian([x['s_blk'] for x in P[g]], 0); a.plot(range(8), y, color=COL[g], lw=2, marker=MK[g], ms=7, label=NAME[g])
a.set_xticks(range(8)); a.set_xticklabels(BL); a.set_xlabel('北京时间（3 h 时段）'); a.set_ylabel('s（各风场中位数）'); a.legend(fontsize=8, frameon=False)
a.set_title('(b) s 的日变化：江西夜间明显更大', fontsize=10, loc='left')
a = ax[1, 0]; SE = ['DJF', 'MAM', 'JJA', 'SON']; SN = ['冬', '春', '夏', '秋']
for g in G:
    y = [np.nanmedian([x['s_season'][s] for x in P[g]]) for s in SE]; a.plot(range(4), y, color=COL[g], lw=2, marker=MK[g], ms=7, label=NAME[g])
a.set_xticks(range(4)); a.set_xticklabels(SN); a.set_ylabel('s（各风场中位数）'); a.legend(fontsize=8, frameon=False)
a.set_title('(c) s 的季节变化：江西冬季最小', fontsize=10, loc='left')
a = ax[1, 1]
for g in G:
    y = 100 * np.nanmedian([x['low_at_wind_month'] for x in P[g]], 0); a.plot(range(1, 13), y, color=COL[g], lw=2, marker=MK[g], ms=7, label=NAME[g])
a.set_xticks(range(1, 13)); a.set_xlabel('月份（两省/两年合并）'); a.set_ylabel('有风低出力占比 (%)'); a.legend(fontsize=8, frameon=False)
a.set_title('(d) 按风速应出力 ≥ 50% 而实测 < 5% 的小时占比', fontsize=10, loc='left')
fig.tight_layout(); fig.savefig(D / 'fig_regions.png', dpi=110); plt.close(fig)

# ---- figure 2: Jiangxi physics (37 farms)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
for a, (k, lab) in zip(ax, (('tower80_over_era5', '测风塔 80 m 实测风速 / ERA5 100 m 风速'), ('elev_m', '测风塔海拔（由站点气压换算，m）'))):
    for g in ('JX', 'JXREF'):
        x = np.array([r.get(k, np.nan) if r.get(k) is not None else np.nan for r in P[g]], float); y = np.array([r['s'] for r in P[g]])
        a.scatter(x, y, s=46, color=COL[g], marker=MK[g], edgecolor='white', linewidth=1, label=NAME[g], zorder=3)
    if k == 'tower80_over_era5':
        xx = np.linspace(0.9, 2.2, 10); a.plot(xx, xx, color='#9c9c9c', lw=1, ls='--'); a.text(1.95, 1.98, 's = 塔/ERA5', fontsize=8, color='#777777')
    a.set_xlabel(lab); a.set_ylabel('等效风速放大系数 s'); a.legend(fontsize=8, frameon=False)
ax[0].set_title('(a) s 与实测风速被低估的程度（Spearman 0.51, p = 0.002）', fontsize=10, loc='left')
ax[1].set_title('(b) s 与海拔（Spearman 0.29, p = 0.08）', fontsize=10, loc='left')
fig.tight_layout(); fig.savefig(D / 'fig_jx_physics.png', dpi=110); plt.close(fig)

# ---- figure 3: frozen Jilin farm-agnostic SDE in Jiangxi (2025 test year, clean days)
S = {s: json.load(open(D / f'sde_jx_s{s}.json')) for s in (0, 1, 2)}; SC = {0: '#257de0', 1: '#f47230', 2: '#00b894'}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
a = ax[0]
y = np.nanmedian([x['s_blk'] for x in P['JX']], 0); a.plot(range(8), y, color='#333333', lw=2, marker='o', ms=7)
a.set_xticks(range(8)); a.set_xticklabels(BL, fontsize=8); a.set_ylabel('s（江西目标风场中位数）'); a.set_xlabel('北京时间')
a.set_title('(a) 物理诊断：s 的日变化（只用数据）', fontsize=10, loc='left')
a = ax[1]
for s in (0, 1, 2):
    a.plot(range(8), S[s]['JX']['2025']['bias_blk_mean'], color=SC[s], lw=2, marker='o', ms=7, label=f'种子 {s}')
a.axhline(0, color='#9c9c9c', lw=1); a.set_xticks(range(8)); a.set_xticklabels(BL, fontsize=8); a.set_xlabel('北京时间')
a.set_ylabel('偏差 = 实测 - 集合均值（出力系数）'); a.legend(fontsize=8, frameon=False)
a.set_title('(b) 冻结 SDE 的偏差日变化：形状与 (a) 一致，水平随种子漂移', fontsize=10, loc='left')
a = ax[2]
for s in (0, 1, 2):
    a.plot(range(8), S[s]['JX']['2025']['cov_blk_mean'], color=SC[s], lw=2, marker='o', ms=7, label=f'种子 {s}')
a.axhline(0.8, color='#9c9c9c', lw=1, ls='--'); a.text(0.1, 0.78, '名义 0.80', fontsize=8, color='#777777', va='top')
a.set_xticks(range(8)); a.set_xticklabels(BL, fontsize=8); a.set_xlabel('北京时间'); a.set_ylabel('80% 区间覆盖率'); a.set_ylim(0.2, 0.9); a.legend(fontsize=8, frameon=False)
a.set_title('(c) 覆盖率：严重偏窄', fontsize=10, loc='left')
fig.tight_layout(); fig.savefig(D / 'fig_sde_jx.png', dpi=110); plt.close(fig)
print('saved')
