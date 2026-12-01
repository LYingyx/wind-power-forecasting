"""Scatter plots of the 29 moderate-quality Jiangxi farms (region_qc/jx/jx_moderate.json): hourly power / capacity vs ERA5 100 m
speed, 2024 (blue) and 2025 (green), lines = 1 m/s bin medians; the pooled Jilin+Fujian source curve (gpow_pool_jlfj) in black dashes.
Farms ordered by the ERA5 S-curve R^2 (r2m, low -> high). Same data as the model: jiangxi_moderate29.h5 (15-min means of 5-min data,
hourly = the :00 value) and the Jiangxi ERA5 crop. Also a location map.
Output: region_qc/jx/jx_moderate_scatter_p{1,2}.png, jx_moderate_map.png"""
import json, numpy as np, pandas as pd, h5py
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Serif CJK SC', 'WenQuanYi Zen Hei', 'SimHei', 'DejaVu Sans']; plt.rcParams['axes.unicode_minus'] = False
RUN = '/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120'
OD = f'{RUN}/output/region_qc/jx'
sel = json.load(open(f'{OD}/jx_moderate.json')); F = sel['farms']
allm = pd.read_csv(f'{OD}/jx_qc_metrics.csv').set_index('id')
with h5py.File('/shared_data_ssd3/liying/cf_proto/jx/jiangxi_moderate29.h5', 'r') as h:
    mw = h['power/station_mw'][:]; cap = h['stations/capacity_mw'][:]; ids = h['stations/id'][:]
assert [int(f['id']) for f in F] == list(ids)
cf = (mw / cap)[::4]                                                  # hourly (:00) from 2024-01-01 00 BJT
W = np.load('/shared_data_ssd3/liying/jiangxi_qc/era5_100m_2024_2025.npy', mmap_mode='r')   # hourly from 2024-01-01 00 UTC
LAT = 30.75 - 0.25 * np.arange(26); LON = 113.25 + 0.25 * np.arange(20)
P = np.load('/shared_data_ssd3/liying/cf_proto/gpow_pool_jlfj.npz')
yr = pd.date_range('2024-01-01 00:00', periods=len(cf), freq='h').year.values
BINS = np.arange(0, 21, 1.0); YC = {2024: '#1f77b4', 2025: '#2ca02c'}


def era5(lat, lon):
    i = (LAT[0] - lat) / 0.25; j = (lon - LON[0]) / 0.25; i0, j0 = int(i), int(j); a, b = i - i0, j - j0
    bl = lambda k: ((1 - a) * (1 - b) * W[:, k, i0, j0] + (1 - a) * b * W[:, k, i0, j0 + 1] + a * (1 - b) * W[:, k, i0 + 1, j0] + a * b * W[:, k, i0 + 1, j0 + 1])
    ws = np.sqrt(bl(0) ** 2 + bl(1) ** 2)                             # UTC hours; BJT hour t <-> UTC t - 8
    out = np.full(len(cf), np.nan); out[8:] = ws[:len(cf) - 8]; return out


for pg, chunk in enumerate((range(0, 16), range(16, len(F)))):
    fig, axs = plt.subplots(4, 4, figsize=(18, 16)); axs = axs.ravel()
    for ax, s in zip(axs, chunk):
        f = F[s]; ws = era5(f['lat'], f['lon']); ph = cf[:, s]
        for y in (2024, 2025):
            m = (yr == y) & np.isfinite(ph) & np.isfinite(ws); idx = np.flatnonzero(m)
            pick = np.random.default_rng(0).choice(idx, min(3000, len(idx)), replace=False)
            ax.scatter(ws[pick], ph[pick], s=2, alpha=0.25, color=YC[y])
            med = [np.nanmedian(ph[m & (ws >= lo) & (ws < lo + 1)]) if (m & (ws >= lo) & (ws < lo + 1)).sum() >= 10 else np.nan for lo in BINS[:-1]]
            ax.plot(BINS[:-1] + 0.5, med, color=YC[y], lw=2, label=f'{y}')
        ax.plot(P['u'], P['g'], 'k--', lw=1.2, label='吉林+福建共享曲线')
        ax.set_xlim(0, 20); ax.set_ylim(-0.05, 1.25); ax.axhline(1, color='k', lw=0.5, ls=':')
        st = {'keep': '保留', 'review': '待定'}[f['status']]
        ax.set_title(f"{f['id']}  {f['cap']:.0f}MW  R²={f['r2m']:.2f}  [{st}]", fontsize=10, color='#000000' if f['status'] == 'keep' else '#d08000')
        if f['why']: ax.text(0.02, 0.93, f['why'][:60], transform=ax.transAxes, fontsize=7, color='#d08000')
        ax.set_xlabel('ERA5 100 m 风速 (m/s)', fontsize=8); ax.set_ylabel('功率 / 装机', fontsize=8); ax.legend(fontsize=7, loc='lower right')
    for ax in axs[len(chunk):]: ax.axis('off')
    fig.suptitle(f'江西中等质量风场（29 个，按 ERA5 功率曲线 R² 由低到高排列）第 {pg + 1}/2 页；橙色标题 = 筛查中的"待定"', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(f'{OD}/jx_moderate_scatter_p{pg + 1}.png', dpi=80); plt.close(fig)

# location map: all 78 Jiangxi wind farms grey, the 29 selected coloured by R^2
fig, ax = plt.subplots(figsize=(7, 8))
ax.scatter(allm['lon'], allm['lat'], s=15, color='#bbbbbb', label='其他江西风场')
sc = ax.scatter([f['lon'] for f in F], [f['lat'] for f in F], c=[f['r2m'] for f in F], s=[20 + f['cap'] / 2 for f in F], cmap='viridis',
                edgecolor='k', label='选中的 29 个（点大小 ∝ 装机）')
for f in F: ax.annotate(str(f['id'])[2:5], (f['lon'], f['lat']), fontsize=6, xytext=(3, 3), textcoords='offset points')
plt.colorbar(sc, label='ERA5 功率曲线 R²'); ax.set_xlabel('经度'); ax.set_ylabel('纬度'); ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2)
ax.set_title('江西风场位置（标注 = 编号第 3–5 位）'); fig.tight_layout(); fig.savefig(f'{OD}/jx_moderate_map.png', dpi=100); plt.close(fig)
# reference farms: one page of scatter plots, same style
REFS = json.load(open(f'{OD}/jx_reference.json'))['farms']
with h5py.File('/shared_data_ssd3/liying/cf_proto/jxref/jiangxi_ref8.h5', 'r') as h: cfr = (h['power/station_mw'][:] / h['stations/capacity_mw'][:])[::4]
fig, axs = plt.subplots(2, 4, figsize=(18, 8.5)); axs = axs.ravel()
for ax, (s, f) in zip(axs, enumerate(REFS)):
    ws = era5(f['lat'], f['lon']); ph = cfr[:, s]
    for y in (2024, 2025):
        m = (yr == y) & np.isfinite(ph) & np.isfinite(ws); idx = np.flatnonzero(m)
        if not len(idx): continue
        pick = np.random.default_rng(0).choice(idx, min(3000, len(idx)), replace=False); ax.scatter(ws[pick], ph[pick], s=2, alpha=0.25, color=YC[y])
        med = [np.nanmedian(ph[m & (ws >= lo) & (ws < lo + 1)]) if (m & (ws >= lo) & (ws < lo + 1)).sum() >= 10 else np.nan for lo in BINS[:-1]]
        ax.plot(BINS[:-1] + 0.5, med, color=YC[y], lw=2, label=f'{y}')
    ax.plot(P['u'], P['g'], 'k--', lw=1.2, label='吉林+福建共享曲线'); ax.set_xlim(0, 20); ax.set_ylim(-0.05, 1.25); ax.axhline(1, color='k', lw=0.5, ls=':')
    ax.set_title(f"参考 {f['id']}  {f['cap']:.0f}MW  R²={f['r2m']:.2f}  ({f['lat']:.2f}N)", fontsize=10, color='#c0392b')
    ax.set_xlabel('ERA5 100 m 风速 (m/s)', fontsize=8); ax.set_ylabel('功率 / 装机', fontsize=8); ax.legend(fontsize=7, loc='lower right')
fig.suptitle('江西区域参考风场（8 个，高质量、与 29 个目标风场不重叠；按纬度由北到南）', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(f'{OD}/jx_reference_scatter.png', dpi=80); plt.close(fig)
# map with targets and references
fig, ax = plt.subplots(figsize=(7, 8.5))
ax.scatter(allm['lon'], allm['lat'], s=15, color='#bbbbbb', label='其他江西风场')
sc = ax.scatter([f['lon'] for f in F], [f['lat'] for f in F], c=[f['r2m'] for f in F], s=[20 + f['cap'] / 2 for f in F], cmap='viridis', edgecolor='k', label='目标风场 29 个（颜色 = R²）')
ax.scatter([f['lon'] for f in REFS], [f['lat'] for f in REFS], marker='*', s=260, color='#e74c3c', edgecolor='k', label='参考风场 8 个')
for f in F + REFS: ax.annotate(str(f['id'])[2:5], (f['lon'], f['lat']), fontsize=6, xytext=(3, 3), textcoords='offset points')
plt.colorbar(sc, label='ERA5 功率曲线 R²（目标风场）'); ax.set_xlabel('经度'); ax.set_ylabel('纬度')
ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2); ax.set_title('江西：目标风场与参考风场（标注 = 编号第 3–5 位）')
fig.tight_layout(); fig.savefig(f'{OD}/jx_moderate_map.png', dpi=100); plt.close(fig)
print('saved', OD)
