"""Ablation runner (copy of astafn_run_jilin.py, i.e. run_jilin.py on the node) with three extra switches:
  --farm_idx i : single-farm training/evaluation (station axis sliced to farm i of the 53, N = 1, adjacency [[1]]; scalers
                 computed on that farm only) -> ASTAFN without any neighbouring-farm information, trained per farm;
  --no_graph   : joint training but no inter-farm message passing (predefined supports = identity, adaptive adjacency = identity);
  --k 1        : (existing flag) only the nearest grid point instead of k = 2.
All ablations use --null nan (compare with the joint run tag nanmask).
Original docstring: Runner for the official ASTAFN code (github.com/xubihe-bjtu/ASTAFN) on the Jilin wind-farm data.
Copied from run_g.py + Trainer/trainer.py with only these changes:
  * Trainer imports only models/ASTAFN.py (the repo does not ship the baseline model files it imports);
  * --null selects the label mask of masked_mae: '0' = official (labels equal to 0 are masked; our missing/cleaned
    labels are written as 0, as in the official preprocessing), 'nan' = only missing labels masked (true zero power kept);
  * test predictions (inverse-transformed, [S, L, N]) are saved for external evaluation.
Hyper-parameters default to the official GUANGDONG train_u.sh (batch 16, k 2, 2 layers, d_model 64, dropout 0.01,
100 epochs, lr 1e-3, weight decay 1e-4); seq_len = pre_len = 96 (24 h history -> 24 h day-ahead at 15 min)."""
import warnings, argparse, os, random, sys, time
import numpy as np, torch, torch.optim as optim
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import tabulate  # noqa: F401  (only used by the repo's print_args helper)
except ImportError:   # avoid modifying the shared environment: provide a stub module
    import types; _t = types.ModuleType('tabulate'); _t.tabulate = lambda *a, **k: ''; sys.modules['tabulate'] = _t
from data_provider.load_dataset import load_dataset
from script.utils import load_adj
from script.metric import masked_mae

warnings.filterwarnings('ignore')
p = argparse.ArgumentParser()
p.add_argument('--data_path', default='./dataset/JILIN'); p.add_argument('--save_path', default='./save/JILIN')
p.add_argument('--device', default='cuda:0'); p.add_argument('--batch_size', type=int, default=16)
p.add_argument('--k', type=int, default=2); p.add_argument('--target', type=int, default=0)
p.add_argument('--d_align', type=int, default=16); p.add_argument('--num_layer', type=int, default=2)
p.add_argument('--seq_len', type=int, default=96); p.add_argument('--pre_len', type=int, default=96)
p.add_argument('--d_model', type=int, default=64); p.add_argument('--in_dim', type=int, default=4)
p.add_argument('--out_dim', type=int, default=1); p.add_argument('--pan_in_dim', type=int, default=4)
p.add_argument('--dropout', type=float, default=0.01); p.add_argument('--lr', type=float, default=0.001)
p.add_argument('--weight_decay', type=float, default=0.0001); p.add_argument('--num_nodes', type=int, default=53)
p.add_argument('--epochs', type=int, default=100); p.add_argument('--mark_dim', type=int, default=5)
p.add_argument('--gcn_bool', default=True); p.add_argument('--addaptadj', default=True)
p.add_argument('--null', default='0', choices=['0', 'nan']); p.add_argument('--tag', default='official')
p.add_argument('--seed', type=int, default=42)
p.add_argument('--farm_idx', type=int, default=-1); p.add_argument('--no_graph', action='store_true')
args = p.parse_args()
args.cpan_path = f'{args.data_path}/pan_lat_lon.npy'; args.cera_path = f'{args.data_path}/era_lat_lon.npy'
args.csta_path = f'{args.data_path}/obs_lat_lon.npy'; args.adj_path = f'{args.data_path}/sensor_graph/adj_mat.pkl'


def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed); random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


set_seed(args.seed)
import types, data_provider.load_dataset as LD
FI = args.farm_idx
if FI >= 0:   # slice the station axis when the official loader reads the files
    class _NP:
        def __getattr__(self, k): return getattr(np, k)
        def load(self, p, **kw):
            d = np.load(p, **kw); b = os.path.basename(str(p))
            if b in ('train.npz', 'val.npz', 'test.npz'):
                return {k: (d[k][:, :, [FI]] if k in ('obs_his', 'obs_fut') else d[k]) for k in d.files}
            if str(p) == args.csta_path: return d[[FI]]
            return d
    LD.np = _NP(); args.num_nodes = 1
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'ASTAFN.py'), encoding='utf-8').read()
if args.no_graph:
    for a, b in [('adp_h = F.softmax(F.relu(torch.mm(nodevec1, nodevec2.T)), dim=1)', 'adp_h = torch.eye(nodevec1.shape[0], device=nodevec1.device)'),
                 ('adp_f = F.softmax(F.relu(torch.mm(nodevec3, nodevec4.T)), dim=1)', 'adp_f = torch.eye(nodevec3.shape[0], device=nodevec3.device)')]:
        assert src.count(a) == 1; src = src.replace(a, b)
ASTAFN = types.ModuleType('ASTAFN_abl'); exec(compile(src, 'models/ASTAFN.py', 'exec'), ASTAFN.__dict__)
device = torch.device(args.device)
NULL = 0.0 if args.null == '0' else np.nan
if FI >= 0 or args.no_graph:
    n_ = 1 if FI >= 0 else args.num_nodes
    predefined_A = [torch.eye(n_).to(device) for _ in range(2)]
else:
    predefined_A = [torch.tensor(a).to(device) for a in load_adj(pkl_filename=args.adj_path)]
data = load_dataset(args.data_path, args.target, args.batch_size, args)
if args.null == '0':   # official convention: missing labels are 0 and masked by masked_mae(null_val=0)
    for c in ['train', 'val', 'test']:
        for L in [data[f'{c}_loader']]:
            L.obs_fut = np.nan_to_num(L.obs_fut, nan=0.0); L.obs_fut_s = L.obs_fut
target_scaler = data['target_scaler']
model = ASTAFN.Model(args, predefined_A).float().to(device)
opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
os.makedirs(args.save_path, exist_ok=True)
pth = f'{args.save_path}/ASTAFN_{args.tag}_best.pth'


def to_t(obs_his, obs_fut, era_his, pan_fut):
    return (torch.Tensor(obs_his.astype(float)).to(device).permute(0, 3, 2, 1),
            torch.Tensor(obs_fut.astype(float)).to(device).permute(0, 3, 2, 1),
            torch.Tensor(era_his.astype(float)).to(device).permute(0, 4, 2, 3, 1),
            torch.Tensor(pan_fut.astype(float)).to(device).permute(0, 4, 2, 3, 1))


best, best_ep, hist = 1e9, -1, []
for ep in range(args.epochs):
    t0 = time.time(); model.train(); data['train_loader'].shuffle(); tl = []
    for obs_his, obs_fut, era_his, pan_fut, index, csta, cera, cpan in data['train_loader'].get_iterator():
        oh, of, eh, pf = to_t(obs_his, obs_fut, era_his, pan_fut)
        opt.zero_grad()
        out = model(oh, eh, pf, csta.astype(float), cera.astype(float), cpan.astype(float))
        pred = target_scaler.inverse_transform(out); real = of[:, [args.target]]
        loss = masked_mae(pred, real, NULL); loss.backward(); opt.step(); tl.append(loss.item())
    model.eval(); vl = []
    with torch.no_grad():
        for obs_his, obs_fut, era_his, pan_fut, index, csta, cera, cpan in data['val_loader'].get_iterator():
            oh, of, eh, pf = to_t(obs_his, obs_fut, era_his, pan_fut)
            out = model(oh, eh, pf, csta.astype(float), cera.astype(float), cpan.astype(float))
            vl.append(masked_mae(target_scaler.inverse_transform(out), of[:, [args.target]], NULL).item())
    mv = float(np.mean(vl)); hist.append(mv)
    if mv < best: best, best_ep = mv, ep; torch.save(model.state_dict(), pth)
    print(f'epoch {ep} train {np.mean(tl):.4f} val {mv:.4f} best {best:.4f}@{best_ep} {time.time() - t0:.1f}s', flush=True)
model.load_state_dict(torch.load(pth, map_location='cpu'))
model.eval(); outs = []
with torch.no_grad():
    for obs_his, obs_fut, era_his, pan_fut, index, csta, cera, cpan in data['test_loader'].get_iterator():
        oh, of, eh, pf = to_t(obs_his, obs_fut, era_his, pan_fut)
        outs.append(model(oh, eh, pf, csta.astype(float), cera.astype(float), cpan.astype(float)))
yhat = target_scaler.inverse_transform(torch.cat(outs, 0)).permute(0, 3, 2, 1)[..., 0].cpu().numpy()   # [S_pad, L, N]
ntest = np.load(f'{args.data_path}/test.npz')['obs_fut'].shape[0]
np.save(f'{args.save_path}/test_pred_{args.tag}.npy', yhat[:ntest])
np.save(f'{args.save_path}/val_curve_{args.tag}.npy', np.array(hist))
print('DONE best val', best, 'epoch', best_ep, flush=True)
