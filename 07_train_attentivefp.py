"""2nd graph model: AttentiveFP (attention aggregation + GRU readout) -- a different
inductive bias than the GIN, on the high-value graph representation. Single-seed
5-fold for a fast read: solo MAE, correlation, and blend contribution. Reuses folds."""
import time, numpy as np, pandas as pd, torch, torch.nn.functional as F
from rdkit import Chem, RDLogger
from sklearn.metrics import mean_absolute_error
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import AttentiveFP
RDLogger.DisableLog("rdApp.*")

DATA, SEED, N_FOLDS = "00_data/open", 42, 5
EPOCHS, BS, PATIENCE = 50, 512, 12
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED); np.random.seed(SEED)

ATOMS = ["B","C","N","O","F","Si","P","S","Cl","Br","I"]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
       Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
def oh(v, ch): return [int(v == c) for c in ch] + [int(v not in ch)]
def atom_f(a): return (oh(a.GetSymbol(), ATOMS) + oh(a.GetDegree(), [0,1,2,3,4,5])
                       + oh(a.GetTotalNumHs(), [0,1,2,3,4]) + oh(a.GetHybridization(), HYB)
                       + [a.GetFormalCharge(), int(a.GetIsAromatic()), int(a.IsInRing())])
def bond_f(b): return oh(b.GetBondType(), BONDS) + [int(b.GetIsConjugated()), int(b.IsInRing())]
ADIM = len(atom_f(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
EDIM = len(bond_f(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))

def to_data(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None or m.GetNumAtoms() == 0:
        return Data(x=torch.zeros((1, ADIM)), edge_index=torch.empty((2, 0), dtype=torch.long),
                    edge_attr=torch.zeros((0, EDIM)))
    x = torch.tensor([atom_f(a) for a in m.GetAtoms()], dtype=torch.float)
    s_, d_, ea = [], [], []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx(); bf = bond_f(b)
        s_ += [i, j]; d_ += [j, i]; ea += [bf, bf]
    ei = torch.tensor([s_, d_], dtype=torch.long) if s_ else torch.empty((2, 0), dtype=torch.long)
    eat = torch.tensor(ea, dtype=torch.float) if ea else torch.zeros((0, EDIM))
    return Data(x=x, edge_index=ei, edge_attr=eat)

t = time.time()
canon = pd.read_csv(f"{DATA}/train/train_all_feature.csv", usecols=["id"])["id"].to_numpy()
tr = pd.read_csv(f"{DATA}/train/train.csv").set_index("id").loc[canon]
te = pd.read_csv(f"{DATA}/test/test_all_feature.csv", usecols=["id", "smiles"])
y = tr["hERG_inhibition"].to_numpy(np.float32); ym, ys = y.mean(), y.std()
gtr = [to_data(s) for s in tr["smiles"]]
for g, yi in zip(gtr, y):
    g.y = torch.tensor([(yi - ym) / ys], dtype=torch.float)
gte = [to_data(s) for s in te["smiles"]]
folds = np.load("folds.npy")
print(f"built graphs (atom {ADIM}, edge {EDIM}) in {time.time()-t:.0f}s", flush=True)

def predict(model, loader):
    model.eval(); out = []
    with torch.no_grad():
        for b in loader:
            b = b.to(dev)
            out.append(model(b.x, b.edge_index, b.edge_attr, b.batch).cpu().numpy())
    return np.concatenate(out).reshape(-1) * ys + ym

oof = np.zeros(len(y)); test = np.zeros(len(gte))
te_loader = DataLoader(gte, batch_size=512, shuffle=False)
for f in range(N_FOLDS):
    tri, vai = np.where(folds != f)[0], np.where(folds == f)[0]
    tl = DataLoader([gtr[i] for i in tri], batch_size=BS, shuffle=True)
    vl = DataLoader([gtr[i] for i in vai], batch_size=512, shuffle=False)
    model = AttentiveFP(in_channels=ADIM, hidden_channels=128, out_channels=1,
                        edge_dim=EDIM, num_layers=3, num_timesteps=1, dropout=0.2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    best, bo, bt, wait = 1e9, None, None, 0
    for ep in range(EPOCHS):
        model.train()
        for b in tl:
            b = b.to(dev)
            opt.zero_grad()
            F.l1_loss(model(b.x, b.edge_index, b.edge_attr, b.batch).reshape(-1), b.y.reshape(-1)).backward()
            opt.step()
        sched.step()
        pv = predict(model, vl); mae = mean_absolute_error(y[vai], pv)
        if mae < best - 1e-4:
            best, wait, bo, bt = mae, 0, pv, predict(model, te_loader)
        else:
            wait += 1
            if wait >= PATIENCE: break
    oof[vai] = bo; test += bt / N_FOLDS
    print(f"  fold{f} MAE {best:.4f}", flush=True)

print(f"\nAttentiveFP OOF MAE {mean_absolute_error(y, oof):.4f}  (GIN was 8.8419)", flush=True)
np.save("oof_afp.npy", oof); np.save("test_afp.npy", np.clip(test, y.min(), y.max()))
print("--- correlation with existing ---", flush=True)
for n in ["mlp2v", "gnn"]:
    o = np.load(f"oof_{n}.npy")
    print(f"  vs {n:5s}: {np.corrcoef(oof - y, o - y)[0,1]:.3f}", flush=True)
import itertools
def simplex(arrs):
    M = np.column_stack(arrs); b = (1e9, None)
    for c in itertools.product(range(21), repeat=M.shape[1]):
        if sum(c) != 20: continue
        w = np.array(c) / 20; m = mean_absolute_error(y, M @ w)
        if m < b[0]: b = (m, w)
    return b
base = [np.load(f"oof_{n}.npy") for n in ["mlp", "mlp2", "mlp2v", "gnn"]]
b4 = simplex(base); b5 = simplex(base + [oof])
print(f"\nblend 4-model {b4[0]:.4f} -> +AttentiveFP {b5[0]:.4f} (w_afp={b5[1][-1]:.2f})", flush=True)
