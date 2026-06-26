"""Decorrelated model: GIN graph neural net on RDKit molecular graphs.
Single seed per fold, L1 loss, reuses folds.npy. Builds graphs once.
Saves oof_gnn.npy / test_gnn.npy / submission_gnn.csv. Relative paths (Colab-ok)."""
import time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from rdkit import Chem
from rdkit import RDLogger
from sklearn.metrics import mean_absolute_error
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_mean_pool, global_add_pool
RDLogger.DisableLog("rdApp.*")

DATA, SEED, N_FOLDS = "00_data/open", 42, 5
EPOCHS, BS, PATIENCE = 80, 512, 18
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED); np.random.seed(SEED)

ATOMS = ["B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
       Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]
def onehot(v, choices): return [int(v == c) for c in choices] + [int(v not in choices)]
def atom_feats(a):
    return (onehot(a.GetSymbol(), ATOMS) + onehot(a.GetDegree(), [0,1,2,3,4,5])
            + onehot(a.GetTotalNumHs(), [0,1,2,3,4]) + onehot(a.GetHybridization(), HYB)
            + [a.GetFormalCharge(), int(a.GetIsAromatic()), int(a.IsInRing())])
FEAT_DIM = len(atom_feats(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))

def mol_to_data(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() == 0:
        return Data(x=torch.zeros((1, FEAT_DIM)), edge_index=torch.empty((2, 0), dtype=torch.long))
    x = torch.tensor([atom_feats(a) for a in mol.GetAtoms()], dtype=torch.float)
    s, d = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        s += [i, j]; d += [j, i]
    ei = torch.tensor([s, d], dtype=torch.long) if s else torch.empty((2, 0), dtype=torch.long)
    return Data(x=x, edge_index=ei)

t = time.time()
canon = pd.read_csv(f"{DATA}/train/train_all_feature.csv", usecols=["id"])["id"].to_numpy()
tr = pd.read_csv(f"{DATA}/train/train.csv").set_index("id").loc[canon]
te = pd.read_csv(f"{DATA}/test/test_all_feature.csv", usecols=["id", "smiles"])
y = tr["hERG_inhibition"].to_numpy(np.float32)
ym, ys = y.mean(), y.std()
train_graphs = [mol_to_data(s) for s in tr["smiles"]]
for g, yi in zip(train_graphs, y):
    g.y = torch.tensor([(yi - ym) / ys], dtype=torch.float)
test_graphs = [mol_to_data(s) for s in te["smiles"]]
folds = np.load("folds.npy")
print(f"built {len(train_graphs)} train + {len(test_graphs)} test graphs "
      f"(feat_dim {FEAT_DIM}) in {time.time()-t:.1f}s", flush=True)

class GIN(nn.Module):
    def __init__(self, in_dim, hid=256, n_layers=4, dropout=0.2):
        super().__init__()
        self.enc = nn.Linear(in_dim, hid)
        self.convs = nn.ModuleList(); self.bns = nn.ModuleList()
        for _ in range(n_layers):
            mlp = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, hid))
            self.convs.append(GINConv(mlp, train_eps=True)); self.bns.append(nn.BatchNorm1d(hid))
        self.dropout = dropout
        self.head = nn.Sequential(nn.Linear(2*hid, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 1))
    def forward(self, x, edge_index, batch):
        h = self.enc(x)
        for conv, bn in zip(self.convs, self.bns):
            h = F.dropout(F.relu(bn(conv(h, edge_index))), self.dropout, self.training)
        hg = torch.cat([global_mean_pool(h, batch), global_add_pool(h, batch)], 1)
        return self.head(hg).squeeze(-1)

def predict(model, loader):
    model.eval(); out = []
    with torch.no_grad():
        for b in loader:
            b = b.to(dev)
            out.append(model(b.x, b.edge_index, b.batch).cpu().numpy())
    return np.concatenate(out) * ys + ym

oof = np.zeros(len(y)); test = np.zeros(len(test_graphs))
test_loader = DataLoader(test_graphs, batch_size=1024, shuffle=False)
for f in range(N_FOLDS):
    tri, vai = np.where(folds != f)[0], np.where(folds == f)[0]
    tl = DataLoader([train_graphs[i] for i in tri], batch_size=BS, shuffle=True)
    vl = DataLoader([train_graphs[i] for i in vai], batch_size=1024, shuffle=False)
    model = GIN(FEAT_DIM).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    best, bo, bt, wait = 1e9, None, None, 0
    for ep in range(EPOCHS):
        model.train()
        for b in tl:
            b = b.to(dev)
            opt.zero_grad(); F.l1_loss(model(b.x, b.edge_index, b.batch), b.y).backward(); opt.step()
        sched.step()
        pv = predict(model, vl); mae = mean_absolute_error(y[vai], pv)
        if mae < best - 1e-4:
            best, wait, bo, bt = mae, 0, pv, predict(model, test_loader)
        else:
            wait += 1
            if wait >= PATIENCE: break
    oof[vai] = bo; test += bt / N_FOLDS
    print(f"  fold{f} MAE {best:.4f} (best ep {ep-wait})", flush=True)

print(f"GNN OOF MAE {mean_absolute_error(y, oof):.4f}", flush=True)
test = np.clip(test, y.min(), y.max())
np.save("oof_gnn.npy", oof); np.save("test_gnn.npy", test)
sub = pd.read_csv(f"{DATA}/sample_submission.csv")
sub["hERG_inhibition"] = sub["id"].map(pd.Series(test, index=te["id"])).to_numpy()
sub.to_csv("submission_gnn.csv", index=False)
print("saved submission_gnn.csv", flush=True)
