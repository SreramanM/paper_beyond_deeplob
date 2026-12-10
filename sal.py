"""
sal.py — SAL on FI-2010 NoAuction ZScore (CF_7 only)
====================================================
SAL: DeepLOB backbone + 2x MultiHeadSparseAttention (n_heads=4, top_k=10,
           residual+LN) + LSTM(192,64) + Dropout(0.1) + CosineAnnealingLR
Protocol : Train CF_7 (80%) | Val CF_7 (20%, embargo=100)
           Test CF_7+CF_8+CF_9 (ConcatDataset) — 3-day test, paper Setup 2
Features : 144 (40 LOB raw + 104 derived)
K_INDEX  : CLI arg, default 4 = 100 raw events (k=10 Ntakaris); 0=10, 3=50 raw events
LR       : 3e-3 + CosineAnnealingLR
"""
import argparse, copy, json, os, random, zipfile
from datetime import datetime
import numpy as np, torch, torch.nn as nn
import torch.nn.functional as F

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import ConcatDataset, DataLoader, Dataset

parser = argparse.ArgumentParser()
parser.add_argument("--data",       default="BenchmarkDatasets.zip")
parser.add_argument("--out",        default="sal_zscore_results.json")
parser.add_argument("--epochs",     type=int,   default=100)
parser.add_argument("--batch-size", type=int,   default=64)
parser.add_argument("--lr",         type=float, default=3e-3)
parser.add_argument("--seed",       type=int,   default=42)
parser.add_argument("--k-index",    type=int,   default=4, choices=[0,1,2,3,4],
                    help="Horizon: 0=10, 1=20, 2=30, 3=50, 4=100 raw events")
parser.add_argument("--variant",    default="", help="Tag recorded in the results JSON and used by the runner in the output filename")
parser.add_argument("--patience",   type=int,   default=10, help="Early stopping: stop after this many epochs with no val macro-F1 improvement")
parser.add_argument("--top-k",      type=int,   default=10,
                    help="Sparse attention top-k: how many keys each query attends to (default 10)")
parser.add_argument("--n-heads",    type=int,   default=4,
                    help="Sparse attention heads (default 4; must divide 192)")
parser.add_argument("--n-layers",   type=int,   default=2,
                    help="Number of SparseAttention layers (default 2)")
args = parser.parse_args()

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_SIZE = 100; K_INDEX = args.k_index; N_FEATS = 144; N_CLASSES = 3  # 144 fixed, no 40-feature runs
K_RAW = {0: 10, 1: 20, 2: 30, 3: 50, 4: 100}  # raw events per K_INDEX
EMBARGO  = SEQ_SIZE  # 100, not 99: at k=100, 99 left the last train label looking exactly into the first val feature
NORM     = "ZScore"
PREFIX   = "BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/"
TRAIN_F  = PREFIX + "NoAuction_Zscore_Training/Train_Dst_NoAuction_ZScore_CF_7.txt"
TEST_FS  = [PREFIX + f"NoAuction_Zscore_Testing/Test_Dst_NoAuction_ZScore_CF_{i}.txt" for i in [7, 8, 9]]

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
set_seed(args.seed)

def load_zip(member):
    with zipfile.ZipFile(args.data) as zf:
        with zf.open(member) as f: return np.loadtxt(f).astype(np.float32)

def load_data():
    cf7   = load_zip(TRAIN_F)
    sp    = int(0.8 * cf7.shape[1])
    train = cf7[:, :sp]; val = cf7[:, sp + EMBARGO:]
    tests = [load_zip(f) for f in TEST_FS]
    print(f"train={train.shape[1]} val={val.shape[1]} test={[t.shape[1] for t in tests]}")
    return train, val, tests

class LOBDataset(Dataset):
    def __init__(self, data):
        x = data[:N_FEATS].T.astype(np.float32)
        y = (data[-5:].T[:, K_INDEX] - 1).astype(np.int64)
        assert y.min() >= 0 and y.max() < N_CLASSES
        self.x = torch.from_numpy(x); self.y = torch.from_numpy(y)
        self._n = len(self.x) - SEQ_SIZE + 1
    def __len__(self): return self._n
    def __getitem__(self, i):
        return self.x[i:i+SEQ_SIZE].unsqueeze(0), self.y[i+SEQ_SIZE-1]

def make_loaders(tr, vl, tests):
    nw = min(4, os.cpu_count() or 1)
    kw = dict(num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=(nw>0))
    # Train loader gets its own generator, seeded with args.seed, so the
    # shuffle order is identical across models for a given seed (same
    # train window count in all four), and does not depend on how much
    # RNG model construction consumed. VGLOB's drop_last=True drops
    # only the final partial batch, so its earlier batches match
    # the other models exactly.
    g = torch.Generator().manual_seed(args.seed)
    tr_dl = DataLoader(LOBDataset(tr),  args.batch_size, shuffle=True, generator=g, **kw)
    vl_dl = DataLoader(LOBDataset(vl),  args.batch_size, shuffle=False, **kw)
    te_dl = DataLoader(ConcatDataset([LOBDataset(t) for t in tests]), args.batch_size, shuffle=False, **kw)
    print(f"windows: train={len(tr_dl.dataset):,} val={len(vl_dl.dataset):,} test={len(te_dl.dataset):,}")
    return tr_dl, vl_dl, te_dl

# ── Model ─────────────────────────────────────────────────────────────────────
class Backbone(nn.Module):
    """DeepLOB backbone adapted for 144 features (conv3 kernel=(1,36)).
    Parameterised by conv filters: conv=32 -> Inception 64/branch, 192-dim
    (the 32-filter version, used for all models); conv=16 -> Inception
    32/branch, 96-dim (original DeepLOB paper width). 144 features fixed
    in both cases — NO 40-feature runs."""
    def __init__(self, conv=32):
        super().__init__()
        inc = conv * 2
        self.conv1 = nn.Sequential(
            nn.Conv2d(1,  conv, (1,2), stride=(1,2)), nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
            nn.Conv2d(conv, conv, (4,1)),             nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
            nn.Conv2d(conv, conv, (4,1)),             nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(conv, conv, (1,2), stride=(1,2)), nn.Tanh(), nn.BatchNorm2d(conv),
            nn.Conv2d(conv, conv, (4,1)),               nn.Tanh(), nn.BatchNorm2d(conv),
            nn.Conv2d(conv, conv, (4,1)),               nn.Tanh(), nn.BatchNorm2d(conv),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(conv, conv, (1,36)),              nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
            nn.Conv2d(conv, conv, (4,1)),               nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
            nn.Conv2d(conv, conv, (4,1)),               nn.LeakyReLU(0.01), nn.BatchNorm2d(conv),
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(conv,inc,(1,1),padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
            nn.Conv2d(inc,inc,(3,1),padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(conv,inc,(1,1),padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
            nn.Conv2d(inc,inc,(5,1),padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
        )
        self.b3 = nn.Sequential(
            nn.MaxPool2d((3,1),stride=(1,1),padding=(1,0)),
            nn.Conv2d(conv,inc,(1,1),padding="same"), nn.LeakyReLU(0.01), nn.BatchNorm2d(inc),
        )
    def forward(self, x):
        x = self.conv1(x); x = self.conv2(x); x = self.conv3(x)
        x = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
        return x.squeeze(-1).permute(0, 2, 1)  # (B, 82, 3*inc)

class SparseAttention(nn.Module):
    """Multi-head sparse attention with top-k masking + residual + LayerNorm."""
    def __init__(self, d_model=192, n_heads=4, top_k=10):
        super().__init__()
        self.n_heads = n_heads; self.top_k = top_k; self.d_head = d_model // n_heads
        self.q   = nn.Linear(d_model, d_model)
        self.k   = nn.Linear(d_model, d_model)
        self.v   = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        B, N, D = x.shape; H, Dh = self.n_heads, self.d_head
        Q = self.q(x).view(B, N, H, Dh).transpose(1, 2)
        K = self.k(x).view(B, N, H, Dh).transpose(1, 2)
        V = self.v(x).view(B, N, H, Dh).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) / (Dh ** 0.5)
        k = min(self.top_k, N)
        topk_vals, _ = scores.topk(k, dim=-1)
        scores = scores.masked_fill(scores < topk_vals[..., -1].unsqueeze(-1), float('-inf'))
        attn = torch.nan_to_num(F.softmax(scores, dim=-1))
        out  = (attn @ V).transpose(1, 2).contiguous().view(B, N, D)
        return self.norm(self.out(out) + x)  # residual + LN

class SAL(nn.Module):
    """
    SAL: DeepLOB backbone + 2x SparseAttention (multi-head, residual+LN)
    + LSTM(192,64) + Dropout(0.1) before FC
    - CosineAnnealingLR (handled in train loop)
    Note: this attention is self-attention over the backbone sequence,
    not cross-attention between streams. It is unchanged from sal_zscore.py.
    """
    def __init__(self):
        super().__init__()
        self.backbone = Backbone(conv=32)
        d = 192  # 32-filter backbone, fixed for all non-DeepLOB models
        assert d % args.n_heads == 0, "n-heads must divide d_model=192"
        self.attns    = nn.ModuleList([SparseAttention(d, n_heads=args.n_heads, top_k=args.top_k)
                                       for _ in range(args.n_layers)])
        self.lstm     = nn.LSTM(d, 64, num_layers=1, batch_first=True)
        self.drop     = nn.Dropout(0.1)
        self.fc       = nn.Linear(64, N_CLASSES)

    def forward(self, x):
        h = self.backbone(x)  # (B, 82, 192)
        for attn in self.attns:
            h = attn(h)
        h, _ = self.lstm(h)   # (B, 82, 64)
        return self.fc(self.drop(h[:, -1]))

def evaluate(model, loader, criterion):
    model.eval(); losses, preds, targets = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x); losses.append(criterion(logits, y).item())
            preds.extend(logits.argmax(1).cpu().tolist()); targets.extend(y.cpu().tolist())
    return {"loss": float(np.mean(losses)),
            "accuracy": float(accuracy_score(targets, preds)),
            "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
            "report": classification_report(targets, preds, labels=[0,1,2],
                target_names=["Up","Stationary","Down"], digits=4, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(targets, preds, labels=[0,1,2]).tolist()}

def save_plots(history, test_metrics, prefix):
    eps = [h["epoch"] for h in history]
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(eps, [h["train_loss"] for h in history], label="Train loss")
    plt.plot(eps, [h["val_loss"]   for h in history], label="Val loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss curve"); plt.legend(); plt.grid(True)
    plt.subplot(1,2,2)
    plt.plot(eps, [h["val_f1"] for h in history], label="Val macro-F1", color="orange")
    plt.xlabel("Epoch"); plt.ylabel("Macro F1"); plt.title("Val F1"); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(prefix + "_loss_curve.png", dpi=150); plt.close()
    rep = test_metrics["report"]; classes = ["Up","Stationary","Down"]
    f1s = [rep[c]["f1-score"] for c in classes]
    plt.figure(figsize=(6,4)); bars = plt.bar(classes, f1s, color=["#2ecc71","#3498db","#e74c3c"])
    for b, v in zip(bars, f1s): plt.text(b.get_x()+b.get_width()/2, v+0.005, f"{v:.3f}", ha="center", fontsize=10)
    plt.ylim(0,1.05); plt.ylabel("F1"); plt.title(f"Per-class F1 ({NORM} SAL)"); plt.grid(axis="y")
    plt.tight_layout(); plt.savefig(prefix + "_f1_bar.png", dpi=150); plt.close()
    cm = np.array(test_metrics["confusion_matrix"])
    plt.figure(figsize=(5,4)); plt.imshow(cm, cmap="Blues"); plt.colorbar()
    for i in range(3):
        for j in range(3): plt.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=11)
    plt.xticks([0,1,2], classes); plt.yticks([0,1,2], classes)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion Matrix")
    plt.tight_layout(); plt.savefig(prefix + "_confusion.png", dpi=150); plt.close()

def train(model, tr_dl, vl_dl, te_dl):
    crit = nn.CrossEntropyLoss()
    opt  = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    best_f1, best_state, best_ep, history = -1.0, None, -1, []
    epochs_no_improve = 0
    prefix = args.out.replace(".json", "")
    print(f"\n{'='*65}\nSAL | {NORM} | K_INDEX={K_INDEX} (k={K_RAW[K_INDEX]} raw) | lr={args.lr} | N_FEATS={N_FEATS}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}\n{'='*65}")
    for ep in range(1, args.epochs+1):
        t0 = datetime.now(); model.train(); tl = tc = tn = 0
        for x, y in tr_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True); logits = model(x); loss = crit(logits, y)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            bs = y.size(0); tl += loss.item()*bs; tn += bs; tc += (logits.argmax(1)==y).sum().item()
        sched.step()

        vm = evaluate(model, vl_dl, crit)
        is_best = vm["macro_f1"] > best_f1
        if is_best:
            best_f1 = vm["macro_f1"]; best_ep = ep; best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            # Save best weights immediately so a later timeout cannot lose them
            torch.save(best_state, prefix + "_best.pt")
        else:
            epochs_no_improve += 1
        history.append({"epoch":ep,"train_loss":tl/tn,"train_acc":tc/tn,
                         "val_loss":vm["loss"],"val_acc":vm["accuracy"],"val_f1":vm["macro_f1"],"lr":sched.get_last_lr()[0]})
        print(f"Ep {ep:03d} | loss={tl/tn:.4f} acc={tc/tn:.4f} | val_acc={vm['accuracy']:.4f} "
              f"val_f1={vm['macro_f1']:.4f} lr={sched.get_last_lr()[0]:.2e} {'*' if is_best else ''} | {datetime.now()-t0}", flush=True)
        if epochs_no_improve >= args.patience:
            print(f"Early stopping at ep {ep}: no val F1 improvement for {args.patience} epochs (best ep {best_ep}, val F1={best_f1:.4f})", flush=True)
            break
    model.load_state_dict(best_state)
    tm = evaluate(model, te_dl, crit)
    print(f"\nBEST ep={best_ep} val_f1={best_f1:.4f} | TEST acc={tm['accuracy']:.4f} F1={tm['macro_f1']:.4f}")
    return history, best_ep, best_f1, tm, best_state

def main():
    set_seed(args.seed)
    tr, vl, tests = load_data()
    tr_dl, vl_dl, te_dl = make_loaders(tr, vl, tests)
    model = SAL().to(DEVICE)
    history, best_ep, best_f1, tm, best_state = train(model, tr_dl, vl_dl, te_dl)
    prefix = args.out.replace(".json","")
    results = {"model":"SAL","norm":NORM,"k_index":K_INDEX,"k_raw":K_RAW[K_INDEX],"variant":args.variant,"fusion":None,"n_feats":N_FEATS,"n_params":sum(p.numel() for p in model.parameters()),
               "protocol":"CF_7 train/val (embargo=100), Test CF_7+CF_8+CF_9 (3-day, paper Setup 2)",
               "note":"SAL, unified across norms",

               "hyperparams":{"epochs":args.epochs,"batch_size":args.batch_size,"top_k":args.top_k,"n_heads":args.n_heads,"n_layers":args.n_layers,
                              "lr":args.lr,"seq_size":SEQ_SIZE,"seed":args.seed,"embargo":EMBARGO,"scheduler":"CosineAnnealingLR","patience":args.patience},
               "best_epoch":best_ep,"best_val_f1":best_f1,"test":tm,"history":history}
    with open(args.out,"w") as f: json.dump(results, f, indent=2)
    torch.save(best_state, prefix + "_best.pt")
    save_plots(history, tm, prefix)
    print(f"\nSaved → {args.out}  |  {prefix}_best.pt  |  acc={tm['accuracy']:.4f}  macro-F1={tm['macro_f1']:.4f}")

if __name__ == "__main__": main()
