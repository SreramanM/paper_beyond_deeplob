"""
pvslob_v3_bin_transformer.py — PVSLOB Variant 3: BiN + CrossAttnFusion + Transformer + EMA
============================================================================================
This is the BEST version. Architecture from the Modal run (pvstlob_crossattn_modal.py)
adapted to standalone training with all fixes applied.

Architecture:
  1. BiN (Bi-directional Normalization) on price (20), volume (20), derived (104) separately
  2. Linear projections: price→half_dim (72), volume→half_dim (72), derived→hidden_dim (144)
  3. CrossAttentionFusion: price ↔ volume bidirectional attention in projected space
  4. Additive fusion: fused = cat([p_attn, v_attn], dim=-1) + proj_deriv(d)   # shape: (B,T,144)
  5. Embedding layer + learnable positional encoding
  6. Alternating TransformerLayers:
       even layers: attend over hidden_dim (feature dimension)
       odd  layers: attend over seq_size   (time dimension)
       Last pair: dimension // 4 (bottleneck)
  7. Flatten → FC head → 3 classes
  8. EMA (ExponentialMovingAverage, decay=0.999) applied during evaluation

Key differences vs V1 (concat) and V2 (crossattn):
  - BiN replaces CNN → captures both feature-wise and time-wise structure
  - CrossAttn at projected BiN level (not compressed CNN level)
  - Alternating Transformer replaces LSTM → global attention over time AND features
  - EMA at eval → smoother generalization

Fixes applied:
  - TEST_FS includes CF_7 (day 8) → 3-day test matching paper protocol
  - Labels: ["Up","Stationary","Down"] (correct after label -1)
  - --k-index flag for multi-horizon (default=4 = k=100)
  - Mid-training checkpoint saved to disk (_best.pt)
  - --norm flag for zscore / decpre

Published result (pvslob_zscore_fixed.py, BiN+Transformer w/o CrossAttn, no EMA, seed=42):
  val_f1=0.9181  test_f1=0.9214  (k=100, ZScore)

Usage:
  python pvslob_v3_bin_transformer.py --norm Zscore --k-index 4 --seed 42
  python pvslob_v3_bin_transformer.py --norm Zscore --k-index 0 --seed 42   # k=10
"""
import argparse, copy, json, os, random, zipfile
from datetime import datetime
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import ConcatDataset, DataLoader, Dataset

# ── Optional EMA (requires: pip install torch-ema) ────────────────────────────
try:
    from torch_ema import ExponentialMovingAverage
    HAS_EMA = True
except ImportError:
    HAS_EMA = False
    print("WARNING: torch-ema not found. Install with: pip install torch-ema")
    print("         Proceeding without EMA.")

parser = argparse.ArgumentParser()
parser.add_argument("--data",       default="BenchmarkDatasets.zip")
parser.add_argument("--norm",       default="Zscore", choices=["Zscore","DecPre"])
parser.add_argument("--out",        default=None)
parser.add_argument("--epochs",     type=int,   default=100)
parser.add_argument("--batch-size", type=int,   default=256)
parser.add_argument("--lr",         type=float, default=1e-4)
parser.add_argument("--hidden-dim", type=int,   default=144)
parser.add_argument("--num-layers", type=int,   default=2)
parser.add_argument("--num-heads",  type=int,   default=4)
parser.add_argument("--patience",   type=int,   default=20)
parser.add_argument("--k-index",    type=int,   default=4,
                    help="0=k10, 1=k20, 2=k30, 3=k50, 4=k100")
parser.add_argument("--no-ema",     action="store_true", help="Disable EMA even if available")
parser.add_argument("--no-crossattn", action="store_true",
                    help="Skip CrossAttentionFusion (matches pvslob_zscore_fixed.py exactly)")
parser.add_argument("--seed",       type=int,   default=42)
args = parser.parse_args()

NORM = args.norm
USE_EMA = HAS_EMA and not args.no_ema
USE_CROSSATTN = not args.no_crossattn

if args.out is None:
    K_NAMES = {0:"k10",1:"k20",2:"k30",3:"k50",4:"k100"}
    suffix = ""
    if not USE_CROSSATTN: suffix += "_nocrossattn"
    if not USE_EMA:       suffix += "_noema"
    args.out = f"pvslob_v3_{NORM.lower()}_{K_NAMES[args.k_index]}_s{args.seed}{suffix}_results.json"

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_SIZE  = 100; K_INDEX = args.k_index; N_FEATS = 144; N_CLASSES = 3
EMBARGO   = SEQ_SIZE - 1

PREFIX   = f"BenchmarkDatasets/NoAuction/1.NoAuction_{NORM}/"
NORM_DIR = "ZScore" if NORM == "Zscore" else NORM
TRAIN_F  = PREFIX + f"NoAuction_{NORM}_Training/Train_Dst_NoAuction_{NORM_DIR}_CF_7.txt"
TEST_FS  = [PREFIX + f"NoAuction_{NORM}_Testing/Test_Dst_NoAuction_{NORM_DIR}_CF_{i}.txt"
            for i in [7, 8, 9]]   # 3-day test: days 8, 9, 10

PRICE_IDX = list(range(0, 40, 2))   # 20 price cols
VOL_IDX   = list(range(1, 40, 2))   # 20 volume cols
DERIV_IDX = list(range(40, 144))    # 104 derived cols
CLASS_NAMES = ["Up", "Stationary", "Down"]  # correct order after label -1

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
        return self.x[i:i+SEQ_SIZE], self.y[i+SEQ_SIZE-1]

def make_loaders(tr, vl, tests):
    nw = min(4, os.cpu_count() or 1)
    kw = dict(num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=(nw>0))
    tr_dl = DataLoader(LOBDataset(tr), args.batch_size, shuffle=True,  **kw)
    vl_dl = DataLoader(LOBDataset(vl), args.batch_size, shuffle=False, **kw)
    te_dl = DataLoader(ConcatDataset([LOBDataset(t) for t in tests]), args.batch_size, False, **kw)
    print(f"windows: train={len(tr_dl.dataset):,} val={len(vl_dl.dataset):,} test={len(te_dl.dataset):,}")
    return tr_dl, vl_dl, te_dl

# ── Model ─────────────────────────────────────────────────────────────────────
class BiN(nn.Module):
    """
    Bi-directional Normalization.
    Normalizes along both feature dimension AND time dimension independently,
    then blends them with learned scalar weights y1 and y2.
    Input/output: (B, d_feat, d_time)
    """
    def __init__(self, d_feat, d_time):
        super().__init__()
        self.d_feat, self.d_time = d_feat, d_time
        self.B1 = nn.Parameter(torch.zeros(d_time, 1))
        self.l1 = nn.Parameter(torch.empty(d_time, 1)); nn.init.xavier_normal_(self.l1)
        self.B2 = nn.Parameter(torch.zeros(d_feat, 1))
        self.l2 = nn.Parameter(torch.empty(d_feat, 1)); nn.init.xavier_normal_(self.l2)
        self.y1 = nn.Parameter(torch.tensor([0.5]))
        self.y2 = nn.Parameter(torch.tensor([0.5]))

    def forward(self, x):  # x: (B, d_feat, d_time)
        if self.y1[0] < 0: nn.init.constant_(self.y1, 0.01)
        if self.y2[0] < 0: nn.init.constant_(self.y2, 0.01)
        dev = x.device
        T2  = torch.ones(self.d_time, 1, device=dev)
        x2  = x.mean(2, keepdim=True); std2 = x.std(2, keepdim=True); std2[std2 < 1e-4] = 1
        X2  = (self.l2 @ T2.T) * ((x - x2 @ T2.T) / (std2 @ T2.T)) + (self.B2 @ T2.T)
        T1  = torch.ones(self.d_feat, 1, device=dev)
        X1  = (T1 @ self.l1.T) * ((x - x.mean(1, keepdim=True)) /
                                   (x.std(1, keepdim=True) + 1e-8)) + (T1 @ self.B1.T)
        return self.y1 * X1 + self.y2 * X2

class CrossAttentionFusion(nn.Module):
    """
    Bidirectional cross-attention: price ↔ volume in projected space.
    p_out = LayerNorm(MHA(q=p, k=v, v=v) + p)
    v_out = LayerNorm(MHA(q=v, k=p, v=p) + v)
    """
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.p2v = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.v2p = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_p = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)
    def forward(self, p, v):  # p, v: (B, T, half_dim)
        p_out, _ = self.p2v(query=p, key=v, value=v, need_weights=False)
        v_out, _ = self.v2p(query=v, key=p, value=p, need_weights=False)
        return self.norm_p(p_out + p), self.norm_v(v_out + v)

class MLP(nn.Module):
    def __init__(self, s, h, f):
        super().__init__()
        self.fc = nn.Linear(s, h); self.fc2 = nn.Linear(h, f)
        self.ln = nn.LayerNorm(f); self.act = nn.GELU()
    def forward(self, x):
        res = x; x = self.act(self.fc(x)); x = self.fc2(x)
        if x.shape[-1] == res.shape[-1]: x = x + res
        return self.act(self.ln(x))

class TransformerLayer(nn.Module):
    """Single transformer layer with multi-head attention + residual + LayerNorm + MLP."""
    def __init__(self, hd, nh, fd):
        super().__init__()
        self.norm = nn.LayerNorm(hd)
        self.q = nn.Linear(hd, hd*nh); self.k = nn.Linear(hd, hd*nh); self.v = nn.Linear(hd, hd*nh)
        self.attn = nn.MultiheadAttention(hd*nh, nh, batch_first=True)
        self.w0   = nn.Linear(hd*nh, hd)
        self.mlp  = MLP(hd, hd*4, fd)
    def forward(self, x):
        res = x; q, k, v = self.q(x), self.k(x), self.v(x)
        x, _ = self.attn(q, k, v, need_weights=False)
        x = self.w0(x) + res; x = self.norm(x); x = self.mlp(x)
        if x.shape[-1] == res.shape[-1]: x = x + res
        return x

class PVSTLOBv3(nn.Module):
    """
    V3: BiN → (CrossAttnFusion) → alternating TransformerLayers → FC.

    Forward flow:
      x (B,T,144) → transpose → split price/volume/derived
      BiN each separately: (B, feat, T)
      Permute to (B, T, feat) for projection
      proj_price/volume to half_dim each → CrossAttnFusion (optional)
      fused = cat([p,v], dim=-1) + proj_deriv(d)   # additive derived fusion
      emb_layer(fused) + pos_enc → alternating TransformerLayers
      flatten → FC head
    """
    def __init__(self, hidden_dim, num_layers, seq_size, num_heads, use_crossattn=True):
        super().__init__()
        self.use_crossattn = use_crossattn
        half_dim = hidden_dim // 2

        self.bin_price  = BiN(20,  seq_size)
        self.bin_volume = BiN(20,  seq_size)
        self.bin_deriv  = BiN(104, seq_size)

        self.proj_price  = nn.Linear(20,  half_dim)
        self.proj_volume = nn.Linear(20,  half_dim)
        self.proj_deriv  = nn.Linear(104, hidden_dim)

        if use_crossattn:
            self.cross_attn = CrossAttentionFusion(half_dim, num_heads=num_heads)

        self.emb_layer = nn.Linear(hidden_dim, hidden_dim)
        self.pos_enc   = nn.Parameter(torch.randn(1, seq_size, hidden_dim))

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            if i < num_layers - 1:
                self.layers += [TransformerLayer(hidden_dim, num_heads, hidden_dim),
                                TransformerLayer(seq_size,   num_heads, seq_size)]
            else:
                self.layers += [TransformerLayer(hidden_dim, num_heads, hidden_dim // 4),
                                TransformerLayer(seq_size,   num_heads, seq_size   // 4)]
        td = (hidden_dim // 4) * (seq_size // 4)
        self.final_layers = nn.ModuleList()
        while td > 128:
            self.final_layers += [nn.Linear(td, td // 4), nn.GELU()]; td //= 4
        self.final_layers.append(nn.Linear(td, N_CLASSES))

        self.register_buffer('pi', torch.tensor(PRICE_IDX))
        self.register_buffer('vi', torch.tensor(VOL_IDX))
        self.register_buffer('di', torch.tensor(DERIV_IDX))

    def forward(self, x):  # x: (B, T, 144)
        xT = x.permute(0, 2, 1)                              # (B, 144, T)

        # BiN on each stream: (B, feat, T) → (B, T, feat) after permute
        p  = self.bin_price (xT[:, self.pi, :]).permute(0, 2, 1)   # (B, T, 20)
        v  = self.bin_volume(xT[:, self.vi, :]).permute(0, 2, 1)   # (B, T, 20)
        d  = self.bin_deriv (xT[:, self.di, :]).permute(0, 2, 1)   # (B, T, 104)

        # Project to latent space
        p = self.proj_price(p)   # (B, T, half_dim)
        v = self.proj_volume(v)  # (B, T, half_dim)
        d = self.proj_deriv(d)   # (B, T, hidden_dim)

        # CrossAttentionFusion (optional)
        if self.use_crossattn:
            p, v = self.cross_attn(p, v)

        # Additive fusion: cat price+volume, add derived
        pv    = torch.cat([p, v], dim=-1)   # (B, T, hidden_dim)
        fused = pv + d                       # additive derived (not concat)

        # Embed + positional encoding
        x = self.emb_layer(fused) + self.pos_enc   # (B, T, hidden_dim)

        # Alternating TransformerLayers (feature-dim ↔ time-dim attention)
        for layer in self.layers:
            x = layer(x); x = x.permute(0, 2, 1)   # transpose for alternating dims

        # Flatten and classify
        x = x.reshape(x.shape[0], -1)
        for layer in self.final_layers: x = layer(x)
        return x

# ── Training ──────────────────────────────────────────────────────────────────
def evaluate(model, loader, criterion, ema=None):
    model.eval(); losses, preds, targets = [], [], []
    ctx = ema.average_parameters() if ema is not None else torch.no_grad()
    with ctx:
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                logits = model(x); losses.append(criterion(logits, y).item())
                preds.extend(logits.argmax(1).cpu().tolist()); targets.extend(y.cpu().tolist())
    return {"loss": float(np.mean(losses)),
            "accuracy": float(accuracy_score(targets, preds)),
            "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
            "report": classification_report(targets, preds, labels=[0,1,2],
                target_names=CLASS_NAMES, digits=4, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(targets, preds, labels=[0,1,2]).tolist()}

def save_plots(history, test_metrics, prefix):
    eps = [h["epoch"] for h in history]
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(eps, [h["train_loss"] for h in history], label="Train loss")
    plt.plot(eps, [h["val_loss"]   for h in history], label="Val loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss"); plt.legend(); plt.grid(True)
    plt.subplot(1,2,2)
    plt.plot(eps, [h["val_f1"] for h in history], label="Val macro-F1", color="orange")
    plt.xlabel("Epoch"); plt.ylabel("Macro F1"); plt.title("Val F1"); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(prefix + "_loss.png", dpi=150); plt.close()
    f1s = [test_metrics["report"][c]["f1-score"] for c in CLASS_NAMES]
    bars = plt.bar(CLASS_NAMES, f1s, color=["#2ecc71","#3498db","#e74c3c"])
    for b, v in zip(bars, f1s): plt.text(b.get_x()+b.get_width()/2, v+0.005, f"{v:.3f}", ha="center")
    plt.ylim(0,1.05); plt.ylabel("F1"); plt.title("Per-class F1"); plt.grid(axis="y")
    plt.tight_layout(); plt.savefig(prefix + "_f1.png", dpi=150); plt.close()

def train(model, tr_dl, vl_dl, te_dl):
    crit = nn.CrossEntropyLoss()
    opt  = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=1e-4)
    ema  = ExponentialMovingAverage(model.parameters(), decay=0.999) if USE_EMA else None
    best_f1, best_state, best_ep, history = -1.0, None, -1, []
    prefix = args.out.replace(".json","")
    xattn_str = "+CrossAttn" if USE_CROSSATTN else ""
    ema_str   = "+EMA" if USE_EMA else ""
    print(f"\n{'='*70}\nV3 BiN+Transformer{xattn_str}{ema_str} | {NORM} | k_index={K_INDEX} | lr={args.lr}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}\n{'='*70}")
    patience_ctr = 0
    for ep in range(1, args.epochs+1):
        t0 = datetime.now(); model.train(); tl = tc = tn = 0
        for x, y in tr_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True); logits = model(x); loss = crit(logits, y)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if ema is not None: ema.update()
            bs = y.size(0); tl += loss.item()*bs; tn += bs; tc += (logits.argmax(1)==y).sum().item()
        vm = evaluate(model, vl_dl, crit, ema=ema)
        is_best = vm["macro_f1"] > best_f1
        if is_best:
            best_f1 = vm["macro_f1"]; best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, prefix + "_best.pt")   # mid-training checkpoint
            patience_ctr = 0
        else:
            patience_ctr += 1
        history.append({"epoch":ep,"train_loss":tl/tn,"train_acc":tc/tn,
                         "val_loss":vm["loss"],"val_acc":vm["accuracy"],"val_f1":vm["macro_f1"]})
        print(f"Ep {ep:03d} | loss={tl/tn:.4f} acc={tc/tn:.4f} | val_acc={vm['accuracy']:.4f} "
              f"val_f1={vm['macro_f1']:.4f} {'*' if is_best else f'(p={patience_ctr})'} | {datetime.now()-t0}", flush=True)
        if patience_ctr >= args.patience:
            print(f"Early stop at epoch {ep}"); break
    model.load_state_dict(best_state)
    tm = evaluate(model, te_dl, crit, ema=ema)
    print(f"\nBEST ep={best_ep} val_f1={best_f1:.4f} | TEST acc={tm['accuracy']:.4f} F1={tm['macro_f1']:.4f}")
    return history, best_ep, best_f1, tm

def main():
    set_seed(args.seed)
    tr, vl, tests = load_data()
    tr_dl, vl_dl, te_dl = make_loaders(tr, vl, tests)
    model = PVSTLOBv3(args.hidden_dim, args.num_layers, SEQ_SIZE, args.num_heads,
                      use_crossattn=USE_CROSSATTN).to(DEVICE)
    history, best_ep, best_f1, tm = train(model, tr_dl, vl_dl, te_dl)
    prefix = args.out.replace(".json","")
    results = {"model":"PVSTLOBv3","variant":"v3_bin_transformer",
               "use_crossattn":USE_CROSSATTN,"use_ema":USE_EMA,
               "norm":NORM,"k_index":K_INDEX,
               "protocol":"CF_7 train/val, Test CF_7+CF_8+CF_9 (3-day)",
               "hyperparams":{"epochs":args.epochs,"batch_size":args.batch_size,
                              "lr":args.lr,"hidden_dim":args.hidden_dim,
                              "num_layers":args.num_layers,"num_heads":args.num_heads,
                              "patience":args.patience,"seq_size":SEQ_SIZE,"seed":args.seed},
               "best_epoch":best_ep,"best_val_f1":best_f1,"test":tm,"history":history}
    with open(args.out,"w") as f: json.dump(results, f, indent=2)
    save_plots(history, tm, prefix)
    print(f"\nSaved → {args.out}  |  macro-F1={tm['macro_f1']:.4f}")

if __name__ == "__main__": main()
