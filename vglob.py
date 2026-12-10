"""
vglob.py — VGLOB on FI-2010 NoAuction ZScore (CF_7 only)
=========================================================
VGLOB: DeepLOB backbone + FiLM gate conditioned on spread and OBI
            + fixed train-set standardisation of gate inputs + residual gamma (1 + gate) + CosineAnnealingLR
            No early stopping (patience=100).
            Gate inputs are standardised once with fixed TRAIN-set mean/std
            (printed in the log, recorded in the results JSON), applied to val/test.
            No BatchNorm or LayerNorm on the gate: a per-feature norm is what
            the gate needs, and a norm across the two features would collapse
            it to which of spread/OBI is larger, losing magnitudes.
            Train loader uses drop_last=True (a recipe difference vs
            the other three codes, which use drop_last=False).
            Gate source (--gate-source decpre|zscore|both, default decpre):
              DecPre: spread_dp = mean(ask_p-bid_p), OBI_dp = mean((bid_v-ask_v)/
                      (bid_v+ask_v)), from 3.NoAuction_DecPre. Volumes are positive
                      and prices keep their raw scale (up to a power of 10), so
                      these are the true quantities — the standard OBI definition.
              ZScore: spread_z = mean(ask_p-bid_p), OBI_z = mean((bid_v-ask_v)/
                      (|ask_v|+|bid_v|)), from the ZScore backbone input. This is
                      NOT the spread / standard OBI: each column has its own
                      mean/std, and z-scored volumes can be negative/near-zero,
                      so OBI_z is unstable. Kept for comparison / ablation.
            Backbone gets the 144 ZScore features; gate inputs are
            window-aligned to the same rows, from DecPre and/or ZScore per flag.
            Report the 9-run mean +/- std over seeds, not seed-42 values.
Protocol : Train CF_7 (80%) | Val CF_7 (20%, embargo=100)
           Test CF_7+CF_8+CF_9 (ConcatDataset) — 3-day test, paper Setup 2
Features : 144 (40 LOB raw + 104 derived)
K_INDEX  : CLI arg, default 4 = 100 raw events (k=10 Ntakaris); 0=10, 3=50 raw events
LR       : 1e-2 + CosineAnnealingLR
Gate     : [spread, OBI] (--gate-source decpre|zscore|both), window-mean over
           the 100 events. OBI is (bid_v - ask_v) / (bid_v + ask_v), standard
           definition, on DecPre. Alignment: label rows must match exactly
           between ZScore and DecPre files (asserted in load_data).
"""
import argparse, copy, json, os, random, zipfile
from datetime import datetime
import numpy as np, torch, torch.nn as nn

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import ConcatDataset, DataLoader, Dataset

parser = argparse.ArgumentParser()
parser.add_argument("--data",       default="BenchmarkDatasets.zip")
parser.add_argument("--out",        default="vglob_zscore_results.json")
parser.add_argument("--epochs",     type=int,   default=100)
parser.add_argument("--batch-size", type=int,   default=64)
parser.add_argument("--lr",         type=float, default=1e-2)
parser.add_argument("--seed",       type=int,   default=42)
parser.add_argument("--k-index",    type=int,   default=4, choices=[0,1,2,3,4],
                    help="Horizon: 0=10, 1=20, 2=30, 3=50, 4=100 raw events")
parser.add_argument("--variant",    default="", help="Tag recorded in the results JSON and used by the runner in the output filename")
parser.add_argument("--patience",   type=int,   default=100, help="Early stopping: stop after this many epochs with no val macro-F1 improvement")
parser.add_argument("--gate-source", default="decpre", choices=["decpre", "zscore", "both"],
                    help="Gate inputs: decpre (correct, default), zscore (old, kept for comparison), both (4 inputs: [spread_dp, obi_dp, spread_z, obi_z])")
args = parser.parse_args()

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_SIZE = 100; K_INDEX = args.k_index; N_FEATS = 144; N_CLASSES = 3  # 144 fixed, no 40-feature runs
K_RAW = {0: 10, 1: 20, 2: 30, 3: 50, 4: 100}  # raw events per K_INDEX
EMBARGO  = SEQ_SIZE  # 100, not 99: at k=100, 99 left the last train label looking exactly into the first val feature
NORM     = "ZScore"
PREFIX   = "BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/"
TRAIN_F  = PREFIX + "NoAuction_Zscore_Training/Train_Dst_NoAuction_ZScore_CF_7.txt"
TEST_FS  = [PREFIX + f"NoAuction_Zscore_Testing/Test_Dst_NoAuction_ZScore_CF_{i}.txt" for i in [7, 8, 9]]
# Gate source only: DecPre (same rows, same split) — see header. No raw file
# exists in BenchmarkDatasets.zip; DecPre is the closest to raw in this zip.
PREFIX_DP = "BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/"
TRAIN_F_DP = PREFIX_DP + "NoAuction_DecPre_Training/Train_Dst_NoAuction_DecPre_CF_7.txt"
TEST_FS_DP = [PREFIX_DP + f"NoAuction_DecPre_Testing/Test_Dst_NoAuction_DecPre_CF_{i}.txt" for i in [7, 8, 9]]

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
set_seed(args.seed)

def load_zip(member):
    with zipfile.ZipFile(args.data) as zf:
        with zf.open(member) as f: return np.loadtxt(f).astype(np.float32)

def load_data():
    cf7   = load_zip(TRAIN_F); cf7_dp = load_zip(TRAIN_F_DP)
    assert cf7.shape == cf7_dp.shape, f"ZScore/DecPre CF_7 shape mismatch: {cf7.shape} vs {cf7_dp.shape}"
    # Alignment is NOT just shape: the last 5 rows are labels, identical in
    # both normalisations. A row shift would silently misalign the gate.
    assert np.array_equal(cf7[-5:], cf7_dp[-5:]), "ZScore/DecPre CF_7 label rows differ — gate misaligned"
    # DecPre level-1 volumes must be positive for OBI to be defined
    assert (cf7_dp[1] > 0).all() and (cf7_dp[3] > 0).all(), "DecPre L1 volumes not all positive"
    sp    = int(0.8 * cf7.shape[1])
    train = (cf7[:, :sp], cf7_dp[:, :sp]); val = (cf7[:, sp + EMBARGO:], cf7_dp[:, sp + EMBARGO:])
    tests = []
    for f, f_dp in zip(TEST_FS, TEST_FS_DP):
        t, t_dp = load_zip(f), load_zip(f_dp)
        assert t.shape == t_dp.shape, f"ZScore/DecPre test shape mismatch: {t.shape} vs {t_dp.shape}"
        assert np.array_equal(t[-5:], t_dp[-5:]), f"ZScore/DecPre test label rows differ for {f} — gate misaligned"
        tests.append((t, t_dp))
    print(f"train={train[0].shape[1]} val={val[0].shape[1]} test={[t[0].shape[1] for t in tests]}")
    return train, val, tests

def _window_mean(s):
    c = np.concatenate([[0.0], np.cumsum(s, dtype=np.float64)])
    return (c[SEQ_SIZE:] - c[:-SEQ_SIZE]) / SEQ_SIZE

class LOBDataset(Dataset):
    def __init__(self, data, data_dp):
        x = data[:N_FEATS].T.astype(np.float32)
        y = (data[-5:].T[:, K_INDEX] - 1).astype(np.int64)
        assert y.min() >= 0 and y.max() < N_CLASSES
        self.x = torch.from_numpy(x); self.y = torch.from_numpy(y)
        self._n = len(self.x) - SEQ_SIZE + 1
        # Gate inputs, BOTH definitions kept. Cols 0=ask_p1, 1=ask_v1, 2=bid_p1, 3=bid_v1.
        # DecPre (correct): spread_dp, obi_dp — volumes positive, true quantities.
        dp = data_dp[:4].T.astype(np.float64)
        spread_dp = dp[:, 0] - dp[:, 2]
        obi_dp    = (dp[:, 3] - dp[:, 1]) / (dp[:, 3] + dp[:, 1] + 1e-8)  # in [-1, 1]
        gate_dp = np.stack([_window_mean(spread_dp), _window_mean(obi_dp)], axis=1)
        # ZScore (for comparison): spread_z, obi_z — NOT the true
        # spread / standard OBI, z-scored volumes can be negative/near-zero.
        z = data[:4].T.astype(np.float64)
        spread_z = z[:, 0] - z[:, 2]
        obi_z    = (z[:, 3] - z[:, 1]) / (np.abs(z[:, 3]) + np.abs(z[:, 1]) + 1e-8)
        gate_z = np.stack([_window_mean(spread_z), _window_mean(obi_z)], axis=1)
        if args.gate_source == "decpre":   gate = gate_dp
        elif args.gate_source == "zscore": gate = gate_z
        else:                               gate = np.concatenate([gate_dp, gate_z], axis=1)  # [spread_dp, obi_dp, spread_z, obi_z]
        gate = gate.astype(np.float32)
        assert len(gate) == self._n
        self.gate = torch.from_numpy(gate)
    def __len__(self): return self._n
    def __getitem__(self, i):
        return self.x[i:i+SEQ_SIZE].unsqueeze(0), self.gate[i], self.y[i+SEQ_SIZE-1]

GATE_STATS = {"mean": None, "std": None}  # filled by make_loaders, recorded in results JSON

def make_loaders(tr, vl, tests):
    nw = min(4, os.cpu_count() or 1)
    kw = dict(num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=(nw>0))
    tr_ds = LOBDataset(*tr)
    vl_ds = LOBDataset(*vl)
    te_ds = ConcatDataset([LOBDataset(*t) for t in tests])
    # Train-set standardisation of the gate inputs: standardise once,
    # from the TRAIN windows only, and apply the same mean/std to val
    # and test. A batch norm would not work here: its eps=1e-5 swamps a
    # DecPre spread with std ~1e-4 (var ~1e-8), and its running stats
    # are train-time, so test days 9-10 can drift. Print the raw train
    # stds in the log and record them in the results JSON.
    _names = {"decpre": ["spread_dp", "obi_dp"],
              "zscore": ["spread_z", "obi_z"],
              "both":   ["spread_dp", "obi_dp", "spread_z", "obi_z"]}[args.gate_source]
    _mean = tr_ds.gate.float().mean(dim=0); _std = tr_ds.gate.float().std(dim=0)
    print("Gate train-set stats (raw, before standardisation): " +
          ", ".join(f"{n}: mean={m:.6g} std={s:.6g}" for n, m, s in zip(_names, _mean.tolist(), _std.tolist())))
    _std = torch.where(_std < 1e-12, torch.ones_like(_std), _std)
    GATE_STATS["mean"] = [float(v) for v in _mean.tolist()]; GATE_STATS["std"] = [float(v) for v in _std.tolist()]
    for ds in [tr_ds, vl_ds] + list(te_ds.datasets):
        ds.gate = (ds.gate.float() - _mean) / _std
    # drop_last=True on the TRAIN loader only, kept as a recipe
    # difference vs the other codes (which use drop_last=False).
    # The old justification was wrong: there is no BatchNorm1d on the
    # gate, and BatchNorm2d in the backbone sees many values per
    # channel, so a batch of size 1 does not crash it. Dropping the
    # final partial train batch loses at most 63 windows.
    # Train loader gets its own generator, seeded with args.seed, so
    # the shuffle order is the same as the other models for a given
    # seed (same train window count in all four). drop_last=True
    # drops only the final partial batch, so the earlier batches
    # match the other models exactly.
    g = torch.Generator().manual_seed(args.seed)
    tr_dl = DataLoader(tr_ds, args.batch_size, shuffle=True, generator=g, drop_last=True, **kw)
    vl_dl = DataLoader(vl_ds, args.batch_size, shuffle=False, **kw)
    te_dl = DataLoader(te_ds, args.batch_size, shuffle=False, **kw)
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

class VGLOB(nn.Module):
    """
    VGLOB: DeepLOB backbone + FiLM gate conditioned on spread and OBI.
    - No BatchNorm/LayerNorm on the gate. Gate inputs arrive already
      standardised with fixed TRAIN-set mean/std (see make_loaders):
      a batch norm's eps would swamp a DecPre spread with std ~1e-4,
      and a norm across the two features would collapse the gate to
      which of spread/OBI is larger. Residual gamma (1 + gate), beta = gate
    - Gate inputs are precomputed by LOBDataset, both definitions kept:
      DecPre [spread_dp, OBI_dp] (standard) and ZScore
      [spread_z, OBI_z] (unstable — see header). --gate-source selects
      decpre (2 inputs, default), zscore (2 inputs), or both (4 inputs).
      Both are window-means over the 100-event window.
    - CosineAnnealingLR (handled in train loop)
    """
    def __init__(self):
        super().__init__()
        self.backbone  = Backbone(conv=32)
        d = 192  # 32-filter backbone, fixed for all non-DeepLOB models
        g = 4 if args.gate_source == "both" else 2  # gate inputs: 2 (decpre/zscore) or 4 (both)
        self.gate_fc   = nn.Linear(g, d * 2)  # gate_in already standardised with train-set stats
        self.lstm      = nn.LSTM(d, 64, num_layers=1, batch_first=True)
        self.fc        = nn.Linear(64, N_CLASSES)

    def forward(self, x, gate_in):
        # gate_in: (B, g) precomputed [spread, OBI] (+ ZScore pair if --gate-source both),
        # already standardised with fixed train-set mean/std in make_loaders
        gate  = self.gate_fc(gate_in)  # (B, 2*D)
        d = gate.shape[1] // 2
        gamma = 1.0 + gate[:, :d]
        beta  = gate[:, d:]
        h     = self.backbone(x)                     # (B, 82, 192)
        h     = h * gamma.unsqueeze(1) + beta.unsqueeze(1)
        h, _  = self.lstm(h)
        return self.fc(h[:, -1])

def evaluate(model, loader, criterion):
    model.eval(); losses, preds, targets = [], [], []
    with torch.no_grad():
        for x, g, y in loader:
            x, g, y = x.to(DEVICE), g.to(DEVICE), y.to(DEVICE)
            logits = model(x, g); losses.append(criterion(logits, y).item())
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
    plt.ylim(0,1.05); plt.ylabel("F1"); plt.title(f"Per-class F1 ({NORM} VGLOB)"); plt.grid(axis="y")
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
    print(f"\n{'='*65}\nVGLOB | {NORM} | K_INDEX={K_INDEX} (k={K_RAW[K_INDEX]} raw) | lr={args.lr} | N_FEATS={N_FEATS}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}\n{'='*65}")
    for ep in range(1, args.epochs+1):
        t0 = datetime.now(); model.train(); tl = tc = tn = 0
        for x, g, y in tr_dl:
            x, g, y = x.to(DEVICE), g.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True); logits = model(x, g); loss = crit(logits, y)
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
    model = VGLOB().to(DEVICE)
    history, best_ep, best_f1, tm, best_state = train(model, tr_dl, vl_dl, te_dl)
    prefix = args.out.replace(".json","")
    results = {"model":"VGLOB","norm":NORM,"k_index":K_INDEX,"k_raw":K_RAW[K_INDEX],"variant":args.variant,"fusion":None,"n_feats":N_FEATS,"n_params":sum(p.numel() for p in model.parameters()),
               "protocol":"CF_7 train/val (embargo=100), Test CF_7+CF_8+CF_9 (3-day, paper Setup 2)",
               "gate_source":args.gate_source,
               "gate_train_mean":GATE_STATS["mean"], "gate_train_std":GATE_STATS["std"],
               "note":"VGLOB, train-set gate standardisation, both OBI definitions kept (decpre/zscore/both)",

               "hyperparams":{"epochs":args.epochs,"batch_size":args.batch_size,
                              "lr":args.lr,"seq_size":SEQ_SIZE,"seed":args.seed,"embargo":EMBARGO,"scheduler":"CosineAnnealingLR","patience":args.patience},
               "best_epoch":best_ep,"best_val_f1":best_f1,"test":tm,"history":history}
    with open(args.out,"w") as f: json.dump(results, f, indent=2)
    torch.save(best_state, prefix + "_best.pt")
    save_plots(history, tm, prefix)
    print(f"\nSaved → {args.out}  |  {prefix}_best.pt  |  acc={tm['accuracy']:.4f}  macro-F1={tm['macro_f1']:.4f}")

if __name__ == "__main__": main()
