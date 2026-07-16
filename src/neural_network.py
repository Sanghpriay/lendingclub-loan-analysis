"""
LendingClub Loan Analysis — Deep Learning Default Prediction (Q3)

Trains a PyTorch dense neural network to predict loan default, using a
sequential greedy hyperparameter search (architecture -> learning rate ->
batch size -> dropout, each stage fixing the winners of the previous one)
rather than a full grid search over all combinations.

Consumes the outputs of src/policy_and_clustering.R (data/loan_cleaned.csv,
data/loan_clusters.csv) — run that script first.

Usage:
    python src/neural_network.py --cleaned data/loan_cleaned.csv \
                                  --clusters data/loan_clusters.csv \
                                  --outdir results

See README.md for the full write-up and results.

Note on reproducibility: even with a fixed seed, PyTorch's CPU/GPU floating-
point operations aren't bit-identical across hardware or library versions, so
exact metrics (and occasionally which config nominally "wins" a stage when
several are within ~0.001 AUC of each other) can vary slightly by machine.
The qualitative finding — hyperparameters barely move the needle once you
have the right features — holds regardless.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


class LoanDNN(nn.Module):
    """Flexible dense network — accepts any list of hidden layer sizes."""

    def __init__(self, input_dim, hidden_sizes, dropout_rate=0.3):
        super().__init__()
        layers, in_d = [], input_dim
        for i, out_d in enumerate(hidden_sizes):
            layers += [
                nn.Linear(in_d, out_d),
                nn.BatchNorm1d(out_d),
                nn.ReLU(),
                nn.Dropout(dropout_rate if i < len(hidden_sizes) - 1 else dropout_rate * 0.67),
            ]
            in_d = out_d
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_model(hidden_sizes, batch_size, lr, X_train_sc, y_train, X_val_sc, y_val,
                 X_test_sc, y_test, pos_weight, device, dropout=0.3, weight_decay=1e-4,
                 max_epochs=100, patience=10, name="Model"):
    """Train one hyperparameter configuration with early stopping on validation loss."""
    arch = "->".join(str(h) for h in hidden_sizes) + "->1"
    print(f"  {name}\n    arch={arch}  batch={batch_size}  lr={lr}  dropout={dropout}")

    tr_ld = DataLoader(
        TensorDataset(torch.FloatTensor(X_train_sc), torch.FloatTensor(y_train).unsqueeze(1)),
        batch_size=batch_size, shuffle=True)
    vl_ld = DataLoader(
        TensorDataset(torch.FloatTensor(X_val_sc), torch.FloatTensor(y_val).unsqueeze(1)),
        batch_size=batch_size, shuffle=False)

    torch.manual_seed(SEED)
    model = LoanDNN(X_train_sc.shape[1], hidden_sizes, dropout).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    best_vl, no_imp, best_state = float("inf"), 0, None
    tr_losses, vl_losses = [], []

    for _ in range(max_epochs):
        model.train()
        run = 0.0
        for X_b, y_b in tr_ld:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            optimizer.step()
            run += loss.item() * X_b.size(0)
        tr_losses.append(run / len(tr_ld.dataset))

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for X_b, y_b in vl_ld:
                X_b, y_b = X_b.to(device), y_b.to(device)
                vl += criterion(model(X_b), y_b).item() * X_b.size(0)
        epoch_vl = vl / len(vl_ld.dataset)
        vl_losses.append(epoch_vl)
        scheduler.step(epoch_vl)

        if epoch_vl < best_vl:
            best_vl, no_imp = epoch_vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vp = torch.sigmoid(model(torch.FloatTensor(X_val_sc).to(device))).squeeze(1).cpu().numpy()
        tp = torch.sigmoid(model(torch.FloatTensor(X_test_sc).to(device))).squeeze(1).cpu().numpy()

    val_auc = roc_auc_score(y_val, vp)
    tst_auc = roc_auc_score(y_test, tp)
    tst_pr = average_precision_score(y_test, tp)
    print(f"    -> epochs={len(tr_losses)}  val_auc={val_auc:.4f}  test_auc={tst_auc:.4f}")

    return dict(name=name, hidden_sizes=hidden_sizes, batch_size=batch_size, lr=lr,
                dropout=dropout, epochs=len(tr_losses), val_auc=round(val_auc, 4),
                test_auc=round(tst_auc, 4), test_pr=round(tst_pr, 4),
                tr_losses=tr_losses, vl_losses=vl_losses, model=model, test_probs=tp)


def make_df(results, cols):
    return pd.DataFrame([{c: r[c] for c in cols} for r in results])


def main():
    parser = argparse.ArgumentParser(description="Train the loan default prediction DNN.")
    parser.add_argument("--cleaned", default="data/loan_cleaned.csv")
    parser.add_argument("--clusters", default="data/loan_clusters.csv")
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    loan = pd.read_csv(args.cleaned)
    clusters = pd.read_csv(args.clusters)
    df = loan.merge(clusters, on="id", how="left")
    print(f"Shape: {df.shape}  |  Default rate: {df['loan_is_bad'].mean():.1%}")

    # ── Feature engineering ──────────────────────────────────────────────
    df_model = df.copy()
    df_model["grade_num"] = df_model["grade"].map({g: i + 1 for i, g in enumerate(["A","B","C","D","E","F","G"])}).astype(float)
    df_model["ver_num"] = df_model["verification_status"].map({"Not Verified": 0, "Source Verified": 1, "Verified": 2}).astype(float)
    purpose_dummies = pd.get_dummies(df_model["purpose"], prefix="pur", drop_first=True)
    df_model = pd.concat([df_model, purpose_dummies], axis=1)

    all_feats = (["loan_amnt", "term", "int_rate", "grade_num", "emp_length",
                   "annual_inc", "ver_num", "dti", "delinq_2yrs"] + list(purpose_dummies.columns))
    target = "loan_is_bad"
    print(f"Input features: {len(all_feats)}")

    # ── Stratified 70/15/15 split ────────────────────────────────────────
    X = df_model[all_feats].values
    y = df_model[target].values
    X_temp, X_test, y_temp, y_test, idx_temp, idx_test = train_test_split(
        X, y, np.arange(len(y)), test_size=0.15, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
        X_temp, y_temp, idx_temp, test_size=0.15 / 0.85, random_state=SEED, stratify=y_temp)

    for name, yy in [("Train", y_train), ("Validation", y_val), ("Test", y_test)]:
        print(f"  {name:<12}: {len(yy):>6,}  |  default rate: {yy.mean():.2%}")

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)
    X_all_sc = scaler.transform(X)

    w1 = (y_train == 0).sum() / (y_train == 1).sum()
    pos_weight = torch.tensor([w1], dtype=torch.float32).to(device)
    print(f"pos_weight = {w1:.2f}x  (each default treated as {w1:.1f}x more important)")

    def run(hidden, batch, lr, dropout=0.3, name="Model"):
        return train_model(hidden, batch, lr, X_train_sc, y_train, X_val_sc, y_val,
                            X_test_sc, y_test, pos_weight, device, dropout=dropout, name=name)

    # ── Stage 1: architecture ────────────────────────────────────────────
    print("=" * 55, "\nSTAGE 1 — Architecture Tuning\n" + "=" * 55)
    stage1 = [
        run([32, 16], 256, 0.001, name="A: Very Shallow (32,16)"),
        run([64, 32], 256, 0.001, name="B: Shallow (64,32)"),
        run([128, 64, 32], 256, 0.001, name="C: Medium (128,64,32)"),
        run([256, 128, 64], 256, 0.001, name="D: Wide (256,128,64)"),
        run([256, 128, 64, 32], 256, 0.001, name="E: Deep+Wide (256,128,64,32)"),
    ]
    best_arch_run = max(stage1, key=lambda r: r["val_auc"])
    BEST_ARCH = best_arch_run["hidden_sizes"]
    print(f"Best architecture: {best_arch_run['name']} (val_auc={best_arch_run['val_auc']:.4f})")

    # ── Stage 2: learning rate ───────────────────────────────────────────
    print("=" * 55, "\nSTAGE 2 — Learning Rate Tuning\n" + "=" * 55)
    stage2 = [run(BEST_ARCH, 256, lr, name=f"LR={lr}") for lr in [0.01, 0.005, 0.001, 0.0005, 0.0001]]
    best_lr_run = max(stage2, key=lambda r: r["val_auc"])
    BEST_LR = best_lr_run["lr"]
    print(f"Best learning rate: {BEST_LR} (val_auc={best_lr_run['val_auc']:.4f})")

    # ── Stage 3: batch size ──────────────────────────────────────────────
    print("=" * 55, "\nSTAGE 3 — Batch Size Tuning\n" + "=" * 55)
    stage3 = [run(BEST_ARCH, bs, BEST_LR, name=f"Batch={bs}") for bs in [64, 128, 256, 512]]
    best_batch_run = max(stage3, key=lambda r: r["val_auc"])
    BEST_BATCH = best_batch_run["batch_size"]
    print(f"Best batch size: {BEST_BATCH} (val_auc={best_batch_run['val_auc']:.4f})")

    # ── Stage 4: dropout ─────────────────────────────────────────────────
    print("=" * 55, "\nSTAGE 4 — Dropout Tuning\n" + "=" * 55)
    stage4 = [run(BEST_ARCH, BEST_BATCH, BEST_LR, dropout=d, name=f"Dropout={d}") for d in [0.0, 0.1, 0.3, 0.5]]
    best_drop_run = max(stage4, key=lambda r: r["val_auc"])
    BEST_DROPOUT = best_drop_run["dropout"]
    print(f"Best dropout: {BEST_DROPOUT} (val_auc={best_drop_run['val_auc']:.4f})")

    # ── Final model + evaluation ─────────────────────────────────────────
    print("=" * 55, "\nFINAL MODEL\n" + "=" * 55)
    final = run(BEST_ARCH, BEST_BATCH, BEST_LR, dropout=BEST_DROPOUT, name="Final")

    summary_rows = [
        {"Stage": "1 — Architecture", "Best Setting": str(BEST_ARCH), "Val AUC": best_arch_run["val_auc"], "Test AUC": best_arch_run["test_auc"]},
        {"Stage": "2 — Learning Rate", "Best Setting": str(BEST_LR), "Val AUC": best_lr_run["val_auc"], "Test AUC": best_lr_run["test_auc"]},
        {"Stage": "3 — Batch Size", "Best Setting": str(BEST_BATCH), "Val AUC": best_batch_run["val_auc"], "Test AUC": best_batch_run["test_auc"]},
        {"Stage": "4 — Dropout", "Best Setting": str(BEST_DROPOUT), "Val AUC": best_drop_run["val_auc"], "Test AUC": best_drop_run["test_auc"]},
        {"Stage": "Final Model", "Best Setting": f"arch={BEST_ARCH} lr={BEST_LR} batch={BEST_BATCH} drop={BEST_DROPOUT}",
         "Val AUC": final["val_auc"], "Test AUC": final["test_auc"]},
    ]
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))
    summary_df.to_csv(f"{args.outdir}/tuning_summary.csv", index=False)

    test_probs = final["test_probs"]
    test_auc = roc_auc_score(y_test, test_probs)
    test_pr = average_precision_score(y_test, test_probs)
    preds = (test_probs >= 0.5).astype(int)
    precision = precision_score(y_test, preds)
    recall = recall_score(y_test, preds)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"\nFinal test set — ROC-AUC: {test_auc:.4f}  PR-AUC: {test_pr:.4f}  "
          f"Precision: {precision:.3f}  Recall: {recall:.3f}  F1: {f1:.3f}")

    # ── Chart: ROC + PR + confusion matrix ───────────────────────────────
    fpr, tpr, _ = roc_curve(y_test, test_probs)
    cm = confusion_matrix(y_test, preds)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Final Model Evaluation — arch={BEST_ARCH} lr={BEST_LR} batch={BEST_BATCH} drop={BEST_DROPOUT}")

    axes[0].plot(fpr, tpr, label=f"AUC={test_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].set_title("ROC Curve"); axes[0].legend()

    from sklearn.metrics import precision_recall_curve
    prec_c, rec_c, _ = precision_recall_curve(y_test, test_probs)
    axes[1].plot(rec_c, prec_c, label=f"PR-AUC={test_pr:.3f}")
    axes[1].axhline(y_test.mean(), color="grey", linestyle=":", label=f"No-skill ({y_test.mean():.1%})")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Precision-Recall Curve"); axes[1].legend()

    im = axes[2].imshow(cm, cmap="Blues")
    axes[2].set_xticks([0, 1]); axes[2].set_xticklabels(["Pred: Good", "Pred: Default"])
    axes[2].set_yticks([0, 1]); axes[2].set_yticklabels(["Act: Good", "Act: Default"])
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            axes[2].text(j, i, f"{cm[i,j]:,}\n({cm[i,j]/total:.1%})", ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black", fontweight="bold")
    axes[2].set_title("Confusion Matrix (thr=0.50)")

    plt.tight_layout()
    plt.savefig(f"{args.outdir}/final_evaluation.png", dpi=150)
    plt.close()

    # ── Per-cluster performance ──────────────────────────────────────────
    test_clusters = df_model["cluster"].values[idx_test]
    cluster_rows = []
    for c in sorted(pd.Series(test_clusters).dropna().unique()):
        mask = test_clusters == c
        yc, pc = y_test[mask], test_probs[mask]
        cluster_rows.append({
            "Cluster": int(c), "N": int(mask.sum()), "Default Rate": f"{yc.mean():.1%}",
            "ROC_AUC": round(roc_auc_score(yc, pc), 4) if len(set(yc)) > 1 else float("nan"),
            "PR_AUC": round(average_precision_score(yc, pc), 4) if len(set(yc)) > 1 else float("nan"),
        })
    cluster_df = pd.DataFrame(cluster_rows)
    print("\n── Per-cluster performance ──")
    print(cluster_df.to_string(index=False))
    cluster_df.to_csv(f"{args.outdir}/cluster_performance.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(cluster_df["Cluster"].astype(str), cluster_df["ROC_AUC"])
    ax.set_xlabel("Cluster"); ax.set_ylabel("ROC-AUC"); ax.set_title("Model Performance by Borrower Cluster")
    plt.tight_layout()
    plt.savefig(f"{args.outdir}/cluster_performance.png", dpi=150)
    plt.close()

    print(f"\nDone. Charts and metrics saved to {args.outdir}/")


if __name__ == "__main__":
    main()
