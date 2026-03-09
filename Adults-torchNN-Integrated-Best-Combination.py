"""
Part 4: Integrated baseline = Adam (best from Part 2) + best regularization (Part 3)
on same Adult split/architecture. Then RO fine-tuning on last k layers with 10% of Part 1 budget.
Uses standard Adam only (not SGD). Best RO algorithm and k from Part 1 (Adults-torchNN.py).
"""
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim
import matplotlib.pyplot as plt

# ---------- Hyperparameters (best from Part 2 Adam ablation + Part 3 regularization) ----------
# Adam (standard): best from heatmaps in Adults-torchNN-AdamAblation.py
LR = 1e-4
BETAS = (0.9, 0.999)
BATCH_SIZE = 128
WEIGHT_DECAY = 1e-4  # L2
# Regularization: best from Adults-torchNN-Regularization-Study.py
HIDDEN = (64, 64)
DROPOUT = 0.3
EARLY_STOP_PATIENCE = 15
MIN_DELTA = 1e-4
EPOCHS = 200
SEED = 42
# Part 1 RO (Adults-torchNN.py): best RO = RHC, best k = 2; budget Part 1 = 2000 -> Part 4 = 200
BEST_K = 2
RO_BUDGET_PART4 = 200  # 10% of Part 1's 2000
RHC_STEP_SIZE = 0.01
RHC_RESTART_EVERY = 50
PARAM_CAP = 50000

# ---------- Data (same split as all parts) ----------
df = pd.read_csv("adult.csv")
y = df["class"]
X = df.drop(columns=["class"], errors="ignore")
X = pd.get_dummies(X, drop_first=False, dtype=float)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

scaler = StandardScaler(with_mean=False)
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

X_train_t = torch.tensor(X_train_s.to_numpy() if hasattr(X_train_s, "to_numpy") else X_train_s, dtype=torch.float32)
X_val_t = torch.tensor(X_val_s.to_numpy() if hasattr(X_val_s, "to_numpy") else X_val_s, dtype=torch.float32)
X_test_t = torch.tensor(X_test_s.to_numpy() if hasattr(X_test_s, "to_numpy") else X_test_s, dtype=torch.float32)

y_train_int = (y_train == ">50K").astype(int)
y_train_t = torch.tensor(y_train_int.to_numpy(), dtype=torch.long)
y_test_int = (y_test == ">50K").astype(int)
y_test_t = torch.tensor(y_test_int.to_numpy(), dtype=torch.long)
y_val_int = (y_val == ">50K").astype(int)
y_val_t = torch.tensor(y_val_int.to_numpy(), dtype=torch.long)


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout=0):
        super(MLP, self).__init__()
        layers = []
        prev = input_size
        for h in hidden_size:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, output_size))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


def train_mlp_adam(model, X_train, y_train, X_val, y_val, epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE,
                   dropout=DROPOUT, seed=SEED, weight_decay=WEIGHT_DECAY, patience=EARLY_STOP_PATIENCE,
                   min_delta=MIN_DELTA, load_best=True):
    """Train with standard Adam + L2 + early stopping. Returns model, history with grad_evals and wall_clock."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, betas=BETAS, weight_decay=weight_decay)

    global_step = 0
    t_start = time.perf_counter()
    train_losses, train_f1s, val_losses, val_f1s, val_accs = [], [], [], [], []
    best_val_loss = float('inf')
    best_state = None
    patience_left = patience

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            global_step += 1
            running_loss += loss.item() * X_batch.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(train_loss)

        model.eval()
        train_preds, train_targets = [], []
        with torch.no_grad():
            for X_batch, y_batch in train_loader:
                logits = model(X_batch)
                train_preds.append(torch.argmax(logits, dim=1).cpu().numpy())
                train_targets.append(y_batch.cpu().numpy())
        train_true = np.concatenate(train_targets)
        train_pred = np.concatenate(train_preds)
        train_f1 = f1_score(train_true, train_pred, average="macro", zero_division=0)
        train_f1s.append(train_f1)

        running_val_loss = 0.0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                logits = model(X_batch)
                running_val_loss += criterion(logits, y_batch).item() * X_batch.size(0)
                all_preds.append(torch.argmax(logits, dim=1).cpu().numpy())
                all_targets.append(y_batch.cpu().numpy())
        val_loss = running_val_loss / len(val_loader.dataset)
        val_losses.append(val_loss)
        y_true = np.concatenate(all_targets)
        y_pred = np.concatenate(all_preds)
        val_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        val_acc = accuracy_score(y_true, y_pred)
        val_f1s.append(val_f1)
        val_accs.append(val_acc)
        print(f"Epoch {epoch}/{epochs}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"Early stopping at epoch {epoch}")
                break

    if load_best and best_state is not None:
        model.load_state_dict(best_state)

    wall_clock = time.perf_counter() - t_start
    history = {
        'train_losses': train_losses, 'val_losses': val_losses,
        'train_f1s': train_f1s, 'val_f1s': val_f1s, 'val_accs': val_accs,
        'grad_evals': global_step,
        'wall_clock_time': wall_clock,
    }
    return model, history


def freeze_all_but_last_k_layers(model: nn.Module, k: int) -> nn.Module:
    for param in model.parameters():
        param.requires_grad = False
    linear_layers = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    if k > len(linear_layers):
        raise ValueError(f"k={k} but model has only {len(linear_layers)} linear layers.")
    for linear_layer in linear_layers[-k:]:
        for param in linear_layer.parameters():
            param.requires_grad = True
    return model


def theta_dim(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_theta_into_trainable_params(model: nn.Module, theta) -> None:
    params = [p for p in model.parameters() if p.requires_grad]
    expected = sum(p.numel() for p in params)
    n_theta = np.asarray(theta).size
    if n_theta != expected:
        raise ValueError(f"Theta has {n_theta} elements, model needs {expected}.")
    theta_t = torch.as_tensor(theta, dtype=params[0].dtype, device=params[0].device)
    idx = 0
    with torch.no_grad():
        for param in params:
            num_elements = param.numel()
            param.data.copy_(theta_t[idx:idx + num_elements].view_as(param))
            idx += num_elements


def make_objective(model, X_val_t, y_val_t, lambda_l2=0.0, batch_size=128):
    criterion = nn.CrossEntropyLoss()
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False)

    def objective(theta):
        load_theta_into_trainable_params(model, theta)
        model.eval()
        running_loss = 0.0
        total_n = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                bs = X_batch.size(0)
                running_loss += criterion(model(X_batch), y_batch).item() * bs
                total_n += bs
        val_loss = running_loss / total_n
        if lambda_l2 > 0:
            val_loss += lambda_l2 * float(np.dot(theta, theta))
        return val_loss

    return objective


def rhc(objective, theta0, budget_evals=2000, step_size=0.01, restart_every=250, seed=42):
    np.random.seed(seed)
    n = len(theta0)
    best_theta = theta0.copy()
    best_loss = objective(theta0)
    curve = [best_loss]
    theta = theta0.copy()
    current_loss = best_loss
    eval_used = 1

    while eval_used < budget_evals:
        if restart_every > 0 and eval_used % restart_every == 0 and eval_used > 0:
            theta = best_theta.copy()
            current_loss = best_loss
        noise = np.random.randn(n)
        theta_prime = theta + step_size * noise
        loss_prime = objective(theta_prime)
        eval_used += 1
        if loss_prime < current_loss:
            theta = theta_prime
            current_loss = loss_prime
            if current_loss < best_loss:
                best_theta = theta.copy()
                best_loss = current_loss
        curve.append(best_loss)
        if eval_used >= budget_evals:
            break
    return best_theta, best_loss, eval_used, curve


def eval_model(model, X, y, batch_size=128):
    model.eval()
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    running_loss, all_preds, all_targets = 0.0, [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            logits = model(X_batch)
            running_loss += criterion(logits, y_batch).item() * X_batch.size(0)
            all_preds.append(torch.argmax(logits, dim=1).cpu().numpy())
            all_targets.append(y_batch.cpu().numpy())
    loss = running_loss / len(loader.dataset)
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    return loss, acc, f1


# ========== Step 1: Build and train integrated model (Adam + best regularization) ==========
input_size = X_train_t.shape[1]
output_size = int(y_train_t.unique().numel())

model = MLP(input_size=input_size, hidden_size=HIDDEN, output_size=output_size, dropout=DROPOUT)
print("--- Pre-RO: Training integrated model (Adam + L2 + dropout + early stopping) ---")
t_train_start = time.perf_counter()
model, history = train_mlp_adam(
    model, X_train_t, y_train_t, X_val_t, y_val_t,
    epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE, dropout=DROPOUT, seed=SEED,
    weight_decay=WEIGHT_DECAY, patience=EARLY_STOP_PATIENCE, min_delta=MIN_DELTA, load_best=True
)
pre_ro_wall_clock = time.perf_counter() - t_train_start

best_val_loss_pre = min(history['val_losses'])
test_loss_pre, test_acc_pre, test_f1_pre = eval_model(model, X_test_t, y_test_t, batch_size=BATCH_SIZE)
grad_evals_pre = history['grad_evals']

print("\n--- Pre-RO integrated model (reference point) ---")
print(f"  Best validation loss: {best_val_loss_pre:.4f}")
print(f"  Test loss: {test_loss_pre:.4f}, Test accuracy: {test_acc_pre:.4f}, Test Macro-F1: {test_f1_pre:.4f}")
print(f"  Wall-clock time: {pre_ro_wall_clock:.2f}s")
print(f"  Gradient evaluations / updates: {grad_evals_pre}")

# Save integrated weights for RO fine-tuning (we keep training from this state)
integrated_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

# ========== Step 2: Freeze all but last k layers ==========
model = freeze_all_but_last_k_layers(model, BEST_K)
trainable = theta_dim(model)
print(f"\n--- RO setup: last k={BEST_K} layers trainable, {trainable} parameters ---")
if trainable > PARAM_CAP:
    print(f"  WARNING: trainable params {trainable} exceed cap {PARAM_CAP} (Part 1 cap). Proceeding anyway for Part 4.")

# ========== Step 3: Load trained integrated weights (no random init); RO fine-tune with 10% budget ==========
# Model already has integrated_state; we only unfroze last k layers, so weights are still the trained ones.
theta0 = np.concatenate([p.detach().cpu().numpy().ravel() for p in model.parameters() if p.requires_grad])
objective = make_objective(model, X_val_t, y_val_t, lambda_l2=0.0, batch_size=BATCH_SIZE)

print(f"\n--- RO fine-tuning (RHC, budget={RO_BUDGET_PART4} evals, step_size={RHC_STEP_SIZE}, restart_every={RHC_RESTART_EVERY}) ---")
t_ro_start = time.perf_counter()
best_theta, best_ro_loss, ro_evals_used, ro_curve = rhc(
    objective, theta0, budget_evals=RO_BUDGET_PART4,
    step_size=RHC_STEP_SIZE, restart_every=RHC_RESTART_EVERY, seed=SEED
)
ro_wall_clock = time.perf_counter() - t_ro_start

load_theta_into_trainable_params(model, best_theta)
test_loss_post, test_acc_post, test_f1_post = eval_model(model, X_test_t, y_test_t, batch_size=BATCH_SIZE)

print(f"  RO best validation loss: {best_ro_loss:.4f}")
print(f"  RO function evaluations used: {ro_evals_used}")
print(f"  RO wall-clock: {ro_wall_clock:.2f}s")
print("\n--- Post-RO (after fine-tuning last k layers) ---")
print(f"  Test loss: {test_loss_post:.4f}, Test accuracy: {test_acc_post:.4f}, Test Macro-F1: {test_f1_post:.4f}")

# ========== Summary table ==========
summary = [
    {
        "stage": "Pre-RO (Adam + reg)",
        "best_val_loss": best_val_loss_pre,
        "test_loss": test_loss_pre,
        "test_acc": test_acc_pre,
        "test_macro_f1": test_f1_pre,
        "wall_clock_s": pre_ro_wall_clock,
        "grad_evals": grad_evals_pre,
        "ro_func_evals": 0,
    },
    {
        "stage": "Post-RO (RHC fine-tune)",
        "best_val_loss": best_ro_loss,
        "test_loss": test_loss_post,
        "test_acc": test_acc_post,
        "test_macro_f1": test_f1_post,
        "wall_clock_s": pre_ro_wall_clock + ro_wall_clock,
        "grad_evals": grad_evals_pre,
        "ro_func_evals": ro_evals_used,
    },
]
df_summary = pd.DataFrame(summary)
print("\n--- Part 4 summary ---")
print(df_summary.to_string(index=False))
df_summary.to_csv("adults_integrated_part4_summary.csv", index=False)
print("\nSaved to adults_integrated_part4_summary.csv")

# Optional: plot pre-RO train/val loss
plt.figure(figsize=(8, 5))
plt.plot(history['train_losses'], label="Train Loss")
plt.plot(history['val_losses'], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("Integrated (Adam + reg): Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.savefig("adults_integrated_train_val_loss.png", dpi=150, bbox_inches="tight")
plt.close()

# RO curve (best val loss vs evals)
plt.figure(figsize=(8, 5))
plt.plot(range(len(ro_curve)), ro_curve, label="RHC (best val loss)")
plt.xlabel("Function evaluations")
plt.ylabel("Best validation loss")
plt.title(f"Part 4 RO fine-tuning (k={BEST_K}, budget={RO_BUDGET_PART4} evals)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("adults_integrated_ro_curve.png", dpi=150, bbox_inches="tight")
plt.close()

# ========== Final comparison panel: Part 1, Part 2, Part 3, Part 4 pre-RO, Part 4 post-RO ==========
def _safe_read_csv(path, default=None):
    try:
        return pd.read_csv(path)
    except Exception:
        return default

comparison_rows = []

# Part 1 best (RO-only): adults_ro_summary.csv, best by best_val_loss
ro_df = _safe_read_csv("adults_ro_summary.csv")
if ro_df is not None and len(ro_df) > 0:
    best_ro_idx = ro_df["best_val_loss"].idxmin()
    r = ro_df.loc[best_ro_idx]
    comparison_rows.append({
        "method": f"Part 1 best (RO {r['method']} k={int(r['k'])})",
        "test_loss": np.nan,  # not in CSV
        "test_acc": float(r["test_acc"]),
        "test_macro_f1": float(r["test_f1"]),
    })
else:
    comparison_rows.append({"method": "Part 1 best (RO)", "test_loss": np.nan, "test_acc": np.nan, "test_macro_f1": np.nan})

# Part 2 best Adam: adult_optimizer_best_test.csv if present, else adult_optimizer_summary (val loss only)
part2_df = _safe_read_csv("adult_optimizer_best_test.csv")
if part2_df is not None and len(part2_df) > 0 and "test_loss" in part2_df.columns:
    r = part2_df.iloc[0]
    comparison_rows.append({
        "method": "Part 2 best Adam",
        "test_loss": float(r["test_loss"]),
        "test_acc": float(r["test_acc"]),
        "test_macro_f1": float(r["test_macro_f1"]),
    })
else:
    opt_summary = _safe_read_csv("adult_optimizer_summary.csv")
    if opt_summary is not None and len(opt_summary) > 0:
        adam_rows = opt_summary[opt_summary["Method"].str.contains("Adam", na=False)]
        if len(adam_rows) > 0:
            col_val = "Best Val Loss (median)"
            best_adam = adam_rows.loc[adam_rows[col_val].idxmin()]
            comparison_rows.append({
                "method": "Part 2 best Adam (val loss)",
                "test_loss": float(best_adam[col_val]),
                "test_acc": np.nan,
                "test_macro_f1": np.nan,
            })
        else:
            comparison_rows.append({"method": "Part 2 best Adam", "test_loss": np.nan, "test_acc": np.nan, "test_macro_f1": np.nan})
    else:
        comparison_rows.append({"method": "Part 2 best Adam", "test_loss": np.nan, "test_acc": np.nan, "test_macro_f1": np.nan})

# Part 3 best regularized: adults_reg_report.csv "Best combination"
reg_df = _safe_read_csv("adults_reg_report.csv")
if reg_df is not None and len(reg_df) > 0:
    combo = reg_df[reg_df["config"].str.contains("Best combination", na=False)]
    if len(combo) > 0:
        r = combo.iloc[0]
        comparison_rows.append({
            "method": "Part 3 best (L2+Drop+ES)",
            "test_loss": float(r["test_loss"]),
            "test_acc": float(r["test_acc"]),
            "test_macro_f1": float(r["test_macro_f1"]),
        })
    else:
        comparison_rows.append({"method": "Part 3 best", "test_loss": np.nan, "test_acc": np.nan, "test_macro_f1": np.nan})
else:
    comparison_rows.append({"method": "Part 3 best", "test_loss": np.nan, "test_acc": np.nan, "test_macro_f1": np.nan})

# Part 4 pre-RO and post-RO
comparison_rows.append({
    "method": "Part 4 pre-RO",
    "test_loss": test_loss_pre,
    "test_acc": test_acc_pre,
    "test_macro_f1": test_f1_pre,
})
comparison_rows.append({
    "method": "Part 4 post-RO",
    "test_loss": test_loss_post,
    "test_acc": test_acc_post,
    "test_macro_f1": test_f1_post,
})

df_compare = pd.DataFrame(comparison_rows)
df_compare.to_csv("adults_final_comparison.csv", index=False)
print("\n--- Final comparison (all parts) ---")
print(df_compare.to_string(index=False))
print("Saved to adults_final_comparison.csv")

# Final comparison figure: 3 subplots (test loss, test acc, test macro-F1)
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
methods = df_compare["method"].tolist()
x = np.arange(len(methods))
width = 0.6

# Test loss (use val loss for Part 2 if test not available; lower is better)
loss_vals = df_compare["test_loss"].values
loss_vals = np.where(np.isnan(loss_vals), 0, loss_vals)
colors_loss = ["#2ecc71" if "post-RO" in m else "#3498db" if "Part 4" in m else "#95a5a6" for m in methods]
bars0 = axes[0].bar(x, loss_vals, width, color=colors_loss, edgecolor="black", linewidth=0.5)
axes[0].set_ylabel("Loss (lower is better)")
axes[0].set_title("Test loss (or val loss for Part 2)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(methods, rotation=45, ha="right")
axes[0].grid(True, axis="y", alpha=0.3)
for i, (v, m) in enumerate(zip(df_compare["test_loss"], methods)):
    if np.isnan(v):
        bars0[i].set_hatch("//")
        bars0[i].set_alpha(0.7)

# Test accuracy (higher is better)
acc_vals = df_compare["test_acc"].values
acc_vals = np.where(np.isnan(acc_vals), 0, acc_vals)
colors_acc = ["#2ecc71" if "post-RO" in m else "#3498db" if "Part 4" in m else "#95a5a6" for m in methods]
bars1 = axes[1].bar(x, acc_vals, width, color=colors_acc, edgecolor="black", linewidth=0.5)
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Test accuracy")
axes[1].set_xticks(x)
axes[1].set_xticklabels(methods, rotation=45, ha="right")
axes[1].grid(True, axis="y", alpha=0.3)
for i, v in enumerate(df_compare["test_acc"]):
    if np.isnan(v):
        bars1[i].set_hatch("//")
        bars1[i].set_alpha(0.7)

# Test macro-F1 (higher is better)
f1_vals = df_compare["test_macro_f1"].values
f1_vals = np.where(np.isnan(f1_vals), 0, f1_vals)
colors_f1 = ["#2ecc71" if "post-RO" in m else "#3498db" if "Part 4" in m else "#95a5a6" for m in methods]
bars2 = axes[2].bar(x, f1_vals, width, color=colors_f1, edgecolor="black", linewidth=0.5)
axes[2].set_ylabel("Macro-F1")
axes[2].set_title("Test macro-F1")
axes[2].set_xticks(x)
axes[2].set_xticklabels(methods, rotation=45, ha="right")
axes[2].grid(True, axis="y", alpha=0.3)
for i, v in enumerate(df_compare["test_macro_f1"]):
    if np.isnan(v):
        bars2[i].set_hatch("//")
        bars2[i].set_alpha(0.7)

fig.suptitle("Adult: Final comparison — Part 1 (RO) | Part 2 (Adam) | Part 3 (Reg) | Part 4 (integrated + RO)", fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig("adults_final_comparison_panel.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved to adults_final_comparison_panel.png")

# ========== Frontier plot: test Macro-F1 vs total compute (time and evaluations) ==========
frontier_rows = []

# Part 1 best
if ro_df is not None and len(ro_df) > 0:
    r = ro_df.loc[ro_df["best_val_loss"].idxmin()]
    frontier_rows.append({
        "method": f"Part 1 best (RO {r['method']} k={int(r['k'])})",
        "total_wall_clock_s": float(r["wall_clock_s"]),
        "total_evals": int(r["func_evals"]) + int(r["grad_evals"]),
        "test_macro_f1": float(r["test_f1"]),
    })
else:
    frontier_rows.append({"method": "Part 1 best (RO)", "total_wall_clock_s": np.nan, "total_evals": np.nan, "test_macro_f1": np.nan})

# Part 2 best Adam
part2_test = _safe_read_csv("adult_optimizer_best_test.csv")
opt_summary_f = _safe_read_csv("adult_optimizer_summary.csv")
if part2_test is not None and len(part2_test) > 0 and "test_macro_f1" in part2_test.columns:
    r = part2_test.iloc[0]
    tw = float(r["wall_clock_s"]) if "wall_clock_s" in r.index else np.nan
    te = int(r["total_evals"]) if "total_evals" in r.index else np.nan
    if pd.isna(te) and opt_summary_f is not None and len(opt_summary_f) > 0:
        adam_f = opt_summary_f[opt_summary_f["Method"].str.contains("Adam", na=False)]
        if len(adam_f) > 0:
            te = int(adam_f.loc[adam_f["Best Val Loss (median)"].idxmin(), "#Grad Evals"])
    frontier_rows.append({"method": "Part 2 best Adam", "total_wall_clock_s": tw, "total_evals": te, "test_macro_f1": float(r["test_macro_f1"])})
else:
    if opt_summary_f is not None and len(opt_summary_f) > 0:
        adam_f = opt_summary_f[opt_summary_f["Method"].str.contains("Adam", na=False)]
        if len(adam_f) > 0:
            best_a = adam_f.loc[adam_f["Best Val Loss (median)"].idxmin()]
            frontier_rows.append({
                "method": "Part 2 best Adam",
                "total_wall_clock_s": np.nan,
                "total_evals": int(best_a["#Grad Evals"]),
                "test_macro_f1": np.nan,
            })
        else:
            frontier_rows.append({"method": "Part 2 best Adam", "total_wall_clock_s": np.nan, "total_evals": np.nan, "test_macro_f1": np.nan})
    else:
        frontier_rows.append({"method": "Part 2 best Adam", "total_wall_clock_s": np.nan, "total_evals": np.nan, "test_macro_f1": np.nan})

# Part 3 best
if reg_df is not None and len(reg_df) > 0:
    combo = reg_df[reg_df["config"].str.contains("Best combination", na=False)]
    if len(combo) > 0:
        r = combo.iloc[0]
        frontier_rows.append({
            "method": "Part 3 best (L2+Drop+ES)",
            "total_wall_clock_s": float(r["wall_clock_time"]),
            "total_evals": int(r["grad_evals"]),
            "test_macro_f1": float(r["test_macro_f1"]),
        })
    else:
        frontier_rows.append({"method": "Part 3 best", "total_wall_clock_s": np.nan, "total_evals": np.nan, "test_macro_f1": np.nan})
else:
    frontier_rows.append({"method": "Part 3 best", "total_wall_clock_s": np.nan, "total_evals": np.nan, "test_macro_f1": np.nan})

# Part 4 pre-RO and post-RO
frontier_rows.append({
    "method": "Part 4 pre-RO",
    "total_wall_clock_s": pre_ro_wall_clock,
    "total_evals": grad_evals_pre,
    "test_macro_f1": test_f1_pre,
})
frontier_rows.append({
    "method": "Part 4 post-RO",
    "total_wall_clock_s": pre_ro_wall_clock + ro_wall_clock,
    "total_evals": grad_evals_pre + ro_evals_used,
    "test_macro_f1": test_f1_post,
})

df_frontier = pd.DataFrame(frontier_rows)
df_frontier.to_csv("adults_frontier_data.csv", index=False)
print("\n--- Frontier data (test Macro-F1 vs total compute) ---")
print(df_frontier.to_string(index=False))
print("Saved to adults_frontier_data.csv")

# Frontier figure: two subplots — test Macro-F1 vs wall-clock time, test Macro-F1 vs total evals
fig2, (ax_time, ax_evals) = plt.subplots(1, 2, figsize=(12, 5))
valid_time = ~df_frontier["total_wall_clock_s"].isna() & ~df_frontier["test_macro_f1"].isna()
valid_evals = ~df_frontier["total_evals"].isna() & ~df_frontier["test_macro_f1"].isna()

if valid_time.any():
    x_t = df_frontier.loc[valid_time, "total_wall_clock_s"].values
    y_t = df_frontier.loc[valid_time, "test_macro_f1"].values
    labels_t = df_frontier.loc[valid_time, "method"].tolist()
    ax_time.scatter(x_t, y_t, s=80, color="steelblue", edgecolor="black", zorder=2)
    for i, lb in enumerate(labels_t):
        ax_time.annotate(lb, (x_t[i], y_t[i]), xytext=(5, 5), textcoords="offset points", fontsize=8, rotation=15, ha="left")
    ax_time.set_xlabel("Total compute (wall-clock time, s)")
    ax_time.set_ylabel("Test Macro-F1")
    ax_time.set_title("Frontier: Test Macro-F1 vs wall-clock time")
    ax_time.grid(True, alpha=0.3)
else:
    ax_time.set_xlabel("Total compute (wall-clock time, s)")
    ax_time.set_ylabel("Test Macro-F1")
    ax_time.set_title("Frontier: Test Macro-F1 vs wall-clock time (no data)")

if valid_evals.any():
    x_e = df_frontier.loc[valid_evals, "total_evals"].values
    y_e = df_frontier.loc[valid_evals, "test_macro_f1"].values
    labels_e = df_frontier.loc[valid_evals, "method"].tolist()
    ax_evals.scatter(x_e, y_e, s=80, color="coral", edgecolor="black", zorder=2)
    for i, lb in enumerate(labels_e):
        ax_evals.annotate(lb, (x_e[i], y_e[i]), xytext=(5, 5), textcoords="offset points", fontsize=8, rotation=15, ha="left")
    ax_evals.set_xlabel("Total compute (evaluations)")
    ax_evals.set_ylabel("Test Macro-F1")
    ax_evals.set_title("Frontier: Test Macro-F1 vs total evaluations")
    ax_evals.grid(True, alpha=0.3)
else:
    ax_evals.set_xlabel("Total compute (evaluations)")
    ax_evals.set_ylabel("Test Macro-F1")
    ax_evals.set_title("Frontier: Test Macro-F1 vs total evaluations (no data)")

fig2.suptitle("Adult: Frontier plot — test metric vs total compute", fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("adults_frontier_test_f1_vs_compute.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved to adults_frontier_test_f1_vs_compute.png")
