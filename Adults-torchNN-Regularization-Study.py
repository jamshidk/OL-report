"""
Regularization study: fixed Adam (from AdamAblation), same data/splits/epoch budget.
Only regularization is varied. Baseline = no added regularization.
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

# ---- Frozen from Adults-torchNN-AdamAblation.py (do not change) ----
EPOCHS = 200
LR = 1e-4
BATCH_SIZE = 128
HIDDEN = (64, 64)
PATIENCE_NONE = 10**9  # no early stopping for baseline / fixed-budget runs
BETAS = (0.9, 0.999)
# Early stopping (Studies 1 & 2): monitor validation loss, patience=15, min improvement=1e-4
EARLY_STOP_PATIENCE = 15
MIN_DELTA = 1e-4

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


def train_mlp(model, X_train, y_train, X_val, y_val, epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE,
              dropout=0, seed=42, weight_decay=0, patience=PATIENCE_NONE, load_best=False,
              label_smoothing=0.0, input_noise_std=0.0):
    """Train with standard Adam (frozen lr, betas). Optional: label_smoothing, input_noise_std (training only).
    Returns model and history with timing, step counts, and stopping_epoch."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = optim.Adam(model.parameters(), lr=lr, betas=BETAS, weight_decay=weight_decay)

    global_step = 0
    t_start = time.perf_counter()
    train_losses, train_f1s, val_losses, val_f1s = [], [], [], []
    best_val_loss = float('inf')
    best_state = None
    patience_left = patience if patience is not None else None
    cum_time_epochs = []
    cum_steps_epochs = []
    stopping_epoch = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for X_batch, y_batch in train_loader:
            if input_noise_std > 0:
                X_batch = X_batch + torch.randn_like(X_batch, device=X_batch.device) * input_noise_std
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
        val_f1s.append(val_f1)
        cum_time_epochs.append(time.perf_counter() - t_start)
        cum_steps_epochs.append(global_step)
        print(f"Epoch {epoch}/{epochs}, Val Loss: {val_loss:.4f}, Val F1: {val_f1:.4f}")

        if val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if patience is not None:
                patience_left = patience
        else:
            if patience is not None:
                patience_left -= 1
                if patience_left == 0:
                    stopping_epoch = epoch
                    print(f"Early stopping at epoch {epoch}")
                    break
    if stopping_epoch is None:
        stopping_epoch = epoch  # ran full budget

    if load_best and best_state is not None:
        model.load_state_dict(best_state)

    history = {
        'train_losses': train_losses, 'val_losses': val_losses,
        'train_f1s': train_f1s, 'val_f1s': val_f1s,
        'cum_time_epochs': cum_time_epochs, 'cum_steps_epochs': cum_steps_epochs,
        'wall_clock_time': cum_time_epochs[-1] if cum_time_epochs else 0,
        'grad_evals': cum_steps_epochs[-1] if cum_steps_epochs else 0,
        'stopping_epoch': stopping_epoch,
    }
    return model, history


def eval_model(model, X, y, batch_size=BATCH_SIZE):
    """Return loss, accuracy, macro-F1 on dataset (X, y)."""
    model.eval()
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    all_preds, all_targets = [], []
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


def run_one_config(config_name, dropout=0, weight_decay=0, seed=42, patience=PATIENCE_NONE,
                   load_best=False, label_smoothing=0.0, input_noise_std=0.0, evaluate_test=False):
    """Run one configuration. Selection uses validation only. If evaluate_test=True, run test set once at the end."""
    input_size = X_train_t.shape[1]
    output_size = int(y_train_t.unique().numel())
    model = MLP(input_size=input_size, hidden_size=HIDDEN, output_size=output_size, dropout=dropout)
    model, history = train_mlp(
        model, X_train_t, y_train_t, X_val_t, y_val_t,
        epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE, dropout=dropout, seed=seed,
        weight_decay=weight_decay, patience=patience, load_best=load_best,
        label_smoothing=label_smoothing, input_noise_std=input_noise_std
    )
    best_val_loss = min(history['val_losses'])
    val_loss_at_budget = history['val_losses'][-1]
    train_loss_at_budget = history['train_losses'][-1]
    val_f1_at_budget = history['val_f1s'][-1]
    train_f1_at_budget = history['train_f1s'][-1]
    gen_gap_loss = val_loss_at_budget - train_loss_at_budget
    gen_gap_f1 = train_f1_at_budget - val_f1_at_budget
    wall_clock_time = history['wall_clock_time']
    grad_evals = history['grad_evals']
    stopping_epoch = history.get('stopping_epoch')
    if evaluate_test:
        test_loss, test_acc, test_f1 = eval_model(model, X_test_t, y_test_t)
    else:
        test_loss, test_acc, test_f1 = None, None, None
    return {
        'config': config_name,
        'best_val_loss': best_val_loss,
        'val_loss_at_budget': val_loss_at_budget,
        'train_loss_at_budget': train_loss_at_budget,
        'val_macro_f1': val_f1_at_budget,
        'train_macro_f1': train_f1_at_budget,
        'gen_gap_loss': gen_gap_loss,
        'gen_gap_f1': gen_gap_f1,
        'test_loss': test_loss,
        'test_acc': test_acc,
        'test_macro_f1': test_f1,
        'wall_clock_time': wall_clock_time,
        'grad_evals': grad_evals,
        'stopping_epoch': stopping_epoch,
        'history': history,
    }


# ---- Helper: append row to results (optional run_params for re-run; chosen_* for study notes) ----
def append_result(rows, row_dict, stopping_epoch=None, chosen_weight_decay=None, chosen_dropout=None,
                  dropout_placement=None, chosen_label_smoothing=None, chosen_input_noise_std=None, run_params=None):
    r = {
        'config': row_dict['config'],
        'best_val_loss': row_dict['best_val_loss'],
        'val_loss_at_budget': row_dict['val_loss_at_budget'],
        'train_loss_at_budget': row_dict['train_loss_at_budget'],
        'val_macro_f1': row_dict['val_macro_f1'],
        'train_macro_f1': row_dict['train_macro_f1'],
        'gen_gap_loss': row_dict['gen_gap_loss'],
        'gen_gap_f1': row_dict['gen_gap_f1'],
        'test_loss': row_dict['test_loss'],
        'test_acc': row_dict['test_acc'],
        'test_macro_f1': row_dict['test_macro_f1'],
        'wall_clock_time': row_dict['wall_clock_time'],
        'grad_evals': row_dict['grad_evals'],
    }
    if stopping_epoch is not None:
        r['stopping_epoch'] = stopping_epoch
    if chosen_weight_decay is not None:
        r['chosen_weight_decay'] = chosen_weight_decay
    if chosen_dropout is not None:
        r['chosen_dropout'] = chosen_dropout
    if dropout_placement is not None:
        r['dropout_placement'] = dropout_placement
    if chosen_label_smoothing is not None:
        r['chosen_label_smoothing'] = chosen_label_smoothing
    if chosen_input_noise_std is not None:
        r['chosen_input_noise_std'] = chosen_input_noise_std
    if run_params is not None:
        r.update(run_params)
    rows.append(r)


input_size = X_train_t.shape[1]
output_size = int(y_train_t.unique().numel())
results_rows = []

# ---------- Baseline: Adam, no added regularization (no early stopping) ----------
print("\n--- Baseline: Adam, no added regularization (full budget, no early stop) ---")
row_baseline = run_one_config("Baseline (no reg)", dropout=0, weight_decay=0, seed=42,
                              patience=PATIENCE_NONE, load_best=False, evaluate_test=False)
append_result(results_rows, row_baseline, stopping_epoch=row_baseline.get('stopping_epoch'),
              run_params={'weight_decay': 0, 'dropout': 0, 'label_smoothing': 0.0, 'input_noise_std': 0.0,
                          'patience': PATIENCE_NONE, 'load_best': False})
history_baseline = row_baseline['history']

# ---------- Study 1: L2 weight decay (coupled with Adam). Early stopping: patience=15, min_delta=1e-4 ----------
# Stopping rule: monitor validation loss; stop when no improvement >= 1e-4 for 15 consecutive epochs.
# Justification: reduces overfitting and saves compute; 1e-4 is a modest improvement threshold.
print("\n--- Study 1: L2 weight decay grid (early stopping patience=15, min_delta=1e-4) ---")
L2_GRID = [0.0, 1e-5, 1e-4, 1e-3]
l2_runs = []
for wd in L2_GRID:
    r = run_one_config(f"L2 wd={wd}", dropout=0, weight_decay=wd, seed=42,
                      patience=EARLY_STOP_PATIENCE, load_best=True, evaluate_test=False)
    l2_runs.append((wd, r))
    print(f"  weight_decay={wd} -> best_val_loss={r['best_val_loss']:.4f}, stopping_epoch={r['stopping_epoch']}")
best_l2 = min(l2_runs, key=lambda x: x[1]['best_val_loss'])
chosen_wd, row_l2 = best_l2[0], best_l2[1]
append_result(results_rows, row_l2, stopping_epoch=row_l2['stopping_epoch'], chosen_weight_decay=chosen_wd,
              run_params={'weight_decay': chosen_wd, 'dropout': 0, 'label_smoothing': 0.0, 'input_noise_std': 0.0,
                          'patience': EARLY_STOP_PATIENCE, 'load_best': True})
print(f"  -> Chosen weight decay: {chosen_wd} (best val loss {row_l2['best_val_loss']:.4f})")

# ---------- Study 2: Early stopping vs no-early-stopping baseline ----------
print("\n--- Study 2: Early stopping (patience=15, min_delta=1e-4) vs baseline ---")
row_early = run_one_config("Early stopping (patience=15)", dropout=0, weight_decay=0, seed=42,
                          patience=EARLY_STOP_PATIENCE, load_best=True, evaluate_test=False)
append_result(results_rows, row_early, stopping_epoch=row_early['stopping_epoch'],
              run_params={'weight_decay': 0, 'dropout': 0, 'label_smoothing': 0.0, 'input_noise_std': 0.0,
                          'patience': EARLY_STOP_PATIENCE, 'load_best': True})
print(f"  Stopping epoch: {row_early['stopping_epoch']}, best_val_loss: {row_early['best_val_loss']:.4f}, val_macro_f1: {row_early['val_macro_f1']:.4f}")

# ---------- Study 3: Dropout after ReLU in each hidden layer ----------
print("\n--- Study 3: Dropout grid (after ReLU in each hidden layer) ---")
DROPOUT_GRID = [0.1, 0.2, 0.3]
dropout_runs = []
for p in DROPOUT_GRID:
    r = run_one_config(f"Dropout p={p}", dropout=p, weight_decay=0, seed=42,
                      patience=PATIENCE_NONE, load_best=False, evaluate_test=False)
    dropout_runs.append((p, r))
    print(f"  dropout={p} -> best_val_loss={r['best_val_loss']:.4f}, val_macro_f1={r['val_macro_f1']:.4f}")
best_dropout = min(dropout_runs, key=lambda x: x[1]['best_val_loss'])
chosen_dropout, row_dropout = best_dropout[0], best_dropout[1]
append_result(results_rows, row_dropout,
              stopping_epoch=row_dropout.get('stopping_epoch'),
              chosen_dropout=chosen_dropout,
              dropout_placement="after ReLU in each hidden layer",
              run_params={'weight_decay': 0, 'dropout': chosen_dropout, 'label_smoothing': 0.0, 'input_noise_std': 0.0,
                          'patience': PATIENCE_NONE, 'load_best': False})
print(f"  -> Chosen dropout: {chosen_dropout} (best val loss {row_dropout['best_val_loss']:.4f})")

# ---------- Study 4a: Label smoothing (CrossEntropyLoss label_smoothing) ----------
print("\n--- Study 4a: Label smoothing grid ---")
LABEL_SMOOTHING_GRID = [0.0, 0.05, 0.1]
ls_runs = []
for ls in LABEL_SMOOTHING_GRID:
    r = run_one_config(f"Label smoothing={ls}", dropout=0, weight_decay=0, seed=42,
                      patience=PATIENCE_NONE, load_best=False, label_smoothing=ls, evaluate_test=False)
    ls_runs.append((ls, r))
    print(f"  label_smoothing={ls} -> best_val_loss={r['best_val_loss']:.4f}, val_macro_f1={r['val_macro_f1']:.4f}")
best_ls = min(ls_runs, key=lambda x: x[1]['best_val_loss'])
chosen_ls, row_ls = best_ls[0], best_ls[1]
append_result(results_rows, row_ls, stopping_epoch=row_ls.get('stopping_epoch'), chosen_label_smoothing=chosen_ls,
              run_params={'weight_decay': 0, 'dropout': 0, 'label_smoothing': chosen_ls, 'input_noise_std': 0.0,
                          'patience': PATIENCE_NONE, 'load_best': False})
print(f"  -> Chosen label_smoothing: {chosen_ls}")

# ---------- Study 4b: Input noise (Gaussian, training only) ----------
print("\n--- Study 4b: Input noise (Gaussian std, training only) ---")
INPUT_NOISE_STD_GRID = [0.01, 0.02]
noise_runs = []
for std in INPUT_NOISE_STD_GRID:
    r = run_one_config(f"Input noise std={std}", dropout=0, weight_decay=0, seed=42,
                      patience=PATIENCE_NONE, load_best=False, input_noise_std=std, evaluate_test=False)
    noise_runs.append((std, r))
    print(f"  input_noise_std={std} -> best_val_loss={r['best_val_loss']:.4f}, val_macro_f1={r['val_macro_f1']:.4f}")
best_noise = min(noise_runs, key=lambda x: x[1]['best_val_loss'])
chosen_noise, row_noise = best_noise[0], best_noise[1]
append_result(results_rows, row_noise, stopping_epoch=row_noise.get('stopping_epoch'), chosen_input_noise_std=chosen_noise,
              run_params={'weight_decay': 0, 'dropout': 0, 'label_smoothing': 0.0, 'input_noise_std': chosen_noise,
                          'patience': PATIENCE_NONE, 'load_best': False})
print(f"  -> Chosen input_noise_std: {chosen_noise}")

# ---------- Combined configurations (best singles combined) ----------
print("\n--- Combined: L2 + Dropout + Early stopping ---")
row_l2_dropout = run_one_config("L2 + Dropout + Early stop", weight_decay=chosen_wd, dropout=chosen_dropout, seed=42,
                                patience=EARLY_STOP_PATIENCE, load_best=True, evaluate_test=False)
append_result(results_rows, row_l2_dropout, stopping_epoch=row_l2_dropout['stopping_epoch'],
              chosen_weight_decay=chosen_wd, chosen_dropout=chosen_dropout,
              dropout_placement="after ReLU in each hidden layer",
              run_params={'weight_decay': chosen_wd, 'dropout': chosen_dropout, 'label_smoothing': 0.0, 'input_noise_std': 0.0,
                          'patience': EARLY_STOP_PATIENCE, 'load_best': True})
print(f"  best_val_loss={row_l2_dropout['best_val_loss']:.4f}, stopping_epoch={row_l2_dropout['stopping_epoch']}")

print("\n--- Combined: L2 + Label smoothing ---")
row_l2_ls = run_one_config("L2 + Label smoothing", weight_decay=chosen_wd, label_smoothing=chosen_ls, seed=42,
                           patience=PATIENCE_NONE, load_best=False, evaluate_test=False)
append_result(results_rows, row_l2_ls, stopping_epoch=row_l2_ls.get('stopping_epoch'),
              chosen_weight_decay=chosen_wd, chosen_label_smoothing=chosen_ls,
              run_params={'weight_decay': chosen_wd, 'dropout': 0, 'label_smoothing': chosen_ls, 'input_noise_std': 0.0,
                          'patience': PATIENCE_NONE, 'load_best': False})
print(f"  best_val_loss={row_l2_ls['best_val_loss']:.4f}, val_macro_f1={row_l2_ls['val_macro_f1']:.4f}")

print("\n--- Combined: L2 + Input noise ---")
row_l2_noise = run_one_config("L2 + Input noise", weight_decay=chosen_wd, input_noise_std=chosen_noise, seed=42,
                              patience=PATIENCE_NONE, load_best=False, evaluate_test=False)
append_result(results_rows, row_l2_noise, stopping_epoch=row_l2_noise.get('stopping_epoch'),
              chosen_weight_decay=chosen_wd, chosen_input_noise_std=chosen_noise,
              run_params={'weight_decay': chosen_wd, 'dropout': 0, 'label_smoothing': 0.0, 'input_noise_std': chosen_noise,
                          'patience': PATIENCE_NONE, 'load_best': False})
print(f"  best_val_loss={row_l2_noise['best_val_loss']:.4f}, val_macro_f1={row_l2_noise['val_macro_f1']:.4f}")

print("\n--- Combined: Dropout + Early stopping ---")
row_dropout_early = run_one_config("Dropout + Early stop", dropout=chosen_dropout, weight_decay=0, seed=42,
                                   patience=EARLY_STOP_PATIENCE, load_best=True, evaluate_test=False)
append_result(results_rows, row_dropout_early, stopping_epoch=row_dropout_early['stopping_epoch'],
              chosen_dropout=chosen_dropout, dropout_placement="after ReLU in each hidden layer",
              run_params={'weight_decay': 0, 'dropout': chosen_dropout, 'label_smoothing': 0.0, 'input_noise_std': 0.0,
                          'patience': EARLY_STOP_PATIENCE, 'load_best': True})
print(f"  best_val_loss={row_dropout_early['best_val_loss']:.4f}, stopping_epoch={row_dropout_early['stopping_epoch']}")

print("\n--- Combined: Label smoothing + Early stopping ---")
row_ls_early = run_one_config("Label smoothing + Early stop", label_smoothing=chosen_ls, weight_decay=0, seed=42,
                               patience=EARLY_STOP_PATIENCE, load_best=True, evaluate_test=False)
append_result(results_rows, row_ls_early, stopping_epoch=row_ls_early['stopping_epoch'],
              chosen_label_smoothing=chosen_ls,
              run_params={'weight_decay': 0, 'dropout': 0, 'label_smoothing': chosen_ls, 'input_noise_std': 0.0,
                          'patience': EARLY_STOP_PATIENCE, 'load_best': True})
print(f"  best_val_loss={row_ls_early['best_val_loss']:.4f}, stopping_epoch={row_ls_early['stopping_epoch']}")

print("\n--- Combined: Input noise + Early stopping ---")
row_noise_early = run_one_config("Input noise + Early stop", input_noise_std=chosen_noise, weight_decay=0, seed=42,
                                 patience=EARLY_STOP_PATIENCE, load_best=True, evaluate_test=False)
append_result(results_rows, row_noise_early, stopping_epoch=row_noise_early['stopping_epoch'],
              chosen_input_noise_std=chosen_noise,
              run_params={'weight_decay': 0, 'dropout': 0, 'label_smoothing': 0.0, 'input_noise_std': chosen_noise,
                          'patience': EARLY_STOP_PATIENCE, 'load_best': True})
print(f"  best_val_loss={row_noise_early['best_val_loss']:.4f}, stopping_epoch={row_noise_early['stopping_epoch']}")

# ---------- Best single + one more (add one regularizer to the best single-technique config) ----------
single_rows = [
    (row_baseline, "Baseline", 0, 0, 0.0, 0.0, False),
    (row_l2, "L2", chosen_wd, 0, 0.0, 0.0, True),
    (row_early, "Early stop", 0, 0, 0.0, 0.0, True),
    (row_dropout, "Dropout", 0, chosen_dropout, 0.0, 0.0, False),
    (row_ls, "Label smooth", 0, 0, chosen_ls, 0.0, False),
    (row_noise, "Input noise", 0, 0, 0.0, chosen_noise, False),
]
best_single = min(single_rows, key=lambda x: x[0]['best_val_loss'])
best_row, best_name, best_wd, best_dropout, best_ls_val, best_noise_val, best_has_early = best_single
print(f"\n--- Best single (by val loss): {best_name} (best_val_loss={best_row['best_val_loss']:.4f}) ---")
# Add one more: if best doesn't use early stopping, add early stop; else add L2 or dropout
if not best_has_early:
    row_best_plus = run_one_config(f"Best single ({best_name}) + Early stop",
                                   weight_decay=best_wd, dropout=best_dropout, label_smoothing=best_ls_val,
                                   input_noise_std=best_noise_val, seed=42,
                                   patience=EARLY_STOP_PATIENCE, load_best=True, evaluate_test=False)
    combo_name = f"Best ({best_name}) + Early stop"
    append_result(results_rows, row_best_plus, stopping_epoch=row_best_plus['stopping_epoch'],
                  run_params={'weight_decay': best_wd, 'dropout': best_dropout, 'label_smoothing': best_ls_val,
                              'input_noise_std': best_noise_val, 'patience': EARLY_STOP_PATIENCE, 'load_best': True})
else:
    # Best already has early stop; add dropout if no dropout, else add L2
    if best_dropout == 0 and best_ls_val == 0.0 and best_noise_val == 0.0:
        row_best_plus = run_one_config(f"Best single ({best_name}) + Dropout",
                                       weight_decay=best_wd, dropout=chosen_dropout, seed=42,
                                       patience=EARLY_STOP_PATIENCE, load_best=True, evaluate_test=False)
        combo_name = f"Best ({best_name}) + Dropout"
        append_result(results_rows, row_best_plus, stopping_epoch=row_best_plus['stopping_epoch'],
                     chosen_dropout=chosen_dropout, dropout_placement="after ReLU in each hidden layer",
                     run_params={'weight_decay': best_wd, 'dropout': chosen_dropout, 'label_smoothing': 0.0,
                                 'input_noise_std': 0.0, 'patience': EARLY_STOP_PATIENCE, 'load_best': True})
    else:
        row_best_plus = run_one_config(f"Best single ({best_name}) + L2",
                                       weight_decay=chosen_wd, dropout=best_dropout, label_smoothing=best_ls_val,
                                       input_noise_std=best_noise_val, seed=42,
                                       patience=EARLY_STOP_PATIENCE, load_best=True, evaluate_test=False)
        combo_name = f"Best ({best_name}) + L2"
        append_result(results_rows, row_best_plus, stopping_epoch=row_best_plus['stopping_epoch'],
                     chosen_weight_decay=chosen_wd,
                     run_params={'weight_decay': chosen_wd, 'dropout': best_dropout, 'label_smoothing': best_ls_val,
                                 'input_noise_std': best_noise_val, 'patience': EARLY_STOP_PATIENCE, 'load_best': True})
print(f"  {combo_name} -> best_val_loss={row_best_plus['best_val_loss']:.4f}, val_macro_f1={row_best_plus['val_macro_f1']:.4f}")

# ---- Full results table and CSV (validation only; no test in sweeps) ----
df_results = pd.DataFrame(results_rows)
out_path = "adults_reg_study_results.csv"
df_results.to_csv(out_path, index=False)
print(f"\nFull results saved to {out_path} ({len(df_results)} rows)")

# ---- Selection by validation only ----
N_SINGLE = 6  # baseline, L2 best, early stop, dropout best, label smooth best, input noise best
df_single = df_results.iloc[:N_SINGLE]
df_combined = df_results.iloc[N_SINGLE:]
best_single_idx = df_single["best_val_loss"].idxmin()
best_combo_idx = df_combined["best_val_loss"].idxmin()

# ---- Run test set once on: baseline, best single, best combination ----
RUN_PARAM_KEYS = ['weight_decay', 'dropout', 'label_smoothing', 'input_noise_std', 'patience', 'load_best']
final_indices = [0, best_single_idx, best_combo_idx]
final_config_names = [
    "Baseline",
    "Best single regularizer (" + str(df_results.loc[best_single_idx, "config"]) + ")",
    "Best combination (" + str(df_results.loc[best_combo_idx, "config"]) + ")",
]
print("\n--- Final evaluation: test set run once on baseline, best single, best combination ---")
final_rows = []
for idx, name in zip(final_indices, final_config_names):
    params = {k: results_rows[idx][k] for k in RUN_PARAM_KEYS if k in results_rows[idx]}
    row = run_one_config(name, seed=42, evaluate_test=True, **params)
    final_rows.append(row)
    print(f"  {name[:50]}... -> test_loss={row['test_loss']:.4f}, test_macro_f1={row['test_macro_f1']:.4f}")

# ---- Report table (from final three runs with test metrics) ----
df_report = pd.DataFrame([{
    'config': r['config'],
    'best_val_loss': r['best_val_loss'],
    'val_loss_at_budget': r['val_loss_at_budget'],
    'train_loss_at_budget': r['train_loss_at_budget'],
    'val_macro_f1': r['val_macro_f1'],
    'train_macro_f1': r['train_macro_f1'],
    'gen_gap_loss': r['gen_gap_loss'],
    'gen_gap_f1': r['gen_gap_f1'],
    'test_loss': r['test_loss'],
    'test_acc': r['test_acc'],
    'test_macro_f1': r['test_macro_f1'],
    'wall_clock_time': r['wall_clock_time'],
    'grad_evals': r['grad_evals'],
    'stopping_epoch': r.get('stopping_epoch'),
} for r in final_rows])
print("\n" + "=" * 60)
print("Report table (baseline | best single | best combination) — test run once at end")
print("=" * 60)
print(df_report.to_string())
df_report.to_csv("adults_reg_report.csv", index=False)
print(f"\nReport table saved to adults_reg_report.csv")

# Stopping rule justification (printed once)
print("\n--- Early stopping rule (Studies 1 & 2) ---")
print("Monitor validation loss; stop when no improvement of at least 1e-4 for 15 consecutive epochs.")
print("Justification: Reduces overfitting and saves compute; 1e-4 is a modest improvement threshold.")

# ---- Main figure: final comparison (test metrics, 3 configs only) ----
methods = ["Baseline", "Best single", "Best combination"]
test_f1 = [r['test_macro_f1'] for r in final_rows]
test_acc = [r['test_acc'] for r in final_rows]
test_loss = [r['test_loss'] for r in final_rows]
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
x = np.arange(3)
w = 0.35
axes[0].bar(x - w/2, test_f1, w, label="Test Macro-F1", color="steelblue")
axes[0].bar(x + w/2, test_acc, w, label="Test accuracy", color="coral", alpha=0.8)
axes[0].set_ylabel("Score")
axes[0].set_title("Test Macro-F1 and accuracy")
axes[0].set_xticks(x)
axes[0].set_xticklabels(methods, rotation=45, ha="right")
axes[0].legend()
axes[0].grid(True, axis="y", alpha=0.3)
axes[1].bar(methods, test_loss, color="seagreen", alpha=0.8)
axes[1].set_ylabel("Test loss")
axes[1].set_title("Test cross-entropy loss")
axes[1].tick_params(axis="x", rotation=45)
plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha="right")
axes[1].grid(True, axis="y", alpha=0.3)
fig.suptitle("Final comparison (test set run once at end, Adult)", fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("adults_reg_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# ---- Plots for baseline run ----
plt.figure(figsize=(8, 5))
plt.plot(history_baseline['train_losses'], label="Train Loss")
plt.plot(history_baseline['val_losses'], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("Baseline (no reg): Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.savefig("train_val_loss.png")
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(history_baseline['train_f1s'], label="Train Macro-F1")
plt.plot(history_baseline['val_f1s'], label="Validation Macro-F1")
plt.xlabel("Epoch")
plt.ylabel("Macro-F1")
plt.title("Baseline (no reg): Train vs Validation Macro-F1")
plt.legend()
plt.grid(True)
plt.savefig("train_val_macro_f1.png")
plt.show()
