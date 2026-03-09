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
from copy import deepcopy



VAL_LOSS_THRESHOLD = 0.36
EPOCHS = 200
LR = 1e-3
WD = 1e-4
BATCH_SIZE = 128
HIDDEN = (64, 64)
PATIENCE_COMPARE = 10**9  # no early stopping for comparison runs

df=pd.read_csv("adult.csv")
y=df["class"]
X=df.drop(columns=["class"], errors="ignore")

X=pd.get_dummies(X,drop_first=False, dtype=float)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

scaler = StandardScaler(with_mean=False)  # important for sparse-ish one-hot
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

X_train_t = torch.tensor(X_train_s.to_numpy() if hasattr(X_train_s, "to_numpy") else X_train_s, dtype=torch.float32)
X_val_t   = torch.tensor(X_val_s.to_numpy()   if hasattr(X_val_s, "to_numpy")   else X_val_s, dtype=torch.float32)
X_test_t  = torch.tensor(X_test_s.to_numpy()  if hasattr(X_test_s, "to_numpy")  else X_test_s, dtype=torch.float32)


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
        prev=input_size
        for h in hidden_size:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev=h
        layers.append(nn.Linear(prev, output_size))
        self.layers=nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class AdamNoBiasCorrection(optim.Optimizer):
    """Adam update without bias correction (do not divide m by 1-β1^t or v by 1-β2^t)."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                if weight_decay != 0:
                    g = g.add(p, alpha=weight_decay)
                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)
                state['step'] += 1
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                exp_avg.mul_(beta1).add_(g, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                # No bias correction: use exp_avg and exp_avg_sq directly (do not divide by 1-β^t)
                denom = exp_avg_sq.sqrt().add_(eps)
                p.addcdiv_(exp_avg, denom, value=-lr)
        return loss



def train_mlp(model, X_train, y_train, X_val, y_val, epochs=200, hidden_size=(32,32,32,32), lr=1e-3, batch_size=128, dropout=0, seed=42, optimizer_fn=None, weight_decay=1e-4, patience=20, load_best=True):
    torch.manual_seed(seed)
    np.random.seed(seed)

    
    
    input_dim=X_train.shape[1]
    output_dim=int(torch.unique(y_train).numel())
    
    train_loader=DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader=DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    criterion=nn.CrossEntropyLoss()
    

    if optimizer_fn is None:
        optimizer_fn=lambda parameters: optim.Adam(parameters, lr=lr, weight_decay=weight_decay)

    optimizer=optimizer_fn(model.parameters())

    global_step=0
    t_start=time.perf_counter()
    step_to_threshold=None
    time_to_threshold=None
    
    train_losses=[]
    train_f1s=[]
    train_accs=[]
    val_losses=[]
    val_f1s=[]
    val_accs=[]
    cum_time_epochs=[]
    cum_steps_epochs=[]
    best_val_loss=float('inf')
    best_state=None
    patience_left=patience if patience is not None else None

    for epoch in range(1,epochs+1):
        model.train()
        running_loss=0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits=model(X_batch)
            loss=criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            global_step+=1
            running_loss+=loss.item()*X_batch.size(0)

        train_loss=running_loss/len(train_loader.dataset)
        train_losses.append(train_loss)


        model.eval()

# ---- compute TRAIN metrics ----
        train_preds = []
        train_targets = []
        with torch.no_grad():
            for X_batch, y_batch in train_loader:
                logits=model(X_batch)
                preds=torch.argmax(logits, dim=1)
                train_preds.append(preds.cpu().numpy())
                train_targets.append(y_batch.cpu().numpy())

        train_true = np.concatenate(train_targets)
        train_pred = np.concatenate(train_preds)

        train_acc = accuracy_score(train_true, train_pred)
        train_f1 = f1_score(train_true, train_pred, average="macro", zero_division=0)

        train_accs.append(train_acc)
        train_f1s.append(train_f1)

        running_val_loss=0.0
        
        all_preds=[]
        all_targets=[]
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                logits=model(X_batch)
                loss=criterion(logits, y_batch)
                running_val_loss+=loss.item()*X_batch.size(0)
                preds=torch.argmax(logits, dim=1)
                all_preds.append(preds.cpu().numpy())
                all_targets.append(y_batch.cpu().numpy())

        val_loss=running_val_loss/len(val_loader.dataset)
        val_losses.append(val_loss)
        
        if step_to_threshold is None and val_loss < VAL_LOSS_THRESHOLD:
            step_to_threshold=global_step
            time_to_threshold=time.perf_counter()-t_start
            
        y_true=np.concatenate(all_targets)
        y_pred=np.concatenate(all_preds)
        val_acc=accuracy_score(y_true, y_pred)
        val_f1=f1_score(y_true, y_pred, average='macro', zero_division=0)
        val_f1s.append(val_f1)
        val_accs.append(val_acc)
        cum_time_epochs.append(time.perf_counter() - t_start)
        cum_steps_epochs.append(global_step)
        print(f"Epoch {epoch}/{epochs}, Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc:.4f}, Validation F1 Score: {val_f1:.4f}")

        if val_loss < best_val_loss-1e-4:
            best_val_loss=val_loss
            best_state={k: v.cpu().clone() for k, v in model.state_dict().items()}
            if patience is not None:
                patience_left=patience
        else:
            if patience is not None:
                patience_left-=1
                if patience_left==0:
                    print(f"Early stopping triggered at epoch {epoch+1}")
                    break

    if load_best and best_state is not None:
        model.load_state_dict(best_state)

    history={
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'train_f1s': train_f1s,
        'val_f1s': val_f1s,
        'val_accs': val_accs,
        'step_to_threshold': step_to_threshold,
        'time_to_threshold': time_to_threshold,
        'cum_time_epochs': cum_time_epochs,
        'cum_steps_epochs': cum_steps_epochs,
    }
    return model, history

def eval_model(model, X, y, batch_size=128):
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

def run_one(optimizer_name, optimizer_fn, seed, X_train_t, y_train_t, X_val_t, y_val_t,
            input_size, output_size, epochs=EPOCHS, lr=LR, weight_decay=WD, batch_size=BATCH_SIZE,
            patience=PATIENCE_COMPARE, load_best=False, X_test_t=None, y_test_t=None):
    model = MLP(input_size=input_size, hidden_size=HIDDEN, output_size=output_size, dropout=0)
    model, history = train_mlp(
        model, X_train_t, y_train_t, X_val_t, y_val_t,
        epochs=epochs, lr=lr, batch_size=batch_size, dropout=0, seed=seed,
        optimizer_fn=optimizer_fn, weight_decay=weight_decay, patience=patience, load_best=load_best
    )
    best_val_loss = min(history['val_losses'])
    val_loss_at_budget = history['val_losses'][-1]
    train_loss_at_budget = history['train_losses'][-1]
    gen_gap_loss = val_loss_at_budget - train_loss_at_budget
    steps_to_l = history['step_to_threshold']
    time_to_l = history['time_to_threshold']
    val_f1_at_budget = history['val_f1s'][-1]
    train_f1_at_budget = history['train_f1s'][-1]
    gen_gap_f1 = train_f1_at_budget - val_f1_at_budget
    # Grad evals = optimizer steps; func evals = loss (forward) evals; one per step in this setup
    grad_evals = history['cum_steps_epochs'][-1] if history['cum_steps_epochs'] else 0
    func_evals = grad_evals
    test_loss, test_acc, test_f1 = None, None, None
    if X_test_t is not None and y_test_t is not None:
        test_loss, test_acc, test_f1 = eval_model(model, X_test_t, y_test_t, batch_size=batch_size)
    return {
        'optimizer': optimizer_name,
        'seed': seed,
        'best_val_loss': best_val_loss,
        'val_loss_at_budget': val_loss_at_budget,
        'train_loss_at_budget': train_loss_at_budget,
        'gen_gap_loss': gen_gap_loss,
        'steps_to_l': steps_to_l,
        'time_to_l': time_to_l,
        'val_f1_at_budget': val_f1_at_budget,
        'train_f1_at_budget': train_f1_at_budget,
        'gen_gap_f1': gen_gap_f1,
        'test_loss': test_loss,
        'test_acc': test_acc,
        'test_f1': test_f1,
        'grad_evals': grad_evals,
        'func_evals': func_evals,
        'train_losses': history['train_losses'],
        'val_losses': history['val_losses'],
        'cum_time_epochs': history['cum_time_epochs'],
        'cum_steps_epochs': history['cum_steps_epochs'],
    }
def _make_optimizers(lr=LR, wd=WD):
    return {
        'SGD (no momentum)': lambda params: optim.SGD(params, lr=lr, momentum=0.0, nesterov=False, weight_decay=wd),
        'SGD + Momentum': lambda params: optim.SGD(params, lr=lr, momentum=0.9, nesterov=False, weight_decay=wd),
        'SGD + Nesterov': lambda params: optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=wd),
        'Adam (baseline)': lambda params: optim.Adam(params, lr=lr, betas=(0.9, 0.999), weight_decay=wd),
        'Adam (no bias correction)': lambda params: AdamNoBiasCorrection(params, lr=lr, betas=(0.9, 0.999), weight_decay=wd),
        'Adam β1=0': lambda params: optim.Adam(params, lr=lr, betas=(0.0, 0.999), weight_decay=wd),
        'AdamW': lambda params: optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=wd),
    }

OPTIMIZERS = _make_optimizers()

input_size = X_train_t.shape[1]
output_size = int(y_train_t.unique().numel())
SEEDS = list(range(10))

# ---- Part 1: Run all optimizers over all seeds (load_best=False for fair at-budget metrics) ----
rows = []
for seed in SEEDS:
    for name, opt_fn in OPTIMIZERS.items():
        row = run_one(name, opt_fn, seed, X_train_t, y_train_t, X_val_t, y_val_t,
                      input_size, output_size,
                      epochs=EPOCHS, patience=PATIENCE_COMPARE, load_best=False)
        rows.append(row)
        print(f"Seed {seed} | {name} | val_loss_at_budget={row['val_loss_at_budget']:.4f}")

df_results = pd.DataFrame(rows)

# ---- Aggregate by optimizer: median and IQR ----
def median_iqr(s):
    s = [x for x in s if x is not None and (not isinstance(x, float) or not np.isnan(x))]
    if len(s) == 0:
        return np.nan, np.nan
    q1, med, q3 = np.percentile(s, [25, 50, 75])
    return med, q3 - q1

agg = df_results.groupby('optimizer').agg(
    best_val_loss=('best_val_loss', list),
    val_loss_at_budget=('val_loss_at_budget', list),
    steps_to_l=('steps_to_l', list),
    time_to_l=('time_to_l', list),
    gen_gap_loss=('gen_gap_loss', list),
    grad_evals=('grad_evals', list),
    func_evals=('func_evals', list),
)
n_batches_per_epoch = (len(X_train_t) + BATCH_SIZE - 1) // BATCH_SIZE
budget_grad_evals = EPOCHS * n_batches_per_epoch
budget_func_evals = budget_grad_evals
summary_rows = []
for opt in agg.index:
    r = agg.loc[opt]
    best_med, best_iqr = median_iqr(r['best_val_loss'])
    val_med, val_iqr = median_iqr(r['val_loss_at_budget'])
    steps_med, steps_iqr = median_iqr(r['steps_to_l'])
    time_med, time_iqr = median_iqr(r['time_to_l'])
    gap_med, gap_iqr = median_iqr(r['gen_gap_loss'])
    summary_rows.append({
        'Method': opt,
        'Best Val Loss (median)': best_med, 'Best Val Loss (IQR)': best_iqr,
        'Val Loss at Budget (median)': val_med, 'Val Loss at Budget (IQR)': val_iqr,
        'Steps to ℓ (median)': steps_med, 'Steps to ℓ (IQR)': steps_iqr,
        'Time to ℓ (median)': time_med, 'Time to ℓ (IQR)': time_iqr,
        'Gen Gap at Budget (median)': gap_med, 'Gen Gap at Budget (IQR)': gap_iqr,
        '#Grad Evals': budget_grad_evals,
        '#Func Evals': budget_func_evals,
        'Updates': budget_grad_evals,
    })
df_summary = pd.DataFrame(summary_rows)
print("\n---- Summary table (median / IQR) ----")
print(df_summary.to_string())
df_summary.to_csv("adult_optimizer_summary.csv", index=False)

# ---- Stability plot: median val-loss curve with IQR band per optimizer ----
fig, ax = plt.subplots(figsize=(10, 6))
for opt in OPTIMIZERS.keys():
    sub = df_results[df_results['optimizer'] == opt]
    curves = list(sub['val_losses'].values)
    if len(curves) == 0:
        continue
    max_len = max(len(c) for c in curves)
    padded = np.array([
        np.array(c) if len(c) == max_len else np.pad(np.array(c), (0, max_len - len(c)), constant_values=(c[-1] if c else np.nan))
        for c in curves
    ])
    med = np.median(padded, axis=0)
    q25 = np.percentile(padded, 25, axis=0)
    q75 = np.percentile(padded, 75, axis=0)
    epochs_x = np.arange(1, len(med) + 1)
    ax.plot(epochs_x, med, label=opt, alpha=0.9)
    ax.fill_between(epochs_x, q25, q75, alpha=0.2)
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation loss')
ax.set_title('Validation loss vs epoch (median ± IQR across seeds, Adult)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('adult_stability_val_loss.png', dpi=150, bbox_inches='tight')
plt.show()

# ---- Loss vs compute: median val_loss vs time/updates across seeds with IQR ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Val loss vs compute (median ± IQR across seeds)', fontsize=12)
for opt in OPTIMIZERS.keys():
    sub = df_results[df_results['optimizer'] == opt]
    time_curves = list(sub['cum_time_epochs'].values)
    steps_curves = list(sub['cum_steps_epochs'].values)
    val_curves = list(sub['val_losses'].values)
    if len(val_curves) == 0:
        continue
    max_len = max(len(c) for c in val_curves)
    padded_val = np.array([
        np.array(c) if len(c) == max_len else np.pad(np.array(c), (0, max_len - len(c)), constant_values=(c[-1] if c else np.nan))
        for c in val_curves
    ])
    padded_time = np.array([
        np.array(c) if len(c) == max_len else np.pad(np.array(c), (0, max_len - len(c)), constant_values=(c[-1] if c else np.nan))
        for c in time_curves
    ])
    padded_steps = np.array([
        np.array(c) if len(c) == max_len else np.pad(np.array(c), (0, max_len - len(c)), constant_values=(c[-1] if c else np.nan))
        for c in steps_curves
    ])
    x_time = np.median(padded_time, axis=0)
    x_steps = np.median(padded_steps, axis=0)
    med = np.median(padded_val, axis=0)
    q25 = np.percentile(padded_val, 25, axis=0)
    q75 = np.percentile(padded_val, 75, axis=0)
    ax1.plot(x_time, med, label=opt, alpha=0.9)
    ax1.fill_between(x_time, q25, q75, alpha=0.2)
    ax2.plot(x_steps, med, label=opt, alpha=0.9)
    ax2.fill_between(x_steps, q25, q75, alpha=0.2)
ax1.set_xlabel('Cumulative time (s)')
ax1.set_ylabel('Validation loss')
ax1.set_title('Val loss vs wall-clock time')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax2.set_xlabel('Cumulative gradient updates')
ax2.set_ylabel('Validation loss')
ax2.set_title('Val loss vs gradient evaluations')
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('adult_loss_vs_compute.png', dpi=150, bbox_inches='tight')
plt.show()

# ---- Heatmap A: (alpha, beta1), beta2=0.999 fixed ----
alpha_grid = [1e-4, 3e-4, 1e-3, 3e-3]
beta1_grid = [0.0, 0.5, 0.9]
heatmap_a = np.zeros((len(alpha_grid), len(beta1_grid)))
for i, alpha in enumerate(alpha_grid):
    for j, beta1 in enumerate(beta1_grid):
        opt_fn = lambda params, a=alpha, b1=beta1: optim.Adam(params, lr=a, betas=(b1, 0.999), weight_decay=WD)
        row = run_one("Adam", opt_fn, 42, X_train_t, y_train_t, X_val_t, y_val_t,
                      input_size, output_size, epochs=EPOCHS, patience=PATIENCE_COMPARE, load_best=False, lr=alpha)
        heatmap_a[i, j] = row['val_loss_at_budget']
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(heatmap_a, aspect='auto', cmap='viridis')
ax.set_xticks(np.arange(len(beta1_grid)))
ax.set_xticklabels([str(b) for b in beta1_grid])
ax.set_yticks(np.arange(len(alpha_grid)))
ax.set_yticklabels([f'{a:.0e}' for a in alpha_grid])
ax.set_xlabel('β1')
ax.set_ylabel('α (learning rate)')
ax.set_title('Val loss at budget: (α, β1), β2=0.999')
plt.colorbar(im, ax=ax, label='Val loss at budget')
plt.tight_layout()
plt.savefig('adult_heatmap_alpha_beta1.png', dpi=150, bbox_inches='tight')
plt.show()

# ---- Heatmap B: (alpha, beta2), beta1=0.9 fixed ----
beta2_grid = [0.9, 0.99, 0.999]
heatmap_b = np.zeros((len(alpha_grid), len(beta2_grid)))
for i, alpha in enumerate(alpha_grid):
    for j, beta2 in enumerate(beta2_grid):
        opt_fn = lambda params, a=alpha, b2=beta2: optim.Adam(params, lr=a, betas=(0.9, b2), weight_decay=WD)
        row = run_one("Adam", opt_fn, 42, X_train_t, y_train_t, X_val_t, y_val_t,
                      input_size, output_size, epochs=EPOCHS, patience=PATIENCE_COMPARE, load_best=False, lr=alpha)
        heatmap_b[i, j] = row['val_loss_at_budget']
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(heatmap_b, aspect='auto', cmap='viridis')
ax.set_xticks(np.arange(len(beta2_grid)))
ax.set_xticklabels([str(b) for b in beta2_grid])
ax.set_yticks(np.arange(len(alpha_grid)))
ax.set_yticklabels([f'{a:.0e}' for a in alpha_grid])
ax.set_xlabel('β2')
ax.set_ylabel('α (learning rate)')
ax.set_title('Val loss at budget: (α, β2), β1=0.9')
plt.colorbar(im, ax=ax, label='Val loss at budget')
plt.tight_layout()
plt.savefig('adult_heatmap_alpha_beta2.png', dpi=150, bbox_inches='tight')
plt.show()

# ---- One figure: validation loss vs epoch for all optimizers (seed 0) ----
plt.figure(figsize=(10, 6))
for r in rows:
    if r['seed'] != 0:
        continue
    epochs_x = range(1, len(r['val_losses']) + 1)
    plt.plot(epochs_x, r['val_losses'], label=r['optimizer'], alpha=0.9)
plt.xlabel('Epoch')
plt.ylabel('Validation loss')
plt.title('Validation loss vs epoch (all optimizers, Adult, seed=0)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('adult_all_optimizers_val_loss.png', dpi=150, bbox_inches='tight')
plt.show()

# ---- Part 5: Final test-set evaluation (best method by median val_loss_at_budget) ----
best_method = df_summary.loc[df_summary['Val Loss at Budget (median)'].idxmin(), 'Method']
best_opt_fn = OPTIMIZERS[best_method]
print(f"\nBest method (by median val loss at budget): {best_method}. Running final train and test eval...")
model_final = MLP(input_size=input_size, hidden_size=HIDDEN, output_size=output_size, dropout=0)
model_final, _ = train_mlp(
    model_final, X_train_t, y_train_t, X_val_t, y_val_t,
    epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE, dropout=0, seed=42,
    optimizer_fn=best_opt_fn, weight_decay=WD, patience=PATIENCE_COMPARE, load_best=True
)
test_loss, test_acc, test_f1 = eval_model(model_final, X_test_t, y_test_t, batch_size=BATCH_SIZE)
print(f"Final test set — Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}, Macro-F1: {test_f1:.4f}")
