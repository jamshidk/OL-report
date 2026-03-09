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
    

def train_mlp_sgd(model, X_train, y_train, X_val, y_val, epochs=200, hidden_size=(128,), lr=1e-3, batch_size=128, dropout=0, seed=42, weight_decay=1e-4, patience=20):
    torch.manual_seed(seed)
    np.random.seed(seed)

    
    
    input_dim=X_train.shape[1]
    output_dim=int(torch.unique(y_train).numel())
    
    train_loader=DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader=DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    criterion=nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.0, weight_decay=weight_decay)


    train_losses=[]
    train_f1s=[]
    train_accs=[]
    val_losses=[]
    val_f1s=[]
    val_accs=[]
    best_val_loss=float('inf')
    best_state=None
    patience_left=patience

    for epoch in range(1,epochs+1):
        model.train()
        running_loss=0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits=model(X_batch)
            loss=criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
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

        y_true=np.concatenate(all_targets)
        y_pred=np.concatenate(all_preds)
        val_acc=accuracy_score(y_true, y_pred)
        val_f1=f1_score(y_true, y_pred, average='macro', zero_division=0)
        val_f1s.append(val_f1)
        val_accs.append(val_acc)
        print(f"Epoch {epoch}/{epochs}, Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc:.4f}, Validation F1 Score: {val_f1:.4f}")

        if val_loss < best_val_loss-1e-4:
            best_val_loss=val_loss
            best_state={k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left=patience
        else:
            patience_left-=1
            if patience_left==0:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break

    model.load_state_dict(best_state)

    history={
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'train_f1s': train_f1s,
        'val_f1s': val_f1s,
        'val_accs': val_accs
    }
    return model, history

def freeze_all_but_last_k_layers(model: nn.Module, k: int) -> nn.Module:
    for param in model.parameters():
        param.requires_grad = False
    
    linear_layers = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    
    if k > len(linear_layers):
        raise ValueError(f"Cannot freeze more layers than there are linear layers in the model. Model has {len(linear_layers)} linear layers, but {k} were requested.")

    for linear_layer in linear_layers[-k:]:
        for param in linear_layer.parameters():
            param.requires_grad = True
    return model

def trainable_param_tensors(model: nn.Module) -> list[torch.Tensor]:
    return [p for p in model.parameters() if p.requires_grad]

def theta_dim(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_theta_into_trainable_params(model: nn.Module, theta: torch.Tensor) -> None:
    params = [p for p in model.parameters() if p.requires_grad]
    expected=sum(p.numel() for p in params)
    n_theta=torch.as_tensor(theta).numel()
    if n_theta != expected:
        raise ValueError(f"Theta has {n_theta} elements, but {expected} are needed. Model has {len(params)} trainable parameters.")
    
    theta_t=torch.as_tensor(theta, dtype=params[0].dtype, device=params[0].device)

    idx=0
    with torch.no_grad():
        for param in params:
            num_elements = param.numel()
            chunk = theta_t[idx:idx+num_elements].view_as(param)
            param.data.copy_(chunk)
            idx += num_elements

def make_objective(model, X_val_t, y_val_t, theta_dim, lambda_l2=0.0):
    criterion=nn.CrossEntropyLoss()
    val_loader=DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=128, shuffle=False)

    eval_count={"n":0}

    def objective(theta):
        eval_count["n"]+=1
        load_theta_into_trainable_params(model, theta)
        model.eval()
        running_loss=0.0
        total_n=0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                bs=X_batch.size(0)
                running_loss+=criterion(model(X_batch), y_batch).item()*bs
                total_n +=bs
        val_loss = running_loss/total_n

        if lambda_l2 > 0:
            val_loss += lambda_l2 * float(np.dot(theta, theta))
    
        return val_loss

    objective.eval_count = eval_count
    return objective

def rhc(objective, theta0, budget_evals=2000, step_size=0.01, restart_every=250, seed=42):
    np.random.seed(seed)
    t_start = time.perf_counter()
    n=len(theta0)
    best_theta = theta0.copy()
    best_loss = objective(theta0)
    curve=[best_loss]
    curve_times=[time.perf_counter() - t_start]
    curve_evals=[1]

    theta=theta0.copy()
    current_loss=best_loss
    eval_used = 1

    while eval_used < budget_evals:
        if restart_every >0 and eval_used % restart_every == 0 and eval_used >0:
            theta=best_theta.copy()
            current_loss=best_loss

        noise=np.random.randn(n)
        theta_prime=theta+step_size*noise
        loss_prime=objective(theta_prime)
        eval_used += 1

        if loss_prime < current_loss:
            theta=theta_prime
            current_loss=loss_prime
            if current_loss < best_loss:
                best_theta=theta.copy()
                best_loss=current_loss
        curve.append(best_loss)
        curve_times.append(time.perf_counter() - t_start)
        curve_evals.append(eval_used)
        if eval_used >= budget_evals:
            break
    return best_theta, best_loss, eval_used, curve, curve_times, curve_evals

def sa(objective, theta0, budget_evals=2000, T0=1.0, step_size=0.01, alpha=0.995, seed=42):
    np.random.seed(seed)
    t_start = time.perf_counter()
    n=len(theta0)
    best_theta = theta0.copy()
    best_loss = objective(theta0)
    curve=[best_loss]
    curve_times=[time.perf_counter() - t_start]
    curve_evals=[1]

    theta=theta0.copy()
    current_loss=best_loss
    T=T0
    eval_used = 1

    while eval_used < budget_evals:
        noise=np.random.randn(n)
        theta_prime=theta+step_size*noise

        loss_prime=objective(theta_prime)
        eval_used += 1

        delta= loss_prime - current_loss
        if delta <=0 or np.random.rand() < np.exp(-delta/T):
            theta=theta_prime
            current_loss=loss_prime
            if current_loss < best_loss:
                best_theta=theta.copy()
                best_loss=current_loss
        curve.append(best_loss)
        curve_times.append(time.perf_counter() - t_start)
        curve_evals.append(eval_used)
        T=T*alpha
        if eval_used >= budget_evals:
            break
    return best_theta, best_loss, eval_used, curve, curve_times, curve_evals

def ga(objective, theta0, budget_evals=2000, population_size=100, mutation_rate=0.1, mutation_scale=0.1, elitism=True, seed=42):
    np.random.seed(seed)
    t_start = time.perf_counter()
    n=len(theta0)

    population = [theta0+ mutation_scale*np.random.randn(n) for _ in range(population_size-1)]
    population.append(theta0.copy())

    curve=[]
    curve_times=[]
    curve_evals=[]
    running_best=float('inf')
    losses=[]
    eval_used = 0
    for ind in population:
        l=objective(ind)
        eval_used += 1
        losses.append(l)
        running_best=min(running_best, l)
        curve.append(running_best)
        curve_times.append(time.perf_counter() - t_start)
        curve_evals.append(eval_used)

    eval_used=population_size

    while eval_used < budget_evals:
        sorted_indices=np.argsort(losses)
        elite_count=2 if elitism else 0
        new_population=[population[sorted_indices[i]].copy() for i in range(elite_count)]

        while len(new_population) < population_size:
            i, j = np.random.choice(population_size, size=2, replace=False)
            parent1=population[i] if losses[i] < losses[j] else population[j]
            i, j = np.random.choice(population_size, size=2, replace=False)
            parent2=population[i] if losses[i] < losses[j] else population[j]

            mask= np.random.rand(n) < 0.5
            child=np.where(mask, parent1, parent2)
            mut_mask= np.random.rand(n) < mutation_rate

            child=child+mut_mask*mutation_scale*np.random.randn(n)

            new_population.append(child.copy())
            
        population=new_population   
        losses=[]
        for ind in population:
            l=objective(ind)
            eval_used += 1
            losses.append(l)
            running_best=min(running_best, l)
            curve.append(running_best)
            curve_times.append(time.perf_counter() - t_start)
            curve_evals.append(eval_used)

        if eval_used >= budget_evals:
            break
    best_idx=np.argmin(losses)
    return population[best_idx], losses[best_idx], eval_used, curve, curve_times, curve_evals


def eval_model(model, X, y, criterion=nn.CrossEntropyLoss(), batch_size=128, seed=42):
    model.eval()
    loader=DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=False)
    running_loss, all_preds, all_targets = 0.0, [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            logits=model(X_batch)
            running_loss+=criterion(logits, y_batch).item()*X_batch.size(0)

            all_preds.append(torch.argmax(logits, dim=1).cpu().numpy())
            all_targets.append(y_batch.cpu().numpy())
    loss=running_loss/len(loader.dataset)
    y_true=np.concatenate(all_targets)
    y_pred=np.concatenate(all_preds)
    acc=accuracy_score(y_true, y_pred)
    f1=f1_score(y_true, y_pred, average='macro', zero_division=0)
    return loss, acc, f1


model=MLP(input_size=X_train_t.shape[1], hidden_size=(64, 64), output_size=2, dropout=0)
model, history = train_mlp_sgd(model, X_train_t, y_train_t, X_val_t, y_val_t, epochs=500, lr=1e-3, batch_size=128, weight_decay=1e-4, patience=20)
backbone_state = deepcopy(model.state_dict())
baseline_val_loss, baseline_val_acc, baseline_val_f1 = eval_model(model, X_val_t, y_val_t)
baseline_test_loss, baseline_test_acc, baseline_test_f1 = eval_model(model, X_test_t, y_test_t)
print(f"Baseline: loss={baseline_val_loss:.4f}, acc={baseline_val_acc:.4f}, f1={baseline_val_f1:.4f}")
print(f"Baseline: loss={baseline_test_loss:.4f}, acc={baseline_test_acc:.4f}, f1={baseline_test_f1:.4f}")

results = []
for k in [1,2,3]:
    model.load_state_dict(backbone_state)
    model=freeze_all_but_last_k_layers(model, k)
    trainable = theta_dim(model)
    print(f"k={k} (last {k} layer(s) trainable): {trainable} params")

    if trainable >50000:
        print(f"Skipping: exceeded 50000 trainable parameters")
        continue

    objective = make_objective(model, X_val_t, y_val_t, trainable, lambda_l2=0)
    theta0=np.concatenate([p.detach().cpu().numpy().ravel() for p in model.parameters() if p.requires_grad])

    # RHC
    t0=time.perf_counter()
    best_theta, best_loss, eval_used, rhc_curve, rhc_times, rhc_evals = rhc(objective, theta0, budget_evals=2000, step_size=0.01, restart_every=250, seed=42)
    load_theta_into_trainable_params(model, best_theta)
    rhc_val_loss, rhc_val_acc, rhc_val_f1 = eval_model(model, X_val_t, y_val_t)
    rhc_test_loss, rhc_test_acc, rhc_test_f1 = eval_model(model, X_test_t, y_test_t)
    print(f"RHC k={k}: loss={best_loss:.4f}, evals={eval_used}, time={time.perf_counter()-t0:.2f}s")
    print(f"RHC k={k}: loss={rhc_val_loss:.4f}, acc={rhc_val_acc:.4f}, f1={rhc_val_f1:.4f}")
    print(f"RHC k={k}: loss={rhc_test_loss:.4f}, acc={rhc_test_acc:.4f}, f1={rhc_test_f1:.4f}")
    rhc_time=time.perf_counter()-t0
    rhc_best_loss=best_loss
    rhc_func_evals=eval_used
    results.append({
        "dataset": "adults",
        "k": k,
        "method": "RHC",
        "best_val_loss": rhc_best_loss,
        "val_acc": rhc_val_acc,
        "val_f1": rhc_val_f1,
        "test_acc": rhc_test_acc,
        "test_f1": rhc_test_f1,
        "wall_clock_s": rhc_time,
        "func_evals": rhc_func_evals,
        "grad_evals": 0,
        "updates": rhc_func_evals,
    })

    # SA
    model.load_state_dict(backbone_state)
    model=freeze_all_but_last_k_layers(model, k)
    objective = make_objective(model, X_val_t, y_val_t, trainable, lambda_l2=0)
    theta0=np.concatenate([p.detach().cpu().numpy().ravel() for p in model.parameters() if p.requires_grad])
    t0=time.perf_counter()
    best_theta, best_loss, eval_used, sa_curve, sa_times, sa_evals = sa(objective, theta0, budget_evals=2000, T0=1.0, step_size=0.01, alpha=0.995, seed=42)
    load_theta_into_trainable_params(model, best_theta)
    sa_val_loss, sa_val_acc, sa_val_f1 = eval_model(model, X_val_t, y_val_t)
    sa_test_loss, sa_test_acc, sa_test_f1 = eval_model(model, X_test_t, y_test_t)
    print(f"SA k={k}: loss={best_loss:.4f}, evals={eval_used}, time={time.perf_counter()-t0:.2f}s")
    print(f"SA k={k}: loss={sa_val_loss:.4f}, acc={sa_val_acc:.4f}, f1={sa_val_f1:.4f}")
    print(f"SA k={k}: loss={sa_test_loss:.4f}, acc={sa_test_acc:.4f}, f1={sa_test_f1:.4f}")
    sa_time=time.perf_counter()-t0
    sa_best_loss=best_loss
    sa_func_evals=eval_used
    results.append({
        "dataset": "adults",
        "k": k,
        "method": "SA",
        "best_val_loss": sa_best_loss,
        "val_acc": sa_val_acc,
        "val_f1": sa_val_f1,
        "test_acc": sa_test_acc,
        "test_f1": sa_test_f1,
        "wall_clock_s": sa_time,
        "func_evals": sa_func_evals,
        "grad_evals": 0,
        "updates": sa_func_evals,
    })

    # GA
    model.load_state_dict(backbone_state)
    model=freeze_all_but_last_k_layers(model, k)
    objective = make_objective(model, X_val_t, y_val_t, trainable, lambda_l2=0)
    theta0=np.concatenate([p.detach().cpu().numpy().ravel() for p in model.parameters() if p.requires_grad])
    t0=time.perf_counter()
    best_theta, best_loss, eval_used, ga_curve, ga_times, ga_evals = ga(objective, theta0, budget_evals=2000, population_size=100, mutation_rate=0.1, mutation_scale=0.1, elitism=True, seed=42)
    load_theta_into_trainable_params(model, best_theta)
    ga_val_loss, ga_val_acc, ga_val_f1 = eval_model(model, X_val_t, y_val_t)
    ga_test_loss, ga_test_acc, ga_test_f1 = eval_model(model, X_test_t, y_test_t)
    print(f"GA k={k}: loss={best_loss:.4f}, evals={eval_used}, time={time.perf_counter()-t0:.2f}s")
    print(f"GA k={k}: loss={ga_val_loss:.4f}, acc={ga_val_acc:.4f}, f1={ga_val_f1:.4f}")
    print(f"GA k={k}: loss={ga_test_loss:.4f}, acc={ga_test_acc:.4f}, f1={ga_test_f1:.4f}")
    ga_time=time.perf_counter()-t0
    ga_best_loss=best_loss
    ga_func_evals=eval_used
    results.append({
        "dataset": "adults",
        "k": k,
        "method": "GA",
        "best_val_loss": ga_best_loss,
        "val_acc": ga_val_acc,
        "val_f1": ga_val_f1,
        "test_acc": ga_test_acc,
        "test_f1": ga_test_f1,
        "wall_clock_s": ga_time,
        "func_evals": ga_func_evals,
        "grad_evals": 0,
        "updates": ga_func_evals,
    })

    # Print the best results
    print(f"Best results for k={k}:")
    print(f"RHC: val_acc={rhc_val_acc:.4f}, val_f1={rhc_val_f1:.4f} | test_acc={rhc_test_acc:.4f}, test_f1={rhc_test_f1:.4f} | time={rhc_time:.2f}s")
    print(f"SA:  val_acc={sa_val_acc:.4f}, val_f1={sa_val_f1:.4f} | test_acc={sa_test_acc:.4f}, test_f1={sa_test_f1:.4f} | time={sa_time:.2f}s")
    print(f"GA:  val_acc={ga_val_acc:.4f}, val_f1={ga_val_f1:.4f} | test_acc={ga_test_acc:.4f}, test_f1={ga_test_f1:.4f} | time={ga_time:.2f}s")

    # Best val loss vs function evaluations
    plt.figure(figsize=(8, 5))
    plt.plot(rhc_evals, rhc_curve, label='RHC', alpha=0.9)
    plt.plot(sa_evals, sa_curve, label='SA', alpha=0.9)
    plt.plot(ga_evals, ga_curve, label='GA', alpha=0.9)
    plt.xlabel('Function evaluations')
    plt.ylabel('Best validation loss')
    plt.title(f'Adults RO: best val loss vs evals (k={k})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'adult_ro_k{k}_curve_evals.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Best val loss vs wall-clock time
    plt.figure(figsize=(8, 5))
    plt.plot(rhc_times, rhc_curve, label='RHC', alpha=0.9)
    plt.plot(sa_times, sa_curve, label='SA', alpha=0.9)
    plt.plot(ga_times, ga_curve, label='GA', alpha=0.9)
    plt.xlabel('Wall-clock time (s)')
    plt.ylabel('Best validation loss')
    plt.title(f'Adults RO: best val loss vs time (k={k})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'adult_ro_k{k}_curve_time.png', dpi=150, bbox_inches='tight')
    plt.close()

# Summary table
results_df = pd.DataFrame(results)
print("\n--- RO Summary Table ---")
print(results_df.to_string(index=False))
results_df.to_csv("adults_ro_summary.csv", index=False)

plt.figure(figsize=(8,5))
plt.plot(history['train_losses'], label="Train Loss")
plt.plot(history['val_losses'], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("Training vs Validation Loss")
plt.savefig("train_val_loss.png")
plt.legend()
plt.grid(True)
plt.show()


plt.figure(figsize=(8,5))
plt.plot(history['train_f1s'], label="Train Macro-F1")
plt.plot(history['val_f1s'], label="Validation Macro-F1")
plt.xlabel("Epoch")
plt.ylabel("Macro-F1")
plt.title("Train vs Validation Macro-F1")
plt.savefig("train_val_macro_f1.png")
plt.legend()
plt.grid(True)
plt.show()
