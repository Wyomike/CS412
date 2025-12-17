#An attempt to fix some stuff, in reality I ended up not using either of the train .py scripts since my resources started
#to not be enough for the longer and more complex models

# train_gdnet_fixed.py
import os
import time
import random
import gzip
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from alive_progress import alive_bar

# --- Project imports (adjust if your project structure differs) ---
from GD_Net.helper import generate_dateset_Covering, gen_gen_lp
from GD_Net.model import framework_learn_mu











import torch
import torch.nn as nn
import torch.optim as optim
import pickle
import gzip
import os
import random
import time
import numpy as np
from scipy.sparse import coo_matrix
from alive_progress import alive_bar

# --- Assume GD_Net is the renamed repo folder ---
from GD_Net.helper import generate_dateset_Covering, gen_gen_lp # Need the generator
from GD_Net.model import framework_learn_mu # Need the model definition

# --- Configuration ---
random.seed(42)
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# LP Problem Parameters
N_VARS, M_CONSTR = 150, 150 #Down from 1k for testing with laptop
DENSITY_P = 0.9
MU = .01

# Dataset Parameters
TRAIN_FILES = 100
VALID_FILES = 10
TEST_FILES = 10
# TRAIN_FILES = 100
# VALID_FILES = 10
# TEST_FILES = 10
IDENT = "covering" # Identifier for the problem type (matches directory name)
IDF = f"data_{IDENT}_{N_VARS}_{M_CONSTR}_{int(DENSITY_P*1000)}"

#TODO - basically implement the stuff chat suggests in the fixing pytorch error message

# Model Hyperparameters
HIDDEN_DIM = 64
LR = 1e-3
# MAX_EPOCH = 500
# MAX_EPOCH = 50
UNROLLED_STEPS = 100 # 20-80 is ideal, let's try this for shorter training.



def setup_directories():
    """Creates the necessary data and model directories."""
    os.makedirs(f"./{IDF}/train", exist_ok=True)
    os.makedirs(f"./{IDF}/valid", exist_ok=True)
    os.makedirs(f"./{IDF}/test", exist_ok=True)
    os.makedirs("./model", exist_ok=True)

    os.makedirs("./logs", exist_ok=True)

if __name__ == '__main__':
    setup_directories()
    
    # 1. Generate the Dataset
    print("\n--- Starting Data Generation (Solving Ground Truth LPs) ---")
    
    # This calls the multiprocessing pool to generate all problems
    generate_dateset_Covering(
        n=N_VARS, 
        nmax=N_VARS, # Fixed size for simplicity
        m=M_CONSTR, 
        mmax=M_CONSTR,
        p=DENSITY_P,
        train_files=TRAIN_FILES, 
        valid_files=VALID_FILES, 
        test_files=TEST_FILES
    )
    print(f"\n--- Data Generation Complete. Files saved to /{IDF} ---")
    
    # --- Proceed to Training ---
    
    # Get file lists after generation
    flist_train = os.listdir(f'./{IDF}/train')
    flist_valid = os.listdir(f'./{IDF}/valid')












# ----------------------------- CONFIG -----------------------------
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# LP problem / data locations
IDENT = "covering"
N_VARS, M_CONSTR = 150, 150 #Down from 1k for testing with laptop
DENSITY_P = 0.9

TRAIN_DIR = Path(f"./{IDF}/train")
VALID_DIR = Path(f"./{IDF}/valid")
TEST_DIR  = Path(f"./{IDF}/test")

# Model / training hyperparams (recommended values)
FEATURE_IN = 2              # as in your code
HIDDEN_DIM = 64
UNROLLED_STEPS = 100         # <<--- IMPORTANT: use 30-80. NOT 1000.   from 50 for laptop
LR = 5e-4                   # higher LR helps learning
MAX_EPOCH = 150
BATCH_SIZE = 2            # train with small batches rather than 1 sample   from 4 for laptop
WEIGHT_DECAY = 1e-6

BEST_MODEL_PATH = Path(f"./model/best_model_{IDENT}_{N_VARS}_{M_CONSTR}_hundoSteps.mdl")
LOG_PATH = Path("./logs/train_log.log")
os.makedirs("./model", exist_ok=True)
os.makedirs("./logs", exist_ok=True)

# --------------------------- UTILITIES ----------------------------
def load_single_file(filepath, dtype=torch.float32, device=DEVICE):
    """Load one saved problem file and convert to tensors.
       file contains: A, v, c, sol, dual, obj, sol_time
    """
    with gzip.open(filepath, "rb") as f:
        A, v, c, sol, dual, obj, sol_time = pickle.load(f)

    # to torch (A -> float32 dense)
    A_t = torch.as_tensor(np.array(A, dtype=np.float32), dtype=dtype, device=device)
    v_t = torch.as_tensor(np.array(v, dtype=np.float32), dtype=dtype, device=device)
    c_t = torch.as_tensor(np.array(c, dtype=np.float32), dtype=dtype, device=device)
    sol_t = torch.as_tensor(np.array(sol, dtype=np.float32), dtype=dtype, device=device)
    dual_t = torch.as_tensor(np.array(dual, dtype=np.float32), dtype=dtype, device=device)

    return {"A": A_t, "v": v_t, "c": c_t, "sol": sol_t, "dual": dual_t, "obj": obj}

def collate_batch(filepaths):
    """Load a small batch and stack tensors. Returns batched dict.
       We normalize A per-sample by max(abs(A)) to stabilize training.
    """
    batch = [load_single_file(fp) for fp in filepaths]

    # Stack As into (B, n, n)
    A_stack = torch.stack([item["A"] for item in batch], dim=0)  # (B, n, n)
    # Normalize each sample A by its max absolute value (avoid scale issues)
    # add tiny eps to avoid division by zero
    absmax = A_stack.abs().view(A_stack.shape[0], -1).amax(dim=1).clamp(min=1e-9)
    A_stack = A_stack / absmax.view(-1, 1, 1)

    v_stack = torch.stack([item["v"] for item in batch], dim=0)      # (B, n, feat_in)
    c_stack = torch.stack([item["c"] for item in batch], dim=0)      # (B, m, feat_in)
    sol_stack = torch.stack([item["sol"] for item in batch], dim=0)
    dual_stack = torch.stack([item["dual"] for item in batch], dim=0)
    objs = [item["obj"] for item in batch]

    # Initialize x_in and y_in as zeros (common and stable)
    x_in = torch.zeros_like(v_stack)
    y_in = torch.zeros_like(c_stack)

    return {"A": A_stack, "x_in": x_in, "y_in": y_in, "x_gt": sol_stack, "y_gt": dual_stack, "obj": objs}

def make_file_lists():
    tr = sorted([str(TRAIN_DIR / f) for f in os.listdir(TRAIN_DIR) if f.endswith(".pkl") or f.endswith(".pkl.gz")])
    va = sorted([str(VALID_DIR / f) for f in os.listdir(VALID_DIR) if f.endswith(".pkl") or f.endswith(".pkl.gz")])
    return tr, va

# ---------------------------- TRAINING ----------------------------
def train():
    flist_train, flist_valid = make_file_lists()
    if len(flist_train) == 0:
        raise RuntimeError(f"No training files found in {TRAIN_DIR}")

    model = framework_learn_mu(FEATURE_IN, FEATURE_IN, HIDDEN_DIM, UNROLLED_STEPS).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()

    start_epoch = 0
    best_val = float("inf")

    # optionally resume
    if BEST_MODEL_PATH.exists():
        checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint.get("optimizer", optimizer.state_dict()))
        start_epoch = checkpoint.get("nepoch", 0) + 1
        best_val = checkpoint.get("best_loss", best_val)
        print(f"Resumed from checkpoint: epoch {start_epoch-1}, best_val {best_val:.6f}")

    # training loop
    n_train = len(flist_train)
    n_valid = len(flist_valid)
    steps_per_epoch = max(1, n_train // BATCH_SIZE)

    with open(LOG_PATH, "a") as flog:
        for epoch in range(start_epoch, MAX_EPOCH):
            model.train()
            random.shuffle(flist_train)
            train_loss_accum = 0.0

            # iterate in batches
            with alive_bar(steps_per_epoch, title=f"Train Epoch {epoch}/{MAX_EPOCH}") as bar:
                for step in range(steps_per_epoch):
                    batch_files = flist_train[step*BATCH_SIZE : (step+1)*BATCH_SIZE]
                    if len(batch_files) == 0:
                        continue
                    data = collate_batch(batch_files)

                    optimizer.zero_grad()

                    # Forward
                    # Note: framework_learn_mu should accept batched A, x_in, y_in.
                    print(data["A"].shape)
                    print(data["x_in"].shape)
                    print(data["y_in"].shape)

                    x_pred, y_pred = model(data["A"], data["x_in"], data["y_in"], mu=MU)
                    x_gt = data["x_gt"].unsqueeze(-1)  # shape [batch, nodes, 1]
                    y_gt = data["y_gt"].unsqueeze(-1)  # shape [batch, nodes, 1]

                    # Compute loss: train both primal and dual MSE + small regularizer on feasibility
                    loss_x = loss_fn(x_pred, x_gt)
                    loss_y = loss_fn(y_pred, y_gt)

                    # Feasibility residuals (per-batch)
                    # A @ x_pred -> shape (B, m, 1) depending on model output shape; adapt if needed
                    # We'll attempt matrix multiply with broadcasting; if shapes differ, adjust.
                    try:
                        Ax = torch.matmul(data["A"], x_pred)
                        primal_res = torch.norm(Ax - 1.0, p=2)  # if your b is ones; adjust if b present
                    except Exception:
                        primal_res = torch.tensor(0.0, device=DEVICE)

                    loss = loss_x + 0.5 * loss_y + 1e-3 * primal_res

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()

                    train_loss_accum += loss_x.item()
                    bar()

            avg_train_loss = train_loss_accum / steps_per_epoch
            print(f"Epoch {epoch} Train | Primal MSE: {avg_train_loss:.6e}")
            flog.write(f"Train,{epoch},{avg_train_loss:.6e}\n")
            flog.flush()

            # --- validation ---
            model.eval()
            val_accum = 0.0
            with torch.no_grad():
                v_steps = max(1, n_valid // BATCH_SIZE)
                with alive_bar(v_steps, title=f"Valid Epoch {epoch}/{MAX_EPOCH}") as bar:
                    for step in range(v_steps):
                        batch_files = flist_valid[step*BATCH_SIZE : (step+1)*BATCH_SIZE]
                        if len(batch_files) == 0:
                            continue
                        data = collate_batch(batch_files)
                        x_pred, y_pred = model(data["A"], data["x_in"], data["y_in"], mu=MU)
                        x_gt = data["x_gt"].unsqueeze(-1)  # shape [batch, nodes, 1]
                        y_gt = data["y_gt"].unsqueeze(-1)  # shape [batch, nodes, 1]

                        # Compute loss: train both primal and dual MSE + small regularizer on feasibility
                        loss_x = loss_fn(x_pred, x_gt)
                        # loss_y = loss_fn(y_pred, y_gt)
                        val_accum += loss_x.item()
                        bar()

                avg_val_loss = val_accum / max(1, v_steps)
                print(f"Epoch {epoch} Valid | Primal MSE: {avg_val_loss:.6e}")
                flog.write(f"Valid,{epoch},{avg_val_loss:.6e}\n")
                flog.flush()

            # checkpoint if improved
            if avg_val_loss < best_val:
                best_val = avg_val_loss
                state = {"model": model.state_dict(),
                         "optimizer": optimizer.state_dict(),
                         "best_loss": best_val,
                         "nepoch": epoch}
                torch.save(state, BEST_MODEL_PATH)
                print(f">>> SAVED NEW BEST MODEL (epoch {epoch}) loss={best_val:.6e}")

    print("Training complete.")

if __name__ == "__main__":
    train()
