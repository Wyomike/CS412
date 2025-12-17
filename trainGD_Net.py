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

from GD_Net.helper import generate_dateset_Covering, gen_gen_lp 
from GD_Net.model import framework_learn_mu 

# --- Configuration ---
random.seed(42)
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# LP Problem Parameters
N_VARS, M_CONSTR = 1000, 1000 
DENSITY_P = 0.9
MU = .01

# Dataset Parameters
TRAIN_FILES = 500
VALID_FILES = 50
TEST_FILES = 50
# TRAIN_FILES = 100
# VALID_FILES = 10
# TEST_FILES = 10
IDENT = "covering" # Identifier for the problem type (matches directory name)

# Model Hyperparameters
HIDDEN_DIM = 64
LR = 1e-4
MAX_EPOCH = 50
UNROLLED_STEPS = 100 # Increase from 4 to 50 for realistic GD-Net training

IDF = f"data_{IDENT}_{N_VARS}_{M_CONSTR}_{int(DENSITY_P*1000)}_{UNROLLED_STEPS}"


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



# Function to load a single data point from file
def load_data(filepath, dtype=torch.float32):
    """Loads a single problem and converts data to PyTorch tensors."""
    with gzip.open(filepath, 'rb') as f:
        # A, v, c, sol, dual, obj, sol_time
        A, v, c, sol, dual, obj, sol_time = pickle.load(f)
    
    # GD-Net expects A, variable features (v), and constraint features (c)
    # The true solutions (sol, dual) are the labels (GT)
    data = {}
    data['A'] = torch.as_tensor(A, dtype=dtype).to(device)
    data['x_in'] = torch.as_tensor(v, dtype=dtype).to(device) # Initial variable features
    data['y_in'] = torch.as_tensor(c, dtype=dtype).to(device) # Initial constraint features
    data['x_gt'] = torch.as_tensor(sol, dtype=dtype).to(device)
    data['y_gt'] = torch.as_tensor(dual, dtype=dtype).to(device)
    return data

if __name__ == '__main__':
    # ... (Setup and Data Generation code runs here) ...

    # 2. Model Initialization and Loading
    # framework_learn_mu(feature_in_x, feature_in_y, hidden_dim, unrolled_steps)
    mdl = framework_learn_mu(2, 2, HIDDEN_DIM, UNROLLED_STEPS).to(device)

    BEST_MODEL_PATH = f"./model/best_model_{IDENT}_{N_VARS}_{M_CONSTR}_{UNROLLED_STEPS}.mdl"
    best_loss = float('inf')
    last_epoch = 0

    if os.path.exists(BEST_MODEL_PATH):
        checkpoint = torch.load(BEST_MODEL_PATH, map_location=device)
        mdl.load_state_dict(checkpoint['model'])
        best_loss = checkpoint.get('best_loss', float('inf'))
        last_epoch = checkpoint.get('nepoch', 0)
        print(f'Model Loaded. Last best valid loss: {best_loss:.6f}')
    
    loss_func = nn.MSELoss()
    optimizer = optim.Adam(mdl.parameters(), lr=LR)
    
    flog = open('./logs/train_log.log', 'a') # Append log

    # 3. Training Loop
    for epoch in range(last_epoch, MAX_EPOCH):
        mdl.train()
        avg_loss = [0.0] * 3
        random.shuffle(flist_train)
        
        # --- Training Step ---
        with alive_bar(len(flist_train), title=f"Train Epoch {epoch}/{MAX_EPOCH}") as bar:
            for fnm in flist_train:
                data = load_data(f'./{IDF}/train/{fnm}')
                
                optimizer.zero_grad()
                
                # Forward Pass: Run the unrolled GD steps
                x_pred, y_pred = mdl(data['A'], data['x_in'], data['y_in'], mu=MU)
                
                # Loss Calculation (Primal solution error)
                loss_x = loss_func(x_pred, data['x_gt'])
                
                loss = loss_x # Only training on primal loss
                loss.backward()
                optimizer.step()
                
                avg_loss[0] += loss_x.item()
                bar()

        avg_loss_primal = avg_loss[0] / len(flist_train)
        print(f'Epoch {epoch} Train | Primal Loss: {avg_loss_primal:.6f}')
        flog.write(f'Train,{epoch},{avg_loss_primal:.6f}\n')

        # --- Validation Step ---
        mdl.eval()
        avg_loss_valid = 0.0
        
        with torch.no_grad():
            with alive_bar(len(flist_valid), title=f"Valid Epoch {epoch}/{MAX_EPOCH}") as bar:
                for fnm in flist_valid:
                    data = load_data(f'./{IDF}/valid/{fnm}')
                    
                    x_pred, _ = mdl(data['A'], data['x_in'], data['y_in'], mu=MU)
                    loss_x = loss_func(x_pred, data['x_gt'])
                    
                    avg_loss_valid += loss_x.item()
                    bar()

        avg_loss_valid /= len(flist_valid)
        print(f'Epoch {epoch} Valid | Primal Loss: {avg_loss_valid:.6f}')
        flog.write(f'Valid,{epoch},{avg_loss_valid:.6f}\n')
        
        # 4. Checkpointing and Saving
        if avg_loss_valid < best_loss:
            best_loss = avg_loss_valid
            state = {
                'model': mdl.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_loss': best_loss,
                'nepoch': epoch
            }
            torch.save(state, BEST_MODEL_PATH)
            print(f'>>> SAVED NEW BEST MODEL with loss: {best_loss:.6f}')

        flog.flush()

    flog.close()