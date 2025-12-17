import torch
import pickle
import gzip
import time
import numpy as np
import os

# --- ASSUMED IMPORTS ---
# Ensure these imports match your file structure
from GD_Net.model import framework_learn_mu 

# --- CONFIGURATION ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IDENT = "covering" 
N_VARS, M_CONSTR = 1000, 1000 
DENSITY_P = 0.9
IDF = f"data_{IDENT}_{N_VARS}_{M_CONSTR}_{int(DENSITY_P*1000)}"

# Model Parameters (MUST match your training script)
HIDDEN_DIM = 64
UNROLLED_STEPS = 50
MU_VALUE = 0.01 # Use the mu value from training
FEATURE_SIZE = 2 # Input feature size (x_size and y_size)

# File Paths
MODEL_PATH = r"C:\CS412\model\best_model_covering_1000_1000.mdl"
TEST_FILE_PATH = r"C:\CS412\data_covering_1000_1000_900\test\prob_11.pkl" 
#-----------------------

## 💾 Load Data Utility
def load_data_for_inference(filepath, dtype=torch.float32):
    """Loads a single problem and converts data to PyTorch tensors."""
    with gzip.open(filepath, 'rb') as f:
        # A, v, c, sol, dual, obj, sol_time
        A, v, c, sol, dual, obj, sol_time = pickle.load(f)
    
    data = {}
    data['A'] = torch.as_tensor(A, dtype=dtype).to(DEVICE)
    data['x_in'] = torch.as_tensor(v, dtype=dtype).to(DEVICE) 
    data['y_in'] = torch.as_tensor(c, dtype=dtype).to(DEVICE)
    data['x_gt'] = torch.as_tensor(sol, dtype=dtype).to(DEVICE)
    data['true_obj'] = obj
    return data

## 🧠 GD-Net Inference Script
def run_gdnet_inference():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model weights not found at {MODEL_PATH}")
        return

    # 1. Load the Model Architecture and Weights
    mdl = framework_learn_mu(FEATURE_SIZE, FEATURE_SIZE, HIDDEN_DIM, UNROLLED_STEPS).to(DEVICE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    mdl.load_state_dict(checkpoint['model'])
    mdl.eval() # Set the model to evaluation mode

    # 2. Load the Specific Test Problem
    data = load_data_for_inference(TEST_FILE_PATH)
    A, x_in, y_in, x_gt, true_obj = data['A'], data['x_in'], data['y_in'], data['x_gt'], data['true_obj']

    # 3. Run Inference and Timing
    print(f"\n--- Running GD-Net Inference (K={UNROLLED_STEPS} Steps) ---")
    
    with torch.no_grad():
        start_time = time.time()
        # Forward Pass: Run the fixed unrolled steps with the mu parameter
        x_pred, y_pred = mdl(A, x_in, y_in, MU_VALUE)
        gdnet_time = time.time() - start_time

    # 4. Process Results
    
    # Calculate Objective Value: Min c^T * x (c is all 1s in your data)
    # Since x_pred is the final variable state, the objective is the sum of its values.
    # Note: x_pred is N x 1, so squeeze and sum
    x_pred_sum = x_pred.squeeze().sum() 
    gdnet_obj_value = x_pred_sum.item()
    
    # Calculate Accuracy (L2 Error against Gurobi's solution)
    l2_error = torch.linalg.norm(x_pred.squeeze() - x_gt.squeeze()).item()

    # 5. Output Comparison
    print("\n--- Results Comparison ---")
    print(f"Problem File: {os.path.basename(TEST_FILE_PATH)}")
    print(f"Exact Optimal Objective (Gurobi): {true_obj:.6f}")
    print(f"GD-Net Approximate Objective: {gdnet_obj_value:.6f}")
    print(f"Objective Gap: {abs(gdnet_obj_value - true_obj):.6f}")
    print(f"L2 Solution Error (vs. GT): {l2_error:.6f}")
    print(f"GD-Net Inference Time: {gdnet_time:.6f} seconds")
    print(f"Steps Run (K): {UNROLLED_STEPS}")


if __name__ == '__main__':
    run_gdnet_inference()