import torch
import numpy as np
import time
from ortools.math_opt.python import mathopt

# Import your existing modules
from runHighs import load_lp_data
# from GD_Net.model import GD_Net_Model

# def run_GD(data_package, c_tensor, M, N):
#     # --- GD-Net Setup (Same as before) ---
#     HIDDEN_SIZE = 128  
#     NUM_STEPS = 50     

#     model = GD_Net_Model(N, M, HIDDEN_SIZE)
#     # model.load_state_dict(torch.load('path/to/weights.pt')) # Uncomment when you have weights
#     model.eval()

#     with torch.no_grad():
#         start_time = time.time()
        
#         # Run the iterative solver
#         x_approx, y_approx = model.forward(data_package, NUM_STEPS)
        
#         gdnet_time = time.time() - start_time
        
#     gdnet_obj_value = torch.sum(x_approx * c_tensor).item()
#     return gdnet_time, gdnet_obj_value

# def run_pdlp(A, c, b, constraint_senses, sense):
#     """
#     Builds and solves the LP using Google OR-Tools PDLP.
#     """
#     M, N = A.shape
    
#     # 1. Initialize the Model
#     model = mathopt.Model(name="pdlp_covering")
    
#     # 2. Add Variables (x >= 0)
#     x_vars = [model.add_variable(lb=0.0, name=f"x_{j}") for j in range(N)]
    
#     # 3. Add Constraints
#     # We use Python's sum() to build the dot product: A[i] dot x
#     for i in range(M):
#         # Optimization: Only include non-zero coefficients to speed up building
#         # This creates the expression: A[i,0]*x_0 + A[i,1]*x_1 + ...
#         expression = sum(A[i, j] * x_vars[j] for j in range(N) if A[i, j] != 0)
        
#         # Handle constraint senses
#         # Assuming typical characters: 'G' (>), 'L' (<), 'E' (=)
#         if constraint_senses is not None and len(constraint_senses) > i:
#             s = constraint_senses[i]
#             if s == 'G' or s == '>=':
#                 model.add_linear_constraint(expression >= b[i])
#             elif s == 'L' or s == '<=':
#                 model.add_linear_constraint(expression <= b[i])
#             elif s == 'E' or s == '=':
#                 model.add_linear_constraint(expression == b[i])
#             else:
#                 model.add_linear_constraint(expression >= b[i])
#         else:
#             # Default to Covering LP (Ax >= b)
#             model.add_linear_constraint(expression >= b[i])

#     # 4. Set Objective
#     # Build objective expression: c dot x
#     obj_expr = sum(c[j] * x_vars[j] for j in range(N) if c[j] != 0)
    
#     if sense == 'max':
#         model.maximize(obj_expr)
#     else:
#         model.minimize(obj_expr)

#     # 5. Solve with PDLP
#     params = mathopt.SolveParameters(enable_output=False)
    
#     print("  > Starting PDLP Solve...")
#     start_time = time.time()
    
#     result = mathopt.solve(model, mathopt.SolverType.PDLP, params=params)
    
#     pdlp_time = time.time() - start_time
    
#     # 6. Extract Results
#     if result.termination.reason == mathopt.TerminationReason.OPTIMAL:
#         pdlp_obj = result.objective_value()
#     else:
#         print(f"  > PDLP Warning: Terminated with reason {result.termination.reason}")
#         pdlp_obj = result.objective_value()

#     return pdlp_time, pdlp_obj
def run_pdlp(A, c, b, constraint_senses, sense):
    """
    Builds and solves the LP using Google OR-Tools PDLP with relaxed tolerances.
    """
    M, N = A.shape
    
    # 1. Initialize the Model
    model = mathopt.Model(name="pdlp_covering")
    
    # 2. Add Variables
    x_vars = [model.add_variable(lb=0.0, name=f"x_{j}") for j in range(N)]
    
    # 3. Add Constraints
    for i in range(M):
        # Efficient dot product for sparse or dense rows
        expression = sum(A[i, j] * x_vars[j] for j in range(N) if A[i, j] != 0)
        
        rhs = float(b[i])
        # Handle senses safely
        s = constraint_senses[i] if constraint_senses is not None and len(constraint_senses) > i else 'G'
        
        if s in ['G', '>=', 1]:
            model.add_linear_constraint(expression >= rhs)
        elif s in ['L', '<=', -1]:
            model.add_linear_constraint(expression <= rhs)
        elif s in ['E', '=', 0]:
            model.add_linear_constraint(expression == rhs)
        else:
            model.add_linear_constraint(expression >= rhs)

    # 4. Set Objective
    obj_expr = sum(c[j] * x_vars[j] for j in range(N) if c[j] != 0)
    
    if str(sense).lower() in ['max', 'maximize', '-1']:
        model.maximize(obj_expr)
    else:
        model.minimize(obj_expr)

    # 5. Configure Parameters (CORRECTED)
    # MathOpt maps these generic tolerances to the specific solver's equivalent.
    # For PDLP, this sets eps_optimal_absolute / eps_optimal_relative.
    params = mathopt.SolveParameters(
        enable_output=False,
        absolute_gap_tolerance=1.0e-4,  # Relaxed from default 1e-8
        relative_gap_tolerance=1.0e-4
    )
    
    print(f"  > Starting PDLP Solve (Tol=1e-4)...")
    start_time = time.time()
    
    # Solve
    result = mathopt.solve(model, mathopt.SolverType.PDLP, params=params)
    
    pdlp_time = time.time() - start_time
    
    # 6. Extract Results
    pdlp_obj = 0.0
    # Check for Feasible or Optimal (since we relaxed tolerance, it might return Feasible)
    if result.termination.reason in [mathopt.TerminationReason.OPTIMAL, mathopt.TerminationReason.FEASIBLE]:
        pdlp_obj = result.objective_value()
    else:
        print(f"  > PDLP Warning: {result.termination.reason}")
        try:
            pdlp_obj = result.objective_value()
        except:
            pdlp_obj = 0.0

    return pdlp_time, pdlp_obj

def main():
    # --- 1. Load Data ---
    filepath = r'D:\cs412\CS412\500by500Valid.pkl'
    # Loading raw numpy data
    A_matrix, c_vector, b_vector, constraint_senses, sense, true_obj, true_time = load_lp_data(filepath)
    
    M, N = A_matrix.shape
    print(f"Problem Loaded: {M} constraints, {N} variables")
    print("-" * 40)

    # --- 2. Run GD-Net ---
    # Convert to Tensor for PyTorch
    A_tensor = torch.from_numpy(A_matrix).float()
    c_tensor = torch.from_numpy(c_vector).float()
    
    # Create placeholders (as previously discussed)
    v_feat = torch.zeros((N, 2))
    c_feat = torch.zeros((M, 2))
    data_package = (A_tensor, v_feat, c_feat)

    # print("Running GD-Net...")
    # gdnet_time, gdnet_obj = run_GD(data_package, c_tensor, M, N)
    # print(f"  GD-Net Time:      {gdnet_time:.4f}s")
    # print(f"  GD-Net Objective: {gdnet_obj:.6f}")

    print("-" * 40)

    # --- 3. Run PDLP ---
    print("Running PDLP...")
    pdlp_time, pdlp_obj = run_pdlp(A_matrix, c_vector, b_vector, constraint_senses, sense)
    print(f"  PDLP Time:        {pdlp_time:.4f}s")
    print(f"  PDLP Objective:   {pdlp_obj:.6f}")

    print("-" * 40)
    # print(f"Speedup (PDLP / GD-Net): {pdlp_time / gdnet_time:.2f}x")
    # if pdlp_obj != 0:
    #     gap = abs(gdnet_obj - pdlp_obj) / abs(pdlp_obj) * 100
    #     print(f"Optimality Gap: {gap:.2f}%")

if __name__ == "__main__":
    main()