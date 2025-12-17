import pickle
import gzip
import numpy as np
from scipy.sparse import coo_matrix

def load_lp_data(filepath):
    # Load the compressed file
    with gzip.open(filepath, 'rb') as f:
        A_tensor, v_feat, c_feat, sol, dual, obj, sol_time = pickle.load(f)

    # Convert the A matrix to a NumPy array for use with most solvers
    # Note: If A is a sparse PyTorch tensor, use .to_dense().numpy()
    A_matrix = A_tensor.numpy()

    # Determine dimensions
    M, N = A_matrix.shape

    # Since your original code normalized A, c, and b, we reconstruct the final
    # objective (c) and RHS (b) used in the Gurobi model:
    
    # Objective vector (c): Your code sets the objective to maximize/minimize sum(x_i)
    # The normalization step in gen_packing_lp means the final objective is likely 1s, 
    # but based on create_grb/pyscipopt, the cost vector c is implicitly all 1s.
    c_vector = np.ones(N) 
    
    # RHS vector (b): Your constraints are always <= 1 or >= 1.
    b_vector = np.ones(M)
    
    # We assume the standard Covering form (Minimize c^T x, Ax >= b)
    sense = 'minimize'
    constraint_senses = np.array(['>='] * M)
    
    # The saved data (obj, sol_time) provides the ground truth for comparison.
    return A_matrix, c_vector, b_vector, constraint_senses, sense, obj, sol_time


import highspy
# import numpy as np
import time

def solve_with_highs(A_matrix, c_vector, b_vector, constraint_senses, sense):
    from scipy.sparse import coo_matrix  # Need coo_matrix here
    
    M, N = A_matrix.shape
    h = highspy.Highs()
    inf = highspy.kHighsInf

    # --- 1. Define Sparse Matrix Data (CSC Format) ---
    A_sparse_coo = coo_matrix(A_matrix)
    A_sparse_csc = A_sparse_coo.tocsc()

    # --- 2. Build the HighsLp Object (Required for passModel) ---
    lp = highspy.HighsLp()
    lp.num_col_ = N
    lp.num_row_ = M

    # Objective Sense
    lp.sense_ = highspy.ObjSense.kMaximize if sense == "maximize" else highspy.ObjSense.kMinimize 

    # Variable Data
    lp.col_cost_ = c_vector
    lp.col_lower_ = np.zeros(N)
    lp.col_upper_ = np.full(N, inf)

    # Row/Constraint Data
    if sense == "minimize": 
        lp.row_lower_ = b_vector
        lp.row_upper_ = np.full(M, inf)
    else: 
        lp.row_lower_ = np.full(M, -inf)
        lp.row_upper_ = b_vector

    # Matrix Structure (Passed as HiGHS standard sparse data)
    mat = highspy.HighsSparseMatrix()
    mat.num_row_ = M
    mat.num_col_ = N
    mat.start_   = A_sparse_csc.indptr
    mat.index_   = A_sparse_csc.indices
    mat.value_   = A_sparse_csc.data

    lp.a_matrix_ = mat
    
    # --- 3. Pass Model to Solver and Solve ---
    h.passModel(lp) # THIS is the robust method
    
    start = time.time()
    h.run()
    total_time = time.time() - start

    # 4. Check solution status and return
    status = h.getModelStatus()
    if status == highspy.HighsModelStatus.kOptimal:
        info = h.getInfo()

        # HiGHS 1.7+ uses .primal_objective
        if hasattr(info, "primal_objective"):
            highs_obj = info.primal_objective

        # Older versions use .objective_function_value
        elif hasattr(info, "objective_function_value"):
            highs_obj = info.objective_function_value

        # Very old versions used .objective_value
        elif hasattr(info, "objective_value"):
            highs_obj = info.objective_value

        else:
            raise RuntimeError("Cannot find objective value in HighsInfo object.")
    else:
        highs_obj = np.nan

    return highs_obj, total_time

if __name__ == '__main__':
    # Example usage
    filepath = r'C:\CS412\data_covering_1000_1000_900\test\prob_11.pkl'  # Replace with your actual file path
    A_matrix, c_vector, b_vector, constraint_senses, sense, true_obj, true_time = load_lp_data(filepath)
    
    highs_obj, highs_time = solve_with_highs(A_matrix, c_vector, b_vector, constraint_senses, sense)
    
    print(f"Highs Objective: {highs_obj}, Time taken: {highs_time}")
    print(f"True Objective: {true_obj}, True Time: {true_time}")