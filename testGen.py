from GD_Net.helper import *

# generate_dateset_Covering()

if __name__ == '__main__':
    # ONLY call the function that uses the multiprocessing Pool inside this block
    generate_dateset_Covering(
        train_files=10,  # Use smaller numbers for testing the fix!
        valid_files=2, 
        test_files=2
    )

