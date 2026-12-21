import numpy as np
import os
import pandas as pd
import time

import giml_dataset_mod as giml
from misc import create_folder, save_to_csv


if __name__ == "__main__":
    print("[INFO] Starting synthetic dataset generation...")

    # Folder paths
    matlab_subfolder = 'matlab_files/'
    data_subfolder = 'data/'

    # Create necessary folders
    create_folder(matlab_subfolder)
    create_folder(data_subfolder)

    # Size of the dataset
    num_samples = 10000

    # Number of parallel workers
    num_workers = 10

    print(f"[INFO] Generating {num_samples} samples using {num_workers} parallel workers...")

    # Start timer
    start_time = time.time()

    # Generate data
    X, Y = giml.generate_planet_data_parallel(num_samples, num_workers)
    print()  # Forces newline after progress bar
    print(f"[INFO] Data generation complete.")
    print(f"[INFO] Shapes - X: {X.shape}, Y: {Y.shape}")

    # Save data
    sample_tag = f"{num_samples:.0e}".replace('+', '')  # Remove the "+" symbol
    X_filename = f"X_data_{sample_tag}.csv"
    Y_filename = f"Y_data_{sample_tag}.csv"

    save_to_csv(X, os.path.join(data_subfolder, X_filename))
    save_to_csv(Y, os.path.join(data_subfolder, Y_filename))

    # Elapsed time
    elapsed_time = time.time() - start_time
    print(f"[INFO] Elapsed time: {elapsed_time:.2f} seconds")
    print("[INFO] Script execution finished.")