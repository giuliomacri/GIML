import os
import pandas as pd

def create_folder(path):
    """Create folder if it does not exist, and print status."""
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"[INFO] Folder created: {path}")
    else:
        print(f"[INFO] Folder already exists: {path}")


def save_to_csv(data, filename):
    """Save numpy array to CSV using pandas and print status."""
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)
    print(f"[INFO] Data saved to: {filename}")