import os

# Project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ECG record path (without extension)
RECORD_PATH = os.path.join(BASE_DIR, "data", "100")

print("Record Path:", RECORD_PATH)