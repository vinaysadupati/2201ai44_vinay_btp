import os
from data_loader import get_dataloaders

# Paths to your .npy files (Adjust if your folder names are different)
BASE_PATH = "C:\\Vinay\\adaptive-agentic-ids\\data\\processed\\"
X_TRAIN = os.path.join(BASE_PATH, "X_train.npy")
Y_TRAIN = os.path.join(BASE_PATH, "y_train.npy")
X_TEST = os.path.join(BASE_PATH, "X_test.npy")
Y_TEST = os.path.join(BASE_PATH, "y_test.npy")

print("--- PHASE 2 CHECK START ---")

try:
    # 1. Try to initialize the loaders
    train_loader, test_loader = get_dataloaders(X_TRAIN, Y_TRAIN, X_TEST, Y_TEST, batch_size=64, skip_class=10)    
    # 2. Grab the VERY FIRST batch from the conveyor belt
    first_batch_x, first_batch_y = next(iter(train_loader))
    
    print(f"Batch X Shape: {first_batch_x.shape}") # Expect [64, 10, 32]
    print(f"Batch Y Shape: {first_batch_y.shape}") # Expect [64]
    print(f"Total Batches in Train: {len(train_loader)}")
    
    print("--- PHASE 2 CHECK SUCCESSFUL ---")

except Exception as e:
    print(f"--- PHASE 2 FAILED: {str(e)} ---")
    print("Check if your .npy files exist in C:\\Vinay\\adaptive-agentic-ids\\data\\processed\\")

# Add this at the end of your test_phase2.py script
unique_labels = []
for _, targets in train_loader:
    unique_labels.extend(targets.tolist())
    if len(unique_labels) > 5000: # Check a large enough sample
        break

unique_set = set(unique_labels)
print(f"Unique Labels found in Training: {sorted(list(unique_set))}")

if 10 in unique_set:
    print("ERROR: Class 10 is still present!")
else:
    print("SUCCESS: Class 10 is missing from the data!")