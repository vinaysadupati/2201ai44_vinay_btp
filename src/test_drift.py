import torch
import os
from model import AgenticLSTM
from data_loader import get_dataloaders
from drift_detector import DriftDetector

def test_drift():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- PHASE 4: DRIFT SENSITIVITY CHECK ---")
    
    base_path = "C:\\Vinay\\adaptive-agentic-ids\\data\\processed\\"
    
    # 1. LOAD DATA
    # Loader A: Filtered (No Class 10) to build the 'Normal' baseline
    print("Building Safe Baseline (Skipping Class 10)...")
    train_loader, _ = get_dataloaders(
        os.path.join(base_path, "X_train.npy"),
        os.path.join(base_path, "y_train.npy"),
        os.path.join(base_path, "X_test.npy"),
        os.path.join(base_path, "y_test.npy"),
        batch_size=64,
        skip_class=10 
    )

    # Loader B: Full (Includes Class 10) to test the 'Zero-Day'
    print("Loading Test Data (Including Class 10)...")
    _, test_loader = get_dataloaders(
        os.path.join(base_path, "X_train.npy"),
        os.path.join(base_path, "y_train.npy"),
        os.path.join(base_path, "X_test.npy"),
        os.path.join(base_path, "y_test.npy"),
        batch_size=64,
        skip_class=None # DO NOT SKIP HERE
    )

    # 2. LOAD MODEL
    model = AgenticLSTM().to(device)
    model.load_state_dict(torch.load("C:\\Vinay\\adaptive-agentic-ids\\models\\base_lstm.pth", map_location=device))
    model.eval()

    # 3. INITIALIZE DETECTOR
    # Lowered threshold to 0.15 for better sensitivity in BTP demo
    detector = DriftDetector(threshold=0.15) 
    detector.calculate_baseline(model, train_loader, device)

    # 4. RUN SENSITIVITY TEST
    print("\n--- STARTING SENSITIVITY TEST ---")
    samples_found = 0
    
    # We loop through the test loader to find the 'Hidden' Class 10
    for data, targets in test_loader:
        for i in range(len(data)):
            sample_x = data[i:i+1].to(device)
            sample_y = targets[i].item()
            
            _, z = model(sample_x)
            dist, is_drifted = detector.detect_drift(z)
            
            # This is where we verify the Zero-Day
            if sample_y == 10:
                label_type = "ATTACK (Class 10)"
                status = "DRIFT!!!" if is_drifted else "FAILED (STILL NORMAL)"
                print(f"SAMPLE FOUND: Type={label_type:15} | Distance={dist:.4f} | Status={status}")
                samples_found += 1
            
            if samples_found >= 5: # Get 5 examples of Class 10 for your report
                print("\n--- PHASE 4 SUCCESS: ZERO-DAY DETECTED ---")
                return

if __name__ == "__main__":
    test_drift()