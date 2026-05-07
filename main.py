import torch
import os
from src.model import AgenticLSTM
from src.data_loader import get_dataloaders
from src.drift_detector import DriftDetector
from src.agent_controller import AgenticController

def run_adaptive_system():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Initializing AISAF System on {device}...")

    # 1. Load Components
    train_loader, test_loader = get_dataloaders(
        "data/processed/X_train.npy", "data/processed/y_train.npy",
        "data/processed/X_test.npy", "data/processed/y_test.npy", batch_size=32
    )

    model = AgenticLSTM().to(device)
    model.load_state_dict(torch.load("models/base_lstm.pth"))
    
    detector = DriftDetector(threshold=0.25)
    detector.calculate_baseline(model, train_loader, device)
    
    agent = AgenticController(model, lr=0.001)

    # 2. Simulate Live Stream
    print("\n--- Starting Live Traffic Monitoring ---")
    correct_count = 0
    total_count = 0
    
    for batch_idx, (data, target) in enumerate(test_loader):
        data, target = data.to(device), target.to(device)
        
        # A. Get Prediction and Latent Vector
        with torch.no_grad():
            outputs, z = model(data)
            preds = torch.argmax(outputs, dim=1)
        
        # B. Check for Drift (using the first sample of the batch as a trigger)
        avg_z = torch.mean(z, dim=0) # Look at the batch average
        dist, is_drifted = detector.detect_drift(avg_z)
        
        # C. Evaluation
        batch_acc = (preds == target).sum().item() / len(target)
        
        # D. Agentic Decision Logic
        # If accuracy is dropping OR drift is high, adapt!
        if is_drifted or batch_acc < 0.85:
            print(f"Alert! Batch {batch_idx} | Drift Dist: {dist:.4f} | Acc: {batch_acc:.2f}")
            agent.adapt(data, target, epochs=3)
        
        total_count += len(target)
        correct_count += (preds == target).sum().item()

        if batch_idx % 10 == 0:
            print(f"Status: Processed {batch_idx} batches | Cumulative Acc: {correct_count/total_count:.4f}")
        
        if batch_idx > 100: # Let's just test the first 100 batches for now
            break

    print("\n--- Monitoring Session Finished ---")
    print(f"Final System Accuracy: {correct_count/total_count:.4f}")

if __name__ == "__main__":
    run_adaptive_system()