import torch
from src.model import AgenticLSTM
from src.data_loader import get_dataloaders
from sklearn.metrics import classification_report, accuracy_score
import numpy as np

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Data
    _, test_loader = get_dataloaders("data/processed/X_train.npy", "data/processed/y_train.npy", 
                                     "data/processed/X_test.npy", "data/processed/y_test.npy", batch_size=64, skip_class=10)

    # 2. Load Model
    model = AgenticLSTM().to(device)
    model.load_state_dict(torch.load("models/base_lstm.pth"))
    model.eval()

    all_preds = []
    all_targets = []

    print("Evaluating model...")
    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            outputs, _ = model(data)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(target.numpy())

    # 3. Print Results
    acc = accuracy_score(all_targets, all_preds)
    print(f"\nFinal Accuracy: {acc*100:.2f}%")
    # This shows performance for EVERY class (Benign, Bot, etc.)
    print("\nDetailed Report:")
    print(classification_report(all_targets, all_preds))

if __name__ == "__main__":
    evaluate()