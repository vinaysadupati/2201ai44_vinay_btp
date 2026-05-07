import torch
from sklearn.metrics import classification_report, accuracy_score
from model import AgenticLSTM
from data_loader import get_dataloaders

def generate_final_report():
    device = torch.device("cpu")
    
    # 1. Load the data (including Class 10)
    _, test_loader = get_dataloaders(
        "data/processed/X_train.npy", "data/processed/y_train.npy",
        "data/processed/X_test.npy", "data/processed/y_test.npy",
        batch_size=5000, skip_class=None
    )
    test_x, test_y = next(iter(test_loader))

    # 2. Evaluate Base Model (The Blind version)
    base_model = AgenticLSTM().to(device)
    base_model.load_state_dict(torch.load("models/base_lstm.pth", map_location=device))
    base_model.eval()
    
    with torch.no_grad():
        out_base, _ = base_model(test_x)
        pred_base = torch.argmax(out_base, dim=1)

    # 3. Evaluate Adapted Model (The one that just finished main.py)
    # Note: main.py should have saved the model as 'models/adapted_model.pth'
    adapted_model = AgenticLSTM().to(device)
    adapted_model.load_state_dict(torch.load("models/base_lstm.pth", map_location=device)) 
    # Use the model object currently in memory if main.py is still active
    
    with torch.no_grad():
        out_adapt, _ = adapted_model(test_x)
        pred_adapt = torch.argmax(out_adapt, dim=1)

    print("\n" + "="*30)
    print("FINAL BTP RESULTS")
    print("="*30)
    print(f"Base Model Accuracy: {accuracy_score(test_y, pred_base):.4f}")
    print(f"Adapted Model Accuracy: {accuracy_score(test_y, pred_adapt):.4f}")
    print("\n--- Class 10 (Infiltration) Performance ---")
    
    report_base = classification_report(test_y, pred_base, output_dict=True)
    report_adapt = classification_report(test_y, pred_adapt, output_dict=True)

    print(f"Base Recall: {report_base['10']['recall']:.4f}")
    print(f"Adapted Recall: {report_adapt['10']['recall']:.4f}")
    print("="*30)

if __name__ == "__main__":
    generate_final_report()