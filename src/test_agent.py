import torch
from model import AgenticLSTM
from data_loader import get_dataloaders
from agent_controller import AgenticController

def test_agent_performance():
    device = torch.device("cpu") # Using CPU for stability
    print("--- PHASE 5: AGENT BATCH ADAPTATION TEST ---")

    # 1. Load Model
    model = AgenticLSTM().to(device)
    model.load_state_dict(torch.load("../models/base_lstm.pth", map_location=device))
    model.eval()

    # 2. Load Full Data (To find Class 10 samples)
    _, test_loader = get_dataloaders(
        "../data/processed/X_train.npy", "../data/processed/y_train.npy",
        "../data/processed/X_test.npy", "../data/processed/y_test.npy",
        batch_size=1000, skip_class=None 
    )

    # 3. Collect a Mini-Batch of Class 10
    test_x, test_y = next(iter(test_loader))
    mask = (test_y == 10)
    batch_x = test_x[mask][:16].to(device)
    batch_y = test_y[mask][:16].to(device)

    if len(batch_x) < 1:
        print(" Error: No Class 10 samples found in this batch!")
        return

    # 4. Initial Check (Should fail)
    outputs, _ = model(batch_x[0:1])
    initial_pred = torch.argmax(outputs, dim=1).item()
    print(f"Initial Prediction for Class 10: {initial_pred} (Expected: 0 or 5)")

    # 5. Agent Adaptation
    agent = AgenticController(model)
    agent.adapt(batch_x, batch_y, epochs=30)

    # 6. Final Verification
    outputs, _ = model(batch_x[0:1])
    final_pred = torch.argmax(outputs, dim=1).item()
    print(f"Final Prediction for Class 10: {final_pred}")

    if final_pred == 10:
        print("\n PHASE 5 STATUS: SUCCESS!")
        print("The Agent successfully taught the model a new attack class.")
    else:
        print("\n PHASE 5 STATUS: FAILED. Try increasing epochs or Learning Rate.")

if __name__ == "__main__":
    test_agent_performance()