import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os

# Import the Brain and the Conveyor Belt from your src folder
from src.model import AgenticLSTM
from src.data_loader import get_dataloaders

# --- Configuration ---
X_TRAIN = "data/processed/X_train.npy"
Y_TRAIN = "data/processed/y_train.npy"
X_TEST = "data/processed/X_test.npy"
Y_TEST = "data/processed/y_test.npy"
MODEL_SAVE_PATH = "models/base_lstm.pth"

# Hyperparameters
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 5  # Start with 5 rounds of training

def train():
    # 1. Setup Device (Use GPU if available, else CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # 2. Load Data
    # We are hiding Class 10 from the model's training phase
    train_loader, test_loader = get_dataloaders(X_TRAIN, Y_TRAIN, X_TEST, Y_TEST, BATCH_SIZE, skip_class=10)
    # 3. Initialize Model, Loss, and Optimizer
    model = AgenticLSTM().to(device)
    criterion = nn.CrossEntropyLoss() # Standard for multiclass classification
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training Loop
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        # tqdm creates a nice progress bar in your terminal
        loop = tqdm(train_loader, leave=True)
        for batch_idx, (data, target) in enumerate(loop):
            data, target = data.to(device), target.to(device)

            # Zero the gradients
            optimizer.zero_grad()

            # Forward pass (Get prediction)
            outputs, _ = model(data)
            loss = criterion(outputs, target)

            # Backward pass (Calculate mistakes and update)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")
            loop.set_postfix(loss=loss.item())

    # 5. Save the trained weights
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"\n--- SUCCESS: Model saved to {MODEL_SAVE_PATH} ---")

if __name__ == "__main__":
    train()