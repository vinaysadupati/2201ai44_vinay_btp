import torch
# Since test_phase1.py and model.py are in the SAME folder, 
# we just say "from model" instead of "from src.model"
from model import AgenticLSTM

print("--- PHASE 1 CHECK START ---")

# 1. Create fake network data: 1 batch, 10 packets (Time steps), 32 features
fake_data = torch.randn(1, 10, 32)

# 2. Initialize the model
model = AgenticLSTM()

# 3. Pass data through the "Brain"
logits, z = model(fake_data)

print(f"Prediction shape: {logits.shape}")  # Expecting [1, 13]
print(f"Latent thought shape: {z.shape}")   # Expecting [1, 32]
print("--- PHASE 1 CHECK SUCCESSFUL ---")