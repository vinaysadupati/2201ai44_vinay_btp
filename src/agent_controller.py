import torch
import torch.optim as optim
import torch.nn as nn

class AgenticController:
    def __init__(self, model, lr=0.01): # Increased LR for faster BTP demo
        self.model = model
        self.lr = lr
        
    def adapt(self, drifted_data, labels, epochs=20):
        print(f"\n[AGENT] Starting Selective Adaptation on {len(drifted_data)} samples...")
        
        # 1. Freeze LSTM layers (Base Knowledge)
        for name, param in self.model.named_parameters():
            if "lstm" in name:
                param.requires_grad = False
            else:
                param.requires_grad = True 

        # 2. Setup Optimizer (Head only)
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        # 3. Training Loop
        self.model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs, _ = self.model(drifted_data)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 5 == 0:
                print(f"   > Epoch [{epoch+1}/{epochs}] | Loss: {loss.item():.4f}")
            
        self.model.eval()
        print("[AGENT] Adaptation Complete.\n")