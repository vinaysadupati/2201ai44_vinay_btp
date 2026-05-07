import torch
import torch.nn as nn

# This is our "Brain" class. 
# It inherits from nn.Module, which is the base for all neural networks in PyTorch.
class AgenticLSTM(nn.Module):
    def __init__(self, input_size=32, hidden_size=64, num_layers=2, num_classes=13):
        super(AgenticLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # 1. THE LSTM LAYER: 
        # This looks at the sequence of 10 packets to find patterns.
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        
        # 2. THE LATENT LAYER: 
        # This is the "Internal Thought" of the model. 
        # We will watch this later to detect "Drift" (new attacks).
        self.latent_layer = nn.Linear(hidden_size, 32) 
        
        # 3. THE CLASSIFIER: 
        # This takes the "Thought" and decides: "Is this a Bot or Benign?"
        self.classifier = nn.Linear(32, num_classes)
        
        # ReLU is an activation function that helps the model learn complex patterns.
        self.relu = nn.ReLU()

    def forward(self, x):
        # x is our input (Batch of packets)
        
        # Step A: Initialize the memory of the LSTM (set to zeros)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Step B: Pass the packets through the LSTM
        # 'out' contains the patterns found in the sequences
        out, _ = self.lstm(x, (h0, c0))
        
        # Step C: Take only the result of the VERY LAST packet in the 10-packet window
        last_step_out = out[:, -1, :]
        
        # Step D: Create the "Latent Space" (The Z-vector)
        z = self.relu(self.latent_layer(last_step_out))
        
        # Step E: Make the final prediction (Logits)
        logits = self.classifier(z)
        
        # We return BOTH the prediction and the internal thought (z)
        return logits, z