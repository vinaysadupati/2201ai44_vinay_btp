import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

class IDS_Dataset(Dataset):
    def __init__(self, x_path, y_path, skip_class=None):
        self.X = np.load(x_path)
        self.y = np.load(y_path)
        
        if skip_class is not None:
            # Create a mask to remove the hidden attack
            mask = (self.y != skip_class)
            self.X = self.X[mask]
            self.y = self.y[mask]
            print(f"--- Data Loader: Hidden Class {skip_class}. Samples remaining: {len(self.y)} ---")

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x_sample = torch.from_numpy(self.X[idx]).float()
        y_sample = torch.tensor(self.y[idx]).long()
        return x_sample, y_sample

def get_dataloaders(train_x_path, train_y_path, test_x_path, test_y_path, batch_size=64, skip_class=None):
    # Hide the class in the training loader
    train_dataset = IDS_Dataset(train_x_path, train_y_path, skip_class=skip_class)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    test_dataset = IDS_Dataset(test_x_path, test_y_path, skip_class=skip_class)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader