import torch
import numpy as np
from scipy.spatial.distance import cosine

class DriftDetector:
    def __init__(self, threshold=0.5):
        self.baseline_centroid = None
        self.threshold = threshold

    def calculate_baseline(self, model, train_loader, device):
        """Calculates the average 'thought' (latent vector) for Benign traffic."""
        model.eval()
        latent_vectors = []
        
        print("Calculating baseline latent space for Benign traffic...")
        with torch.no_grad():
            for data, target in train_loader:
                # We only want to learn what 'Benign' (Class 0) looks like
                benign_mask = (target == 0)
                if not benign_mask.any():
                    continue
                    
                data = data[benign_mask].to(device)
                _, z = model(data)
                latent_vectors.append(z.cpu().numpy())
        
        all_z = np.vstack(latent_vectors)
        self.baseline_centroid = np.mean(all_z, axis=0)
        print("Baseline Centroid calculated.")

    def detect_drift(self, current_z):
        """Measures how far the current traffic is from the baseline."""
        # current_z is the latent vector of new incoming traffic
        dist = cosine(self.baseline_centroid, current_z.detach().cpu().numpy().flatten())
        
        is_drifted = dist > self.threshold
        return dist, is_drifted