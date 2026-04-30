
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import inception_v3, Inception_V3_Weights
from torchvision.transforms import Resize, Normalize
import numpy as np
from scipy.linalg import sqrtm
from torchvision.transforms.functional import resize
from matplotlib.pyplot import imread


import time

class SIFID:
    def __init__(self, device='cuda'):
        self.device = device
        self.model = self.build_sifid_model().to(device)
        self.model.eval()

    def build_sifid_model(self):
        # Charge InceptionV3 complet
        full_model = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False, aux_logits=True)
        # Coupe le modèle avant le deuxième max pooling (avant Mixed_5b)
        layers = list(full_model.children())[:10]  # Jusqu'à Mixed_5b (inception5a dans certains cas)
        model = nn.Sequential(*layers)
        return model

    def extract_features(self, img: torch.Tensor) -> torch.Tensor:
        """
        img: (1, 3, H, W), normalisé entre [-1, 1]
        return: (N, D), avec N = H'*W' (patchs implicites), D = nombre de canaux
        """
        if img.shape[1] == 1:
            img = img.repeat(1, 3, 1, 1)  # Convert grayscale to RGB

        img = F.interpolate(img, size=(299, 299), mode='bilinear', align_corners=False)
        img = F.normalize(img)

        
        feats = self.model(img.to(self.device))  # (1, C, H', W')
        feats = feats.squeeze(0).permute(1, 2, 0).reshape(-1, feats.shape[1])  # (N, D)
            
        return feats  # sur GPU

    def compute_covariance(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu = feats.mean(dim=0)
        centered = feats - mu
        cov = centered.T @ centered / (feats.shape[0] - 1)
        return mu, cov

    def sqrtm_torch(self, mat: torch.Tensor, eps=1e-4) -> torch.Tensor:

        U, S, Vh = torch.linalg.svd(mat)
        return (U * S.clamp(min=eps).sqrt()) @ Vh

    def compute_fid(self, mu1, cov1, mu2, cov2, eps=1e-3):
        diffmu = mu1 - mu2
        return diffmu.dot(diffmu) + F.mse_loss(cov1, cov2)

    def compute_sifid(self, real_img: torch.Tensor, gen_img: torch.Tensor) -> float:
        feats_real = self.extract_features(real_img)
        feats_gen = self.extract_features(gen_img)

        mu1, cov1 = self.compute_covariance(feats_real)
        mu2, cov2 = self.compute_covariance(feats_gen)

        return self.compute_fid(mu1, cov1, mu2, cov2)

import os
if __name__ == "__main__":
    
    sifid = SIFID(device='cuda' if torch.cuda.is_available() else 'cpu')
    
    
    real_path = 'balloons.png'
    
    dict_nb_images = {
        'sifid': 0,
        'assign': 0,
        'closest': 0,
        'no-reconstruction': 0,
        'default': 0,
    }
    
   
    for key in dict_nb_images.keys():
        dict_nb_images[key] = len([f for f in os.listdir(key) if f.endswith('_sampled.png')])
        
    print("Nombre d'images pour chaque catégorie:")
    for key, value in dict_nb_images.items():
        print(f"{key}: {value}")
    
    dict = {
        'sifid': [],
        'assign': [],
        'closest': [],
        'no-reconstruction': [],
        'default': [],
    }
    
    
    for key in dict.keys():
        for i in range(dict_nb_images[key]):
            start_time = time.time()
            fake_img = imread(f'{key}/s{i}_sampled.png')
            real_img = imread(real_path)
            
            sifid_score = sifid.compute_sifid(
                torch.tensor(fake_img).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
                torch.tensor(real_img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            )
            
            end_time = time.time()
            print(f"({key}) SIFID Score for image {i}: {sifid_score.item()} (Time: {end_time - start_time:.4f} seconds)")
            
            dict[key].append(sifid_score.item())
            
    print(dict)
    
    for key in dict.keys():
        print(f"{key}: {np.mean(dict[key]):.4f} ± {np.std(dict[key]):.4f}")
    
    
    
    
    
