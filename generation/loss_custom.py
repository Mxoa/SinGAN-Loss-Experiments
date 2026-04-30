

from torchvision.models import inception_v3
import torch.nn.functional as F
import torch

def sifid_loss(fake, real):
    # Suppose qu'ils sont [B,C,H,W], normalisés entre -1 et 1
    # Redimensionne et normalise pour Inception
    fake = F.interpolate(fake, size=(299, 299), mode='bilinear', align_corners=False)
    real = F.interpolate(real, size=(299, 299), mode='bilinear', align_corners=False)

    inception = inception_v3(pretrained=True, transform_input=False).eval().to(fake.device)
    with torch.no_grad():
        feat_fake = inception(fake).detach()
        feat_real = inception(real).detach()

    # FID (version simplifiée)
    return F.mse_loss(feat_fake, feat_real)


def sifid_loss_2(fake, real):
    # Suppose qu'ils sont [B,C,H,W], normalisés entre -1 et 1
    # Redimensionne et normalise pour Inception
    fake = F.interpolate(fake, size=(299, 299), mode='bilinear', align_corners=False)
    real = F.interpolate(real, size=(299, 299), mode='bilinear', align_corners=False)

    inception = inception_v3(pretrained=True, transform_input=False).eval().to(fake.device)
    with torch.no_grad():
        feat_fake = inception(fake).detach()
        feat_real = inception(real).detach()
        
    
    print("Inception features:")
    print("feat_fake.shape:", feat_fake.shape)
    print("feat_real.shape:", feat_real.shape)

    # FID (version simplifiée)
    # Calculate mean and covariance for fake features
    mean_fake = torch.mean(feat_fake, dim=1)
    cov_fake = torch.cov(feat_fake)

    # Calculate mean and covariance for real features
    mean_real = torch.mean(feat_real, dim=1)
    cov_real = torch.cov(feat_real)
    
    print("Means and covariances:")
    print("mean_fake.shape:", mean_fake.shape)
    print("mean_real.shape:", mean_real.shape)
    print("cov_fake.shape:\n", cov_fake)
    print("cov_real.shape:\n", cov_real)
    

    # Compare means and covariances using MSE loss
    mean_loss = F.mse_loss(mean_fake, mean_real)
    cov_loss = F.mse_loss(cov_fake, cov_real)
    
    print("Losses:")
    print("mean_loss:", mean_loss.item())
    print("cov_loss:", cov_loss.item())
    # Combine the losses

    return mean_loss + cov_loss

def sifid_loss_3(fake, real):
    # Suppose qu'ils sont [B,C,H,W], normalisés entre -1 et 1
    # Redimensionne et normalise pour Inception
    fake = F.interpolate(fake, size=(299, 299), mode='bilinear', align_corners=False)
    real = F.interpolate(real, size=(299, 299), mode='bilinear', align_corners=False)

    patch_size = 11  # Example patch size
    stride = 64      # Example stride
    fake_patches = fake.unfold(2, patch_size, stride).unfold(3, patch_size, stride)
    real_patches = real.unfold(2, patch_size, stride).unfold(3, patch_size, stride)

    fake_patches = fake_patches.contiguous().view(-1, fake.size(1), patch_size, patch_size)
    real_patches = real_patches.contiguous().view(-1, real.size(1), patch_size, patch_size)

    fake_patches = F.interpolate(fake_patches, size=(299, 299), mode='bilinear', align_corners=False)
    real_patches = F.interpolate(real_patches, size=(299, 299), mode='bilinear', align_corners=False)

    inception = inception_v3(pretrained=True, transform_input=False).eval().to(fake.device)
    
    with torch.no_grad():
        feat_fake_patches = inception(fake_patches).detach()
        feat_real_patches = inception(real_patches).detach()

    # Calculate mean and covariance for fake patches
    mean_fake = torch.mean(feat_fake_patches, dim=0)
    cov_fake = torch.cov(feat_fake_patches.T)

    # Calculate mean and covariance for real patches
    mean_real = torch.mean(feat_real_patches, dim=0)
    cov_real = torch.cov(feat_real_patches.T)

    # Compare means and covariances using MSE loss
    mean_loss = F.mse_loss(mean_fake, mean_real)
    cov_loss = F.mse_loss(cov_fake, cov_real)

    # Combine the losses
    return mean_loss + cov_loss