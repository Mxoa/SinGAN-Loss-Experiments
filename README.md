# SinGAN-Alternative-Losses

This project explores alternative loss functions for **SinGAN** (Single Image Generative Adversarial Network), investigating whether simpler or non-adversarial methods can achieve similar results to the official WGAN-GP implementation.

Note: This readme is part of the project report

## Overview
SinGAN is a multi-scale generative model that learns from a single natural image. It uses a hierarchy of GANs, where each level captures details at a specific scale. This repository contains experiments that replace or modify the standard **Adversarial Loss** and **Reconstruction Loss**.

## Experiments
We implemented and compared five distinct training configurations:

### 1. Default (Official)
The baseline using the official WGAN-GP (Wasserstein GAN with Gradient Penalty) and a Reconstruction Loss (MSE).

### 2. No-Reconstruction Loss (`No-rec`)
Testing the impact of removing the MSE loss. We found that while the model generates varied structures, it struggles significantly to replicate the original color distribution.

### 3. Patch Nearest Neighbor (`Closest`)
A non-adversarial approach that minimizes the distance between generated patches and their **closest neighbor** in the real image using cosine similarity.
* **Result:** Suffers from "mode collapse" within a single image; the model only learns a few dominant patches.

### 4. Patch Transport (`Transport`)
To solve the "Closest" issue, we used the **Hungarian Algorithm** to ensure a one-to-one mapping between generated and real patches.
* **Challenge:** Computational complexity is $O(N^6)$. We introduced a **stride (step)** between patches to maintain training speed.
* **Result:** High visual quality, though slightly blurrier than the GAN version due to the patch striding.

### 5. SIFID Loss
Using the **Single Image Fréchet Inception Distance** directly as a loss function.
* **Method:** Features are extracted from an InceptionV3 intermediate layer to compare patch distributions.
* **Regularization:** We added $\varepsilon I$ to the covariance matrices to stabilize the SVD decomposition during backpropagation.

## Results & Metrics

### Qualitative Comparison
The model was trained on the "Balloons" dataset for 3000 epochs across 6 scales.

| Method | Fixed Noise (Reconstruction) | Random Generations |
| :--- | :--- | :--- |
| **Default** | Near perfect | High realism |
| **Transport** | Blurred | Good structure, soft focus |
| **SIFID** | Identifiable shapes | Color/Detail artifacts |
| **Closest** | Dark/Repetitive | Poor diversity |



### Quantitative Analysis
We evaluated 200 samples per method using **SIFID** (Realism) and **Diversity Score** (Pixel variance).

| Method | SIFID (Lower is better) | Diversity (Higher is better) |
| :--- | :---: | :---: |
| **Default** | **0.1824** | 0.6253 |
| **SIFID** | 0.3110 | 0.7345 |
| **Transport** | 0.7329 | 0.4470 |
| **No-rec** | 1.1640 | **1.0675** |
| **Closest** | 4.7542 | 0.0382 |

## Conclusions
While the original WGAN-GP remains the most effective, the **Transport Loss** shows great potential as a deterministic alternative if optimized for higher resolutions. The **SIFID Loss** provides an interesting mathematical alternative but faces numerical stability challenges during backpropagation.


### 📝 References
* Rott Shaham, T., Dekel, T., & Michaeli, T. (2019). *SinGAN: Learning a Generative Model from a Single Natural Image.*
* Heusel et al. (2017). *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID).*