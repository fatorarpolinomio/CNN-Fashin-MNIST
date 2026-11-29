"""
Trabalho de IA 2026 - Objetivo 2 (CNN com Fashion MNIST)

Integrantes:
    Lucas Neves Souza, Nro. USP: 15577627
    Willian Jefferson Farias, Nro. USP: 15642665

features.py: extração de características das imagens (descritor HOG, via scikit-image).
"""

# Imports necessários para o HOG
import numpy as np
from skimage.feature import hog
from tqdm import tqdm

# Imports necessários para transformar os vetores em datasets
import torch
from torch.utils.data import TensorDataset


def extrair_hog(images, orientations, pixels_per_cell, cells_per_block):
    """imagens: array (N, 28, 28). Devolve um array float32 (N, D), um vetor HOG por imagem."""
    vetores = [
        hog(img, orientations=orientations,
            pixels_per_cell=(pixels_per_cell, pixels_per_cell),
            cells_per_block=(cells_per_block, cells_per_block),
            feature_vector=True)
        for img in tqdm(images, desc="HOG")
    ]
    return np.stack(vetores).astype(np.float32)
