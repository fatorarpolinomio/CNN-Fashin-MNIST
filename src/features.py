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

# Funções para criar datasets a partir de imagens e descritores HOG

def criar_datasets_hog(config, base_train, base_test, train_sub, val_sub):
    
    # Buscando hiperparâmetros do config.yaml
    args = (
        config["hog"]["orientations"],
        config["hog"]["pixels_per_cell"],
        config["hog"]["cells_per_block"]
    )

    # Definindo variáveis X de treino e teste, criando tensores a partir dos "numpy.ndarray"
    X_train = torch.from_numpy(extrair_hog(base_train.data.numpy(), *args))
    X_test = torch.from_numpy(extrair_hog(base_test.data.numpy(), *args))

    # Definindo variáveis y de treino e teste, convertendo "data" em tensores
    y_train = torch.as_tensor(base_train.targets)
    y_test = torch.as_tensor(base_test.targets)

    # índices da divisão da CNN
    tr, va = train_sub.indices, val_sub.indices

    # Retornando tupla
    return (TensorDataset(X_train[tr], y_train[tr]),
            TensorDataset(X_train[va], y_train[va]),
            TensorDataset(X_test, y_test))

def criar_dataset_teste_hog(config, base_test):
    p = config["hog"]
    X_test = torch.from_numpy(extrair_hog(
        base_test.data.numpy(), p["orientations"], p["pixels_per_cell"], p["cells_per_block"]))
    return TensorDataset(X_test, torch.as_tensor(base_test.targets))
