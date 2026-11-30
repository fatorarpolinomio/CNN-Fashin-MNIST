"""
Trabalho de IA 2026 - Objetivo 2 (CNN com Fashion MNIST)

Integrantes:
    Lucas Neves Souza, Nro. USP: 15577627
    Willian Jefferson Farias, Nro. USP: 15642665

model.py: arquitetura da CNN (camadas de convolução e pooling, camadas densas e camada de saída).
"""

import torch
from torch import nn

# Definindo nossa rede neural e inicializando as suas camadas em __init__
# Um bloco é um conjunto de camadas aplicadas em sequência
class NeuralNetwork(nn.Module):
    def __init__(self, config, num_classes=10): # <- Parametrizável (padrão 10, mas aceita 2)
        super().__init__()

        # Buscando os hiperparâmetros definidos no config.yaml
        cfg = config["modelo"]
        f1 = cfg["filtros_bloco1"] # Quantidade de filtros do primeiro bloco
        f2 = cfg["filtros_bloco2"] # Quantidade de filtros do segundo bloco
        n_densa = cfg["neuronios_densa"] # Quantidade de neurônios da camada densa
        n_blocos = cfg.get("num_blocos", 2) # Quantidade de blocos de convolução + pooling (1, 2 ou 3)


        self.bloco1 = nn.Sequential(

            # Formato de entrada: 1 x 28 x 28
            # Aplicando convolução 2D sobre as entradas. Saída: f1 x 28 x 28
            nn.Conv2d(
                in_channels=1, # As imagens de entrada do Fashion-MNIST estão em escala de cinza (1 único canal de intensidade)
                out_channels=f1, # quantos kernels queremos utilizar
                kernel_size=(3, 3), # tamanho do kernel (3x3)
                stride=1, # o kernel se desloca de um em um pixel
                padding=1 # borda de 1 pixel com zeros ao redor da imagem
            ),

            # Função de ativação
            nn.ReLU(),

            # MaxPool2D, reduzindo o tamanho dos tensores de saída. Saída: f1 x 13 x 13
            nn.MaxPool2d(kernel_size=3, stride=2)
        )
        self.bloco2 = (nn.Sequential(

            # Formato de entrada: f1 x 13 x 13
            # Aplicando convolução 2D sobre as saídas do bloco anterior. Saída: f2 x 13 x 13
            nn.Conv2d(
                in_channels=f1, # número de canais de saída do bloco anterior,
                out_channels=f2, # número de kernels desta convolução
                kernel_size=(3, 3), # tamanho do kernel (3x3)
                stride=1,
                padding=1
            ),

            # Função de ativação
            nn.ReLU(),

            # MaxPool2D, reduzindo o tamanho dos tensores de saída. Saída: f2 x 6 x 6
            nn.MaxPool2d(kernel_size=3, stride=2)
        ) if n_blocos >= 2 else nn.Identity())

        # Bloco 3 (só existe se num_blocos = 3): convolução f2 -> f2 filtros, ReLU e pooling
        self.bloco3 = (nn.Sequential(
            nn.Conv2d(in_channels=f2, out_channels=f2, kernel_size=(3, 3), stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2)
        ) if n_blocos >= 3 else nn.Identity())

        # Tamanho do vetor que entra na camada densa, calculado passando uma imagem de zeros pelos blocos
        with torch.no_grad():
            n_flat = self.bloco3(self.bloco2(self.bloco1(torch.zeros(1, 1, 28, 28)))).numel()
    
        self.classificador = nn.Sequential(

            # Formato de entrada: f2 x 6 x 6
            # Camada para achatar os tensores em uma única dimensão. Saída: f2 x 6 x 6 = número inteiro
            nn.Flatten(),

            # Camada densa para calcular logits
            # 1ª camada densa (oculta). Saída: n_densa
            nn.Linear(in_features=n_flat, out_features=n_densa, bias=True), # n_flat depende de num_blocos, do kernel, do padding e do pooling
            # Função de ativação
            nn.ReLU(),

            # 2ª camada densa (saída parametrizável). Saída: num_classes
            nn.Linear(in_features=n_densa, out_features=num_classes, bias=True)
        )


    def forward(self, x):
        saida_bloco1 = self.bloco1(x)
        saida_bloco2 = self.bloco2(saida_bloco1)
        saida_bloco3 = self.bloco3(saida_bloco2)
        saida = self.classificador(saida_bloco3)
        return saida

# Definindo a rede neural para o HOG
class HogNetwork(nn.Module):
    def __init__(self, in_features, config, num_classes=10):
        super().__init__()
        n1, n2 = config["hog"]["neuronios"]
        self.rede = nn.Sequential(
            nn.Linear(in_features, n1),
            nn.ReLU(),
            nn.Linear(n1, n2),
            nn.ReLU(),
            nn.Linear(n2, num_classes), # logits, sem softmax (igual à CNN)
        )

    def forward(self, x):
        return self.rede(x) # x: (N, D)
