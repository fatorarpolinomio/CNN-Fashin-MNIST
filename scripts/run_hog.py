"""
Trabalho de IA 2026 - Objetivo 2 (CNN com Fashion MNIST)

Integrantes:
    Lucas Neves Souza, Nro. USP: 15577627
    Willian Jefferson Farias, Nro. USP: 15642665

run_hog.py: executa a variação com descritor HOG como entrada da rede.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from torch import nn
import utils, dataset, model, train, evaluate, features

# 1) Configuração, seed (antes de criar o modelo) e pasta de saída
config = utils.load_config()
utils.fix_seed(config["seed"])
device = train.get_device_for_training()
saida = utils.create_output_dir("hog")

# 2) Dados
base_train, base_test = dataset.load_fashionMNIST(config["seed"])
train_sub, val_sub = dataset.split_train_val(base_train, config["seed"])
tr, va, te = features.criar_datasets_hog(config, base_train, base_test, train_sub, val_sub)
train_dl, val_dl, test_dl = dataset.create_dataloaders(config, tr, va, te)

# 3) Modelo no dispositivo, função de perda e otimizador
in_features = tr[0][0].shape[0] # tamanho do vetor HOG (324)
modelo = model.HogNetwork(in_features, config, num_classes=10).to(device)
loss_function = nn.CrossEntropyLoss()

optimizer = train.build_optimizer(modelo, config)

# 4) Pesos iniciais, antes de treinar
utils.save_weights(modelo, saida / utils.PESOS_INICIAIS_PT)

# 5) Treino
historico = train.model_training(
    modelo, train_dl, val_dl, test_dl,
    loss_function, optimizer, device, config
)

# 6) Saídas finais
utils.save_weights(modelo, saida / utils.PESOS_FINAIS_PT)  # já com os melhores pesos restaurados
utils.save_csv(historico, saida / utils.ERRO_POR_ITERACAO_CSV)
utils.save_json(
    {
        **config,
        "entrada": "hog",
        "in_features": in_features,
        "num_classes": 10,
        "dispositivo": str(device),
        "inicializacao": "padrão do PyTorch para Linear",
    },
    saida / utils.HIPERPARAMETROS_JSON,
)

# 7) Avaliação no teste com os pesos finais salvos (saidas_teste.csv e matriz_confusao.png)
# evaluate.avaliar_experimento(saida, device)
