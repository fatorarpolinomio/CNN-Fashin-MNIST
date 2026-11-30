# Trabalho de IA 2026: Objetivo 2 (CNN com Fashion MNIST)

## Descrição

Implementação de uma Convolutional Neural Network (CNN) em PyTorch para classificação do conjunto Fashion MNIST, com duas tarefas:

- **Multiclasse:** reconhecimento das 10 classes.
- **Binária:** reconhecimento de duas classes (par configurável em `config.yaml`).

Também há uma variação com descritor HOG (extraído com scikit-image) como entrada da rede.

## Requisitos

- Python 3.10 ou 3.11
- Dependências listadas em `requirements.txt`

## Instalação

```bash
python -m venv .venv             # Se não funcionar, tente usar "python3" no lugar de python
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Como executar

```bash
python scripts/run_multiclass.py   # tarefa multiclasse
python scripts/run_binary.py       # tarefa binária
python scripts/run_hog.py          # variação com HOG
```

Os hiperparâmetros (taxa de aprendizado, épocas, batch size, otimizador, classes do teste binário) ficam em `config.yaml`. O Fashion MNIST é baixado automaticamente em `data/` na primeira execução.

## Como testar

```bash
python tests/test_binario.py
python tests/test_utils.py
python tests/test_evaluate.py
```

Execute sempre a partir da raiz do projeto.

## Estrutura do projeto

```text
src/        código principal (dataset, features, model, train, evaluate, utils)
scripts/    scripts de execução de cada experimento
outputs/    arquivos de saída de cada experimento
docs/       checklists e justificativas das escolhas
video/      roteiro do vídeo 2
tests/      testes automáticos do filtro de classes
```

## Arquivos de saída

Cada experimento gera, em `outputs/<experimento>/`:

- `hiperparametros.json`: hiperparâmetros da arquitetura e da inicialização
- `pesos_iniciais.pt`: pesos antes do treinamento
- `pesos_finais.pt`: pesos após o treinamento
- `erro_por_iteracao.csv`: erro a cada iteração/época
- `saidas_teste.csv`: saídas da rede para cada dado de teste
- `matriz_confusao.png`: matriz de confusão do teste

## Resultados Finais

Todos os valores abaixo foram medidos no conjunto de teste oficial do Fashion MNIST, com seed 42, pelo `src/evaluate.py`, a partir do `pesos_finais.pt` de cada experimento. Precisão, recall e F1 são médias macro. A configuração usada em cada experimento está em `outputs/<experimento>/hiperparametros.json`.

### Multiclasse (10 classes): pixels brutos e HOG

Conjunto de teste: 10.000 imagens, 1.000 por classe.

| Entrada | Acurácia | Precisão | Recall | F1 |
|---------|----------|----------|--------|----|
| Pixels brutos | **91,72%** | 0,9172 | 0,9172 | 0,9168 |
| HOG | **89,51%** | 0,8970 | 0,8951 | 0,8957 |

Desempenho por classe:

| Classe | Prec. | Rec. | F1 | Prec. (HOG) | Rec. (HOG) | F1 (HOG) |
|--------|-------|------|----|-------------|------------|----------|
| T-shirt/top | 0,8605 | 0,8760 | 0,8682 | 0,8745 | 0,8360 | 0,8548 |
| Trouser | 0,9990 | 0,9810 | 0,9899 | 0,9868 | 0,9690 | 0,9778 |
| Pullover | 0,8368 | 0,9130 | 0,8733 | 0,8297 | 0,8430 | 0,8363 |
| Dress | 0,9178 | 0,9270 | 0,9224 | 0,8841 | 0,9080 | 0,8959 |
| Coat | 0,8786 | 0,8610 | 0,8697 | 0,8556 | 0,8060 | 0,8301 |
| Sandal | 0,9799 | 0,9760 | 0,9780 | 0,9555 | 0,9670 | 0,9612 |
| Shirt | 0,7790 | 0,7190 | 0,7478 | 0,6950 | 0,7520 | 0,7224 |
| Sneaker | 0,9493 | 0,9740 | 0,9615 | 0,9264 | 0,9570 | 0,9415 |
| Bag | 0,9919 | 0,9840 | 0,9880 | 0,9869 | 0,9790 | 0,9829 |
| Ankle boot | 0,9786 | 0,9610 | 0,9697 | 0,9749 | 0,9340 | 0,9540 |

Erro mais frequente: com pixels brutos, `Shirt` previsto como `T-shirt/top` (112 exemplos); com HOG, `T-shirt/top` previsto como `Shirt` (118 exemplos).

### Binária (pares de classes)

Conjunto de teste: 2.000 imagens por par, 1.000 por classe. O erro mais frequente é indicado como classe real → classe prevista (número de exemplos).

| Par (classe 0 × classe 1) | Acurácia | Precisão | Recall | F1 | Erro mais frequente |
|---------------------------|----------|----------|--------|----|---------------------|
| Sneaker × Sandal | **98,70%** | 0,9870 | 0,9870 | 0,9870 | Sneaker → Sandal (13) |
| Dress × Coat | **97,20%** | 0,9721 | 0,9720 | 0,9720 | Dress → Coat (34) |
| Pullover × Shirt | **91,95%** | 0,9196 | 0,9195 | 0,9195 | Pullover → Shirt (87) |
| T-shirt/top × Shirt | **88,60%** | 0,8862 | 0,8860 | 0,8860 | T-shirt/top → Shirt (125) |

### Observações

- Nas 10 classes, `Shirt` é a mais difícil nas duas entradas (F1 de 0,7478 com pixels brutos e 0,7224 com HOG), e o erro mais frequente sempre envolve `T-shirt/top`.
- A entrada com pixels brutos superou a do HOG em 2,21 pontos percentuais de acurácia (91,72% contra 89,51%).
- Na tarefa binária, os dois pares com `Shirt` têm as menores acurácias (88,60% e 91,95%), e `Sneaker × Sandal` e `Dress × Coat` ficam acima de 97%.

Para reproduzir os números sem treinar de novo:

```bash
python src/evaluate.py --todos
```

## Contribuidores

- 15577627 – Lucas Neves Souza
- 15642665 – Willian Jefferson Sousa Farias

<a href="https://github.com/fatorarpolinomio/CNN-Fashin-MNIST/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=fatorarpolinomio/CNN-Fashin-MNIST" alt="CNN-Fashin-MNIST contributors" />
</a>

## Referências

- scikit-image: van der Walt et al. (2014). https://doi.org/10.7717/peerj.453
- PyTorch: https://pytorch.org
- Fashion MNIST: Xiao et al. (2017). https://github.com/zalandoresearch/fashion-mnist
