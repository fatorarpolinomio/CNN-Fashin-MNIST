# Justificativas

Trabalho de IA 2026 - Objetivo 2 (CNN com Fashion MNIST)

## Integrantes:
- Lucas Neves Souza, Nro. USP: 15577627
- Willian Jefferson Farias, Nro. USP: 15642665

## Parâmetros do HOG e tentativas (variação com HOG)

Aqui ficam as escolhas do descritor HOG (orientações, pixels por célula e células por bloco) e do tamanho das camadas densas, junto com o registro das tentativas que levaram à configuração final e a comparação com a CNN que usa a imagem bruta. Os valores estão no `config.yaml`, no bloco `hog`. Os hiperparâmetros de treino são os mesmos da CNN, e o procedimento que levou a eles está em `justificativas - multiclasse.md`.

### 1. Como os parâmetros são determinados

- **Em arquivo de configuração, não no código dos scripts:** os parâmetros do HOG (`orientations`, `pixels_per_cell`, `cells_per_block`) e o tamanho das camadas densas (`neuronios`) ficam no bloco `hog` do `config.yaml`. `pixels_per_cell` e `cells_per_block` são números inteiros, e o código os converte em tuplas quadradas (por exemplo, 4 vira `(4, 4)`).
- **Extração uma única vez, antes do treino:** `features.extrair_hog` chama `skimage.feature.hog` (scikit-image) com `feature_vector=True` para as 70.000 imagens e devolve um vetor por imagem. Os vetores viram `TensorDataset` em `features.criar_datasets_hog`. A normalização dos blocos é a padrão da função (`L2-Hys`). As imagens usadas são as brutas (pixels de 0 a 255), e não as normalizadas para [-1, 1], porque o HOG já normaliza por conta própria.
- **Mesma divisão de dados da CNN:** a divisão treino/validação reaproveita os índices do `random_split` com seed 42, então HOG e CNN são comparados nos mesmos exemplos (50.000 de treino, 10.000 de validação e 10.000 de teste).
- **Modelo:** `HogNetwork` (em `src/model.py`) tem duas camadas densas escondidas com ReLU (tamanhos de `hog.neuronios`) e uma camada de saída com 10 logits. Não há convolução, pooling nem `Flatten`. O `in_features` não é escrito à mão: vem do tamanho do vetor HOG calculado em `run_hog.py`.
- **Hiperparâmetros de treino:** vêm dos mesmos blocos `treino`, `parada` e `dados` do `config.yaml`, valores finais da CNN (adam, lr 0.001, teto de 20 épocas, lote 64, parada antecipada com `patience = 3` e `delta = 0`). Não foram ajustados para o HOG.
- **Registro:** `run_hog.py` grava em `outputs/hog/` os arquivos `hiperparametros.json` (com `"entrada": "hog"` e `"in_features"`), `pesos_iniciais.pt`, `pesos_finais.pt`, `erro_por_iteracao.csv`, `saidas_teste.csv` e `matriz_confusao.png`. O `evaluate.py` usa esse JSON para reconstruir a `HogNetwork` e os vetores de teste, por isso a avaliação reproduz o que foi treinado mesmo que o `config.yaml` mude depois.

### 2. Quais parâmetros podem ser variados

| Parâmetro | Onde alterar | Valor base (H0) | Valores testados | Valor final |
|-----------|--------------|-----------------|------------------|-------------|
| Orientações | `config.yaml`: `hog.orientations` | 9 | 9, 12, 15 | 12 |
| Pixels por célula | `config.yaml`: `hog.pixels_per_cell` | 7 | 4, 7, 9, 11, 14 (2 não concluído) | 4 |
| Células por bloco | `config.yaml`: `hog.cells_per_block` | 2 | 2, 3 | 2 |
| Neurônios das camadas densas | `config.yaml`: `hog.neuronios` | [256, 128] | [256, 128], [512, 256] | [256, 128] |
| Normalização dos blocos | argumento padrão de `skimage.feature.hog` | L2-Hys | não variada | L2-Hys |
| Número de camadas densas escondidas | `src/model.py` (código) | 2 | não variado | 2 |
| Otimizador, taxa de aprendizado, teto de épocas, lote e parada antecipada | `config.yaml`: `treino`, `dados` e `parada` | valores finais da CNN | não variados | adam, 0.001, 20, 64, `patience` 3 e `delta` 0 |
| Seed | `config.yaml`: `seed` | 42 | fixa, para reprodutibilidade | 42 |

O tamanho do vetor HOG segue de `orientations`, `pixels_per_cell` e `cells_per_block`. Para imagens 28x28, o número de células por lado é `28 // pixels_per_cell`, o número de blocos por lado é esse valor menos `cells_per_block` mais 1, e o vetor tem `blocos² x cells_per_block² x orientations` valores. O caso base tem 4x4 células, 3x3 blocos e 9 x (2·2·9) = 324 valores.

### 3. Procedimento de exploração dos valores

#### Metodologia

- **Dados:** treino 50.000, validação 10.000 e teste 10.000 (o teste é o conjunto oficial; treino e validação vêm do `random_split` com seed 42), os mesmos da CNN.
- **Critério de escolha: validação.** Cada tentativa registra a perda e a acurácia de **validação da melhor época**, que é a época cujos pesos a parada antecipada restaura (a de menor perda de validação). A acurácia de teste aparece nas tabelas só para informação, e escolher pelo teste o faria parte do ajuste. Como o critério da melhor época é a perda, ela nem sempre coincide com a maior acurácia: na configuração final, a época 6 tem acurácia de validação de 90,18%, maior que a da época 3 (89,83%), mas perda maior (0,2905 contra 0,2795).
- **Uma mudança por vez** em relação à base de cada rodada, para saber o que causou cada diferença.
- **Empate técnico:** diferença de acurácia de validação menor que 0,3 ponto percentual (aproximadamente o erro-padrão da acurácia com 10.000 exemplos e acurácia entre 87% e 90%). Nesse caso, vale a menor perda de validação **se o custo (tamanho do vetor ou do modelo) crescer pouco**. Se o custo crescer de forma desproporcional, vale a configuração mais simples.
- **Uma execução por tentativa, seed 42.** Diferenças pequenas podem ser efeito da inicialização e da ordem dos lotes, não da mudança testada.
- **Parada antecipada:** `patience = 3` e `delta = 0`, como na CNN. O treino para quando a perda de validação não melhora por 3 épocas seguidas, e os pesos da melhor época são restaurados. Por isso `epocas` funciona como um teto.
- **Ponto de partida (H0):** orientations 9, pixels_per_cell 7, cells_per_block 2 e neurônios [256, 128]. São valores de partida, e não um resultado de busca prévia.

#### Ordem das rodadas

A melhor configuração de cada rodada vira a base da rodada seguinte.

| Rodada | O que varia | Base |
|--------|-------------|------|
| A | orientações | H0 (configuração inicial) |
| B | pixels por célula | melhor da Rodada A (H1) |
| C | células por bloco | melhor da Rodada B (H6) |
| D | neurônios das camadas densas | melhor da Rodada C (H6) |

#### Como ler as tabelas

- **Vetor:** número de valores do vetor HOG de cada imagem (`in_features` da primeira camada densa).
- **Épocas (rodadas / melhor):** quantas épocas o treino executou (menos que o teto de 20 se a parada antecipada atuou) e qual época teve a menor perda de validação, cujos pesos foram mantidos.
- **Acur. val. e Perda val.:** valores de validação da melhor época. A **Acur. teste** é só informativa.
- **Δ val. (pp):** acurácia de validação da tentativa menos a da base da rodada, em pontos percentuais. Valor entre -0,3 e +0,3 é empate técnico.
- **Decisão:** `Base`, `Escolhida`, `Descartada` ou `Empate` (nesse caso, vale a regra de desempate da metodologia).

#### Rodada A: orientações

| ID | Alteração | Vetor | Épocas (rodadas / melhor) | Acur. val. | Perda val. | Δ val. (pp) | Acur. teste | Decisão |
|----|-----------|-------|---------------------------|------------|------------|-------------|-------------|---------|
| H0 | **Base inicial:** orientations 9, pixels_per_cell 7, cells_per_block 2, neurônios [256, 128] | 324 | 15 / 12 | 87,29% | 0,3527 | - | 86,11% | Base |
| H1 | **orientations** 9 → 12 | 432 | 12 / 9 | 87,15% | 0,3432 | -0,14 | 87,28% | Escolhida |
| H2 | **orientations** 9 → 15 | 540 | 12 / 9 | 87,25% | 0,3512 | -0,04 | 87,14% | Descartada |

H0, H1 e H2 estão em empate técnico na acurácia de validação. Escolhemos H1 pela menor perda de validação (0,3432 contra 0,3527 e 0,3512), com custo modesto: o vetor passa de 324 para 432 valores e o modelo, de 117.386 para 145.034 parâmetros. H2 não traz ganho e tem o vetor maior (540 valores).

**Escolha da rodada (base da Rodada B):** H1

#### Rodada B: pixels por célula

Com orientations 12. Os valores 9 e 11 não dividem 28: as células cobrem 27 e 22 pixels por lado, respectivamente, e o restante da imagem fica de fora. Os valores 11 e 14 geram 2x2 células, ou seja, um único bloco e um vetor de 48 valores.

| ID | Alteração | Vetor | Épocas (rodadas / melhor) | Acur. val. | Perda val. | Δ val. (pp) | Acur. teste | Decisão |
|----|-----------|-------|---------------------------|------------|------------|-------------|-------------|---------|
| H1 | **Base:** melhor da Rodada A (H1) | 432 | 12 / 9 | 87,15% | 0,3432 | - | 87,28% | Base |
| H3 | **pixels_per_cell** 7 → 9 | 192 | 18 / 15 | 86,54% | 0,3644 | -0,61 | 86,15% | Descartada |
| H4 | **pixels_per_cell** 7 → 11 | 48 | 20 / 19 | 80,57% | 0,5184 | -6,58 | 79,89% | Descartada |
| H5 | **pixels_per_cell** 7 → 14 | 48 | 20 / 19 | 79,05% | 0,5627 | -8,10 | 78,56% | Descartada |
| H6 | **pixels_per_cell** 7 → 4 | 1.728 | 6 / 3 | 89,83% | 0,2795 | +2,68 | 89,51% | Escolhida |
| H7 | **pixels_per_cell** 7 → 2 | 8.112 | não concluída | - | - | - | - | Não concluída |

- Quanto menores as células, melhor o resultado na validação: 14, 11, 9, 7 e 4 formam uma sequência crescente de acurácia, e a diferença de H6 para a base (+2,68 pp) é bem maior que o erro-padrão. Isso sugere que células grandes descartam detalhes que ajudam a separar as classes.
- H4 e H5 estão limitados pela entrada (vetor de 48 valores): a acurácia de treino fica em cerca de 81%, e os dois treinos foram até o teto de 20 épocas sem a parada antecipada atuar.
- H7 (vetor de 8.112 valores, 13x13 blocos) não foi concluída: o processo foi encerrado pelo sistema operacional durante a execução, provavelmente por falta de memória, e não há resultado. Por isso H6 é o menor valor testado, e não se sabe se o ótimo está abaixo dele.

**Escolha da rodada (base da Rodada C):** H6

#### Rodada C: células por bloco

| ID | Alteração | Vetor | Épocas (rodadas / melhor) | Acur. val. | Perda val. | Δ val. (pp) | Acur. teste | Decisão |
|----|-----------|-------|---------------------------|------------|------------|-------------|-------------|---------|
| H6 | **Base:** melhor da Rodada B (H6) | 1.728 | 6 / 3 | 89,83% | 0,2795 | - | 89,51% | Base |
| H8 | **cells_per_block** 2 → 3 | 2.700 | 6 / 3 | 89,49% | 0,2821 | -0,34 | 89,44% | Descartada |

H8 não melhora: a acurácia e a perda de validação ficam ligeiramente piores (diferença na faixa do erro-padrão), e o vetor é 56% maior. O valor 1 não foi testado.

**Escolha da rodada (base da Rodada D):** H6

#### Rodada D: neurônios das camadas densas

| ID | Alteração | Vetor | Épocas (rodadas / melhor) | Acur. val. | Perda val. | Δ val. (pp) | Acur. teste | Decisão |
|----|-----------|-------|---------------------------|------------|------------|-------------|-------------|---------|
| H6 | **Base:** melhor da Rodada C (H6) | 1.728 | 6 / 3 | 89,83% | 0,2795 | - | 89,51% | Base |
| H9 | **neurônios** [256, 128] → [512, 256] | 1.728 | 6 / 3 | 89,98% | 0,2733 | +0,15 | 89,75% | Empate |

H9 está em empate técnico, mas custa mais que o dobro de parâmetros (1.019.146 contra 476.810) e treina mais devagar (cerca de 9 contra 6 segundos por época nesta máquina), com mais sobreajuste: na época 6, a acurácia de treino é 95,2% contra 94,2%. Como o custo cresce de forma desproporcional ao ganho, vale a configuração mais simples.

**Escolha da rodada:** H6

#### Conclusão do procedimento

O parâmetro que mais influenciou o resultado foi o tamanho da célula: passar de 7x7 para 4x4 pixels melhorou a acurácia de validação em 2,68 pontos percentuais, enquanto orientações, células por bloco e tamanho das camadas densas ficaram em empate técnico ou pioraram. Nenhuma das variações dentro da Rodada A, C ou D alterou o resultado de forma conclusiva. Ficaram fora da exploração as células de 2x2 pixels (a execução não foi concluída), `cells_per_block` igual a 1, o número de camadas densas, os hiperparâmetros de treino (herdados da CNN) e as combinações entre os fatores.

### Configuração final

| Hiperparâmetro | Valor final |
|----------------|-------------|
| Descritor | HOG (`skimage.feature.hog`), vetor de 1.728 valores por imagem |
| Orientações | 12 |
| Pixels por célula | 4x4 (28x28 -> 7x7 células) |
| Células por bloco | 2x2 (6x6 blocos: 36 x 2 x 2 x 12 = 1.728) |
| Normalização dos blocos | L2-Hys (padrão da função) |
| Camadas densas escondidas | 256 e 128 neurônios, com ReLU |
| Saída | 10 logits (`num_classes=10`) |
| Parâmetros treináveis | 476.810 |
| Otimizador | adam |
| Taxa de aprendizado | 0.001 |
| Épocas (teto) e parada antecipada | 20; o treino executou 6 épocas e manteve a 3 |
| Tamanho do lote | 64 |
| Parada antecipada | `patience` 3 e `delta` 0 |
| Seed | 42 |
| Dispositivo | cpu |

### Resultado final no conjunto de teste

Resultado da configuração final, depois de todas as escolhas feitas pela validação (acurácia de validação de 89,83% e perda de 0,2795 na melhor época, a 3):

| Métrica | Valor |
|---------|-------|
| Acurácia | 89,51% |
| Precisão (média macro) | 0,8970 |
| Recall (média macro) | 0,8951 |
| F1 (média macro) | 0,8957 |
| Perda de teste | 0,2907 |

#### Saídas da execução final

1) Parada antecipada

```
Fazendo a parada antecipada, dado que melhorias não foram observadas
Parando antecipadamente na época: 6
Restaurando os pesos da melhor época
```

2) Erro realizado no teste

```
Teste | perda: 0.290693 | acurácia: 89.51%
```

3) Precisão, Recall, F1 e Suporte

```
Dispositivo: cpu | Exemplos de teste: 10000
Acurácia: 0.8951 (89.51%) - 8951 de 10000 acertos

Classe        Precisão     Recall         F1   Suporte
-------------------------------------------------------
T-shirt/top     0.8745     0.8360     0.8548      1000
Trouser         0.9868     0.9690     0.9778      1000
Pullover        0.8297     0.8430     0.8363      1000
Dress           0.8841     0.9080     0.8959      1000
Coat            0.8556     0.8060     0.8301      1000
Sandal          0.9555     0.9670     0.9612      1000
Shirt           0.6950     0.7520     0.7224      1000
Sneaker         0.9264     0.9570     0.9415      1000
Bag             0.9869     0.9790     0.9829      1000
Ankle boot      0.9749     0.9340     0.9540      1000
-------------------------------------------------------
Média macro     0.8970     0.8951     0.8957     10000

Erro mais frequente: 'T-shirt/top' previsto como 'Shirt' (118 exemplos)
```

4) Matriz de confusão

![Matriz de confusão (teste): multiclasse (HOG)](../outputs/hog/matriz_confusao.png)

### Comparação entre HOG e imagem bruta (CNN)

Ambos usam a mesma divisão de dados, a mesma seed e os mesmos hiperparâmetros de treino:

| Entrada | Modelo | Parâmetros | Acur. val. | Perda val. | Acur. teste | F1 (média macro) |
|---------|--------|------------|------------|------------|-------------|------------------|
| Imagem bruta (28x28) | CNN (filtros 32/64, densa 128) | 315.146 | 92,22% | 0,221 | 91,72% | 0,9168 |
| HOG (vetor de 1.728 valores) | Densa [256, 128] | 476.810 | 89,83% | 0,2795 | 89,51% | 0,8957 |

A CNN fica 2,39 pontos percentuais acima na validação, 2,21 no teste e 0,0211 no F1 macro. Para referência, a configuração inicial do HOG (H0) tinha 87,29% de validação e 86,11% de teste, então a exploração melhorou o HOG em 2,54 e 3,40 pontos percentuais, respectivamente.

F1 por classe (teste):

| Classe | CNN | HOG | Diferença (HOG - CNN) |
|--------|-----|-----|-----------------------|
| T-shirt/top | 0,8682 | 0,8548 | -0,0134 |
| Trouser | 0,9899 | 0,9778 | -0,0121 |
| Pullover | 0,8733 | 0,8363 | -0,0370 |
| Dress | 0,9224 | 0,8959 | -0,0265 |
| Coat | 0,8697 | 0,8301 | -0,0396 |
| Sandal | 0,9780 | 0,9612 | -0,0168 |
| Shirt | 0,7478 | 0,7224 | -0,0254 |
| Sneaker | 0,9615 | 0,9415 | -0,0200 |
| Bag | 0,9880 | 0,9829 | -0,0051 |
| Ankle boot | 0,9697 | 0,9540 | -0,0157 |

Comentários:

- **A CNN é melhor nas 10 classes.** A diferença de cerca de 2,2 pontos percentuais no teste é bem maior que o erro-padrão (cerca de 0,3 ponto com 10.000 exemplos), embora cada modelo tenha sido treinado uma única vez.
- **As maiores perdas do HOG estão nas peças de parte de cima:** Coat (-0,040), Pullover (-0,037), Dress (-0,027) e Shirt (-0,025). Bag, Trouser e os calçados perdem pouco (de -0,005 a -0,020). Uma explicação plausível é que o HOG resume a imagem em gradientes por célula e descarta parte do detalhe de textura que separa essas peças, e a rede densa não aproveita a estrutura espacial como a CNN. Isso é uma hipótese, coerente com o ganho observado ao diminuir as células, mas não foi testada de forma direta.
- **Shirt continua a classe mais difícil nos dois modelos** (F1 de 0,7224 no HOG e 0,7478 na CNN). O erro mais frequente muda de lado: na CNN é Shirt prevista como T-shirt/top (112 exemplos) e no HOG é T-shirt/top prevista como Shirt (118).
- **O HOG converge e sobreajusta mais cedo:** a melhor época é a 3 (contra 10 na CNN), e na época 6 a acurácia de treino chega a 94,2% contra 90,2% na validação.
- **A comparação não isola o efeito do descritor.** Os dois modelos têm arquiteturas diferentes (convolucional contra densa) e o HOG tem mais parâmetros que a CNN (476.810 contra 315.146), então a diferença não é só "HOG contra pixels".

### Limitações

- Cada tentativa é uma única execução com seed 42, então diferenças menores que 0,3 ponto percentual não são conclusivas.
- A busca varre um fator por vez e não testa combinações entre eles. Orientações, células por bloco e neurônios foram avaliados com `pixels_per_cell` 7 ou 4, mas não em todas as combinações (por exemplo, `orientations` 15 não foi testada com células 4x4).
- O menor tamanho de célula testado foi 4x4 (a de 2x2 não foi concluída) e `cells_per_block` igual a 1 não foi testado, então o ótimo pode estar fora do intervalo explorado.
- A regra de desempate (menor perda de validação quando o custo cresce pouco, configuração mais simples caso contrário) foi aplicada na escolha de H1 e de H6 em vez de H9, e não é a mesma regra enunciada em `justificativas - multiclasse.md`.
- Os hiperparâmetros de treino foram herdados da CNN e não foram ajustados para o HOG, e a variação foi avaliada apenas na tarefa multiclasse (não na binária).
- HOG e CNN diferem na arquitetura e no número de parâmetros, então a comparação entre os dois não mede só o efeito do descritor.

### Referências

- scikit-image: van der Walt et al. (2014). https://doi.org/10.7717/peerj.453
- Dalal e Triggs (2005). "Histograms of Oriented Gradients for Human Detection". CVPR.
