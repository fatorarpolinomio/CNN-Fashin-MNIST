# Justificativas

Trabalho de IA 2026 - Objetivo 2 (CNN com Fashion MNIST)

## Integrantes:
- Lucas Neves Souza, Nro. USP: 15577627
- Willian Jefferson Farias, Nro. USP: 15642665

## Hiperparâmetros de treino e execuções (tarefa binária)

Aqui ficam a configuração usada na tarefa binária, o registro das duas rodadas de execução (configuração preliminar e configuração final) e os resultados de cada par de classes, com a comparação entre eles. Os valores de hiperparâmetros estão no `config.yaml`, e o procedimento que levou à configuração final está em `justificativas - multiclasse.md`.

Salvando saídas do terminal para organizar melhor as informações.

### 1. Como os parâmetros são determinados

- **Em arquivo de configuração, não no código dos scripts:** os hiperparâmetros ficam no `config.yaml`, que `run_binary.py` lê com `utils.load_config()` e valida antes de treinar. Não há ajuste específico para a tarefa binária: ela usa a mesma configuração final escolhida no multiclasse, pela validação.
- **Par de classes:** vem do bloco `binario` do `config.yaml` (`classe_0` e `classe_1`) ou da linha de comando (`--classe0` e `--classe1`), que sobrescrevem o arquivo. Cada lado é uma lista de nomes, então mais de um nome forma uma composição de classes.
- **Número de saídas:** `num_classes=2`, definido em `run_binary.py`. Kernel (3x3), padding (1) e pooling (janela 3x3, stride 2) são constantes de `src/model.py`, as mesmas do multiclasse.
- **Registro:** cada par grava os seus arquivos em `outputs/binary/<par>/`: `hiperparametros.json`, `pesos_iniciais.pt`, `pesos_finais.pt`, `erro_por_iteracao.csv`, `saidas_teste.csv` e `matriz_confusao.png`. O JSON guarda a configuração usada, inclusive o par de classes.

### 2. Quais parâmetros podem ser variados

| Parâmetro | Onde alterar | Valor final | Variado na tarefa binária |
|-----------|--------------|-------------|---------------------------|
| Par de classes | `config.yaml`: `binario.classe_0` e `binario.classe_1`, ou `--classe0` e `--classe1` | T-shirt/top vs Shirt (padrão) | 4 pares (seção 3) |
| Filtros (bloco 1 / bloco 2) | `config.yaml`: `modelo.filtros_bloco1` e `modelo.filtros_bloco2` | 32 / 64 | 16 / 32 (Rodada 1) e 32 / 64 (Rodada 2) |
| Épocas (teto) | `config.yaml`: `treino.epocas` | 20 | 15 (Rodada 1) e 20 (Rodada 2) |
| Otimizador | `config.yaml`: `treino.otimizador` | adam | não variado |
| Taxa de aprendizado | `config.yaml`: `treino.lr` | 0.001 | não variado |
| Tamanho do lote | `config.yaml`: `dados.batch_size` | 64 | não variado |
| Neurônios da camada densa | `config.yaml`: `modelo.neuronios_densa` | 128 | não variado |
| Parada antecipada | `config.yaml`: `parada.patience` e `parada.delta` | 3 / 0 | não variado |
| Pooling (janela / stride) | `src/model.py` (código) | 3x3 / 2 | não variado |
| Kernel e padding da convolução | `src/model.py` (código) | 3x3 / 1 | não variado |
| Seed | `config.yaml`: `seed` | 42 | fixa, para reprodutibilidade |

### 3. Procedimento de exploração dos valores

#### Metodologia

- **Dados:** treino 50.000, validação 10.000 e teste 10.000, separados com as 10 classes (`random_split` com seed 42). Depois da divisão, cada conjunto é filtrado para o par de classes e os rótulos passam a ser 0 e 1. Em todos os pares o teste tem 2.000 imagens (1.000 por classe) e treino mais validação somam 12.000. A divisão exata entre os dois varia por par (em T-shirt/top vs Shirt, 9.893 de treino e 2.107 de validação). A normalização é `Normalize((0.5,), (0.5,))`, que leva os pixels para [-1, 1].
- **Sem ajuste específico para a tarefa binária.** A configuração final foi escolhida no multiclasse, pela validação, e os experimentos binários foram refeitos com ela. Os resultados de teste da tarefa binária não participaram dessa escolha.
- **Uma execução por par, seed 42.** Diferenças pequenas podem ser efeito da inicialização e da ordem dos lotes.
- **Empate técnico:** com cerca de 2.000 exemplos de validação, o erro-padrão da acurácia fica entre 0,2 e 0,7 ponto percentual, conforme a acurácia (perto de 99% e de 88%), maior que o limite de 0,3 usado no multiclasse (10.000 exemplos). Por isso, diferenças por par dessa ordem não são conclusivas. O que sustenta uma conclusão é a consistência entre os quatro pares.
- **Parada antecipada:** `patience = 3` e `delta = 0`. O treino para quando a perda de validação não melhora por 3 épocas seguidas, e os pesos da melhor época são restaurados. Por isso `epocas` funciona como um teto, não como um número fixo de épocas.
- **Ambiente:** todos os treinos foram executados em CPU, com `CrossEntropyLoss` e pesos iniciais no padrão do PyTorch para `Conv2d` e `Linear`.

#### Pares testados

| Par | Rótulo 0 | Rótulo 1 | Pasta de saída |
|-----|----------|----------|----------------|
| T-shirt/top vs Shirt | T-shirt/top | Shirt | `outputs/binary/T-shirt-top_vs_Shirt/` |
| Sneaker vs Sandal | Sneaker | Sandal | `outputs/binary/Sneaker_vs_Sandal/` |
| Dress vs Coat | Dress | Coat | `outputs/binary/Dress_vs_Coat/` |
| Pullover vs Shirt | Pullover | Shirt | `outputs/binary/Pullover_vs_Shirt/` |

#### Ordem das rodadas

| Rodada | Configuração | Observação |
|--------|--------------|------------|
| 1 | Preliminar: filtros 16/32 e teto de 15 épocas | Valores provisórios que estavam no `config.yaml` |
| 2 | Final: filtros 32/64 e teto de 20 épocas | Configuração final escolhida no multiclasse |

Nas duas rodadas, os demais hiperparâmetros são iguais (adam, lr 0.001, lote 64, camada densa de 128 neurônios, parada antecipada com `patience = 3` e `delta = 0`, pooling 3x3 com stride 2).

#### Como ler as tabelas

- **Épocas (rodadas / melhor):** quantas épocas o treino executou (menos que o teto se a parada antecipada atuou) e qual época teve a menor perda de validação, cujos pesos foram mantidos.
- **Acur. val. e Perda val.:** valores de validação da melhor época. A **Acur. teste** é só informativa.
- **Δ val. (pp):** acurácia de validação da Rodada 2 menos a da Rodada 1, em pontos percentuais.
- **Decisão:** `Substituída` (configuração preliminar) ou `Final`.

#### Rodada 1: configuração preliminar (filtros 16/32, teto de 15 épocas)

| Par | Épocas (rodadas / melhor) | Acur. val. | Perda val. | Acur. teste | Decisão |
|-----|---------------------------|------------|------------|-------------|---------|
| T-shirt/top vs Shirt | 15 / 12 | 87,57% | 0,2762 | 87,65% | Substituída |
| Pullover vs Shirt | 11 / 8 | 92,86% | 0,1721 | 91,50% | Substituída |
| Dress vs Coat | 13 / 10 | 95,88% | 0,0823 | 96,50% | Substituída |
| Sneaker vs Sandal | 9 / 6 | 98,62% | 0,0409 | 98,40% | Substituída |

As saídas completas desta rodada estão no anexo, no fim do documento.

#### Rodada 2: configuração final (filtros 32/64, teto de 20 épocas)

| Par | Épocas (rodadas / melhor) | Acur. val. | Perda val. | Δ val. (pp) | Acur. teste | Tempo (s) | Decisão |
|-----|---------------------------|------------|------------|-------------|-------------|-----------|---------|
| T-shirt/top vs Shirt | 11 / 8 | 88,32% | 0,2655 | +0,75 | 88,60% | 92,48 |Final |
| Pullover vs Shirt | 11 / 8 | 93,46% | 0,1580 | +0,60 | 91,95% | 105,05 | Final |
| Dress vs Coat | 11 / 8 | 96,77% | 0,0788 | +0,89 | 97,20% | 89,56 | Final |
| Sneaker vs Sandal | 10 / 7 | 99,03% | 0,0347 | +0,41 | 98,70% | 88,03 | Final |

**Escolha da rodada:** Rodada 2, que é a configuração final do `config.yaml`.

#### Comparação entre as rodadas

Antes (filtros 16/32 e teto de 15 épocas) e depois (filtros 32/64 e teto de 20 épocas):

| Par | Acurácia de teste | Erros no teste | Perda de teste | Acurácia de validação |
|---|---|---|---|---|
| T-shirt/top vs Shirt | 87,65% -> 88,60% | 247 -> 228 | 0,2785 -> 0,2709 | 87,57% -> 88,32% |
| Pullover vs Shirt | 91,50% -> 91,95% | 170 -> 161 | 0,2271 -> 0,2231 | 92,86% -> 93,46% |
| Dress vs Coat | 96,50% -> 97,20% | 70 -> 56 | 0,0790 -> 0,0759 | 95,88% -> 96,77% |
| Sneaker vs Sandal | 98,40% -> 98,70% | 32 -> 26 | 0,0450 -> 0,0392 | 98,62% -> 99,03% |

- Os quatro pares melhoraram em todas as métricas da tabela. O ganho médio na acurácia de teste é de cerca de 0,6 ponto percentual, e os erros somados caem de 519 para 471 (cerca de 9% a menos).
- Dois hiperparâmetros mudaram juntos, mas só um deve ter efeito: nenhum treino chegou ao teto de épocas (na Rodada 2 todos pararam na época 10 ou 11, e na Rodada 1 a parada antecipada atuou antes ou junto do teto), então a mudança do teto não influenciou. A diferença vem provavelmente dos filtros, que deixaram o modelo com cerca do dobro de parâmetros (de 152.642 para 314.114).
- Cada ganho isolado é pequeno. Com 2.000 imagens de teste, o erro-padrão da acurácia é de cerca de 0,7 ponto percentual perto de 88% e de 0,25 perto de 99%. O que sustenta a conclusão é a consistência: os quatro pares melhoraram, na validação e no teste. Foi uma execução por par, com uma seed, então não afirmamos que o ganho de um par específico é real.
- A melhor época veio mais cedo em alguns pares (de 12 para 8 em T-shirt/top vs Shirt e de 10 para 8 em Dress vs Coat), o que é coerente com um modelo de maior capacidade.

#### Conclusão do procedimento

O que mais influenciou o resultado foi o par de classes: a acurácia de teste vai de 88,60% (T-shirt/top vs Shirt) a 98,70% (Sneaker vs Sandal), cerca de 10 pontos percentuais, contra ganhos de 0,3 a 0,95 ponto percentual ao passar dos filtros 16/32 para 32/64. A mudança de configuração melhorou os quatro pares de forma consistente, mas cada ganho é pequeno diante do erro-padrão. Ficaram fora da exploração a variação de otimizador, taxa de aprendizado, lote e pooling na tarefa binária, as composições de várias classes e a repetição com outras seeds.

### Configuração final

| Hiperparâmetro | Valor final |
|----------------|-------------|
| Otimizador | adam |
| Taxa de aprendizado | 0.001 |
| Épocas (teto) | 20 |
| Parada antecipada | `patience` 3 e `delta` 0 |
| Filtros (bloco 1 / bloco 2) | 32 / 64 |
| Neurônios da camada densa | 128 |
| Tamanho do lote | 64 |
| Pooling | 3x3 / 2 |
| Saídas da rede | 2 (`num_classes=2`) |
| Seed | 42 |
| Dispositivo | cpu |

Arquitetura resultante: bloco 1 (`Conv2d` 1 -> 32, ReLU e `MaxPool2d`: 28x28 -> 13x13), bloco 2 (`Conv2d` 32 -> 64, ReLU e `MaxPool2d`: 13x13 -> 6x6), `Flatten` (64 x 6 x 6 = 2.304), `Linear` com 128 neurônios, ReLU e `Linear` com 2 neurônios (logits). No total, 314.114 parâmetros treináveis.

### Resultado final no conjunto de teste

Execução definitiva de cada par, com a configuração final, depois de todas as escolhas feitas pela validação:

| Par | Acurácia | Precisão (média macro) | Recall (média macro) | F1 (média macro) | Perda de teste | Erros (de 2.000) |
|-----|----------|------------------------|----------------------|------------------|----------------|------------------|
| T-shirt/top vs Shirt | 88,60% | 0,8862 | 0,8860 | 0,8860 | 0,2709 | 228 |
| Pullover vs Shirt | 91,95% | 0,9196 | 0,9195 | 0,9195 | 0,2231 | 161 |
| Dress vs Coat | 97,20% | 0,9721 | 0,9720 | 0,9720 | 0,0759 | 56 |
| Sneaker vs Sandal | 98,70% | 0,9870 | 0,9870 | 0,9870 | 0,0392 | 26 |

#### Saídas de cada par (configuração final)

##### T-shirt/top vs Shirt

1) Parada antecipada

```
Fazendo a parada antecipada, dado que melhorias não foram observadas
Parando antecipadamente na época: 11
Restaurando os pesos da melhor época
```

2) Erro realizado no teste

```
Teste | perda: 0.270940 | acurácia: 88.60%
```

3) Resumo ao final

```
Melhor época: 8 | perda de validação: 0.2655 | acurácia de validação: 0.8832
```

4) Precisão, Recall, F1 e Suporte

```
Dispositivo: cpu | Exemplos de teste: 2000
Acurácia: 0.8860 (88.60%) - 1772 de 2000 acertos

Classe        Precisão     Recall         F1   Suporte
-------------------------------------------------------
T-shirt/top     0.8947     0.8750     0.8847      1000
Shirt           0.8777     0.8970     0.8872      1000
-------------------------------------------------------
Média macro     0.8862     0.8860     0.8860      2000

Erro mais frequente: 'T-shirt/top' previsto como 'Shirt' (125 exemplos)
```

5) Matriz de confusão

![Matriz de confusão: T-shirt/top vs Shirt](../outputs/binary/T-shirt-top_vs_Shirt/matriz_confusao.png)

##### Sneaker vs Sandal

1) Parada antecipada

```
Fazendo a parada antecipada, dado que melhorias não foram observadas
Parando antecipadamente na época: 10
Restaurando os pesos da melhor época
```

2) Erro realizado no teste

```
Teste | perda: 0.039182 | acurácia: 98.70%
```

3) Resumo ao final

```
Melhor época: 7 | perda de validação: 0.0347 | acurácia de validação: 0.9903
```

4) Precisão, Recall, F1 e Suporte

```
Dispositivo: cpu | Exemplos de teste: 2000
Acurácia: 0.9870 (98.70%) - 1974 de 2000 acertos

Classe        Precisão     Recall         F1   Suporte
-------------------------------------------------------
Sneaker         0.9870     0.9870     0.9870      1000
Sandal          0.9870     0.9870     0.9870      1000
-------------------------------------------------------
Média macro     0.9870     0.9870     0.9870      2000

Erro mais frequente: 'Sneaker' previsto como 'Sandal' (13 exemplos)
```

5) Matriz de confusão

![Matriz de confusão: Sneaker vs Sandal](../outputs/binary/Sneaker_vs_Sandal/matriz_confusao.png)

##### Dress vs Coat

1) Parada antecipada

```
Fazendo a parada antecipada, dado que melhorias não foram observadas
Parando antecipadamente na época: 11
Restaurando os pesos da melhor época
```

2) Erro realizado no teste

```
Teste | perda: 0.075932 | acurácia: 97.20%
```

3) Resumo ao final

```
Melhor época: 8 | perda de validação: 0.0788 | acurácia de validação: 0.9677
```

4) Precisão, Recall, F1 e Suporte

```
Dispositivo: cpu | Exemplos de teste: 2000
Acurácia: 0.9720 (97.20%) - 1944 de 2000 acertos

Classe        Precisão     Recall         F1   Suporte
-------------------------------------------------------
Dress           0.9777     0.9660     0.9718      1000
Coat            0.9664     0.9780     0.9722      1000
-------------------------------------------------------
Média macro     0.9721     0.9720     0.9720      2000

Erro mais frequente: 'Dress' previsto como 'Coat' (34 exemplos)
```

5) Matriz de confusão

![Matriz de confusão: Dress vs Coat](../outputs/binary/Dress_vs_Coat/matriz_confusao.png)

##### Pullover vs Shirt

1) Parada antecipada

```
Fazendo a parada antecipada, dado que melhorias não foram observadas
Parando antecipadamente na época: 11
Restaurando os pesos da melhor época
```

2) Erro realizado no teste

```
Teste | perda: 0.223102 | acurácia: 91.95%
```

3) Resumo ao final

```
Melhor época: 8 | perda de validação: 0.1580 | acurácia de validação: 0.9346
```

4) Precisão, Recall, F1 e Suporte

```
Dispositivo: cpu | Exemplos de teste: 2000
Acurácia: 0.9195 (91.95%) - 1839 de 2000 acertos

Classe        Precisão     Recall         F1   Suporte
-------------------------------------------------------
Pullover        0.9250     0.9130     0.9190      1000
Shirt           0.9141     0.9260     0.9200      1000
-------------------------------------------------------
Média macro     0.9196     0.9195     0.9195      2000

Erro mais frequente: 'Pullover' previsto como 'Shirt' (87 exemplos)
```

5) Matriz de confusão

![Matriz de confusão: Pullover vs Shirt](../outputs/binary/Pullover_vs_Shirt/matriz_confusao.png)

#### Comparação entre os pares

Pares ordenados do mais difícil para o mais fácil (pela acurácia de teste):

| Par | Acurácia de teste | F1 macro | Perda de teste | Erros no teste (de 2.000) | Acurácia de validação | Melhor época | Parou na época |
|---|---|---|---|---|---|---|---|
| T-shirt/top vs Shirt | 88,60% | 0,8860 | 0,2709 | 228 | 88,32% | 8 | 11 |
| Pullover vs Shirt | 91,95% | 0,9195 | 0,2231 | 161 | 93,46% | 8 | 11 |
| Dress vs Coat | 97,20% | 0,9720 | 0,0759 | 56 | 96,77% | 8 | 11 |
| Sneaker vs Sandal | 98,70% | 0,9870 | 0,0392 | 26 | 99,03% | 7 | 10 |

Comentários:

- **Os pares com Shirt são os mais difíceis.** Os dois piores resultados (228 e 161 erros) contêm a classe Shirt, enquanto o par de calçados errou apenas 26 imagens. Uma explicação plausível é que camisa, camiseta e pulôver são peças de parte de cima com formas parecidas (mangas, gola, botões), enquanto tênis e sandália têm silhuetas bem diferentes. Isso é uma hipótese: as matrizes mostram onde a rede erra, mas não o motivo visual.
- **Os erros são simétricos só no par de calçados.** Em Sneaker vs Sandal os dois sentidos têm 13 erros. Nos outros três pares, o erro de a classe 0 ser prevista como classe 1 é o mais frequente: T-shirt/top como Shirt (125 contra 103), Pullover como Shirt (87 contra 74) e Dress como Coat (34 contra 22). Com uma execução por par, essa tendência pode ser acaso.
- **A parada antecipada não acompanhou a dificuldade.** A melhor época ficou entre 7 e 8 em todos os pares, e o treino parou na época 10 ou 11, sem chegar ao teto de 20.
- **Cada par foi treinado uma única vez, com uma seed.** A diferença entre os extremos (88,60% e 98,70%) é grande demais para ser acaso, mas diferenças de cerca de 1 ponto percentual entre pares próximos não devem ser interpretadas. Em Pullover vs Shirt, por exemplo, a acurácia cai de 93,46% na validação para 91,95% no teste, o que pode ser em parte variação amostral (o teste tem 2.000 imagens, com erro-padrão de cerca de 0,6 ponto percentual).

### Limitações

- Cada par é uma única execução com seed 42, então diferenças menores que cerca de 0,7 ponto percentual (e, em particular, os ganhos por par entre as rodadas) não são conclusivas.
- A configuração foi herdada do multiclasse e não houve busca de hiperparâmetros específica para a tarefa binária. Otimizador, taxa de aprendizado, lote e pooling não foram variados nela.
- A comparação entre as rodadas mudou dois parâmetros ao mesmo tempo (filtros e teto de épocas). Como nenhum treino chegou ao teto, atribuímos a diferença aos filtros, mas não houve um teste isolado de cada um.
- A tarefa admite composições de várias classes em cada lado (por exemplo, roupas contra calçados), mas só foram testados pares de classes únicas.

---

### Anexo: saídas completas da Rodada 1 (configuração preliminar)

Resultados da primeira rodada de testes, mantidos como registro. Os arquivos de `outputs/binary/` foram sobrescritos pela execução definitiva, por isso as matrizes de confusão abaixo aparecem como contagens e não como imagem. Os comentários desta parte descrevem apenas a configuração preliminar.

#### Hiperparâmetros da Rodada 1

Os quatro pares foram treinados com a mesma configuração, definida no `config.yaml` (`epocas: 15`) e registrada no `hiperparametros.json` de cada par. A única diferença entre os testes é o par de classes. Em relação à configuração final, mudam apenas estes pontos:

- Bloco 1: `Conv2d` 1 -> 16 filtros (kernel 3x3, stride 1, padding 1), ReLU e `MaxPool2d` (janela 3x3, stride 2): 28x28 -> 13x13.
- Bloco 2: `Conv2d` 16 -> 32 filtros (kernel 3x3, stride 1, padding 1), ReLU e `MaxPool2d` (janela 3x3, stride 2): 13x13 -> 6x6.
- Classificador: `Flatten` (32 x 6 x 6 = 1.152) -> `Linear` 128 neurônios -> ReLU -> `Linear` 2 neurônios (logits).
- Número máximo de épocas: 15. Por isso o número de épocas executadas varia por par (de 9 a 15).

Os demais hiperparâmetros são iguais aos da configuração final: normalização, divisão dos dados, lote de 64 com embaralhamento no treino, `CrossEntropyLoss`, Adam com `lr` de 0,001, parada antecipada com `patience` = 3 e `delta` = 0 (restaurando os pesos da melhor época), seed 42 e execução em CPU.

#### T-shirt/top vs Shirt (Rodada 1)

1) Parada antecipada

```
Parando antecipadamente na época: 15
```

2) Erro realizado no teste

```
Erro de Teste:
Acurácia: 87.6%, Perda Média: 0.278457
```

3) Resumo ao final

```
Melhor época: 12 | 
perda de validação: 0.2762 | 
acurácia de validação: 0.8757
```

4) Precisão, Recall, F1 e Suporte

```
Classe        Precisão     Recall         F1   Suporte
-------------------------------------------------------
T-shirt/top     0.8902     0.8590     0.8743      1000
Shirt           0.8638     0.8940     0.8786      1000
-------------------------------------------------------
Média macro     0.8770     0.8765     0.8765      2000

Erro mais frequente: 'T-shirt/top' previsto como 'Shirt' (141 exemplos)
```

5) Matriz de confusão (contagens)

| Real \ Previsto | T-shirt/top | Shirt |
|---|---|---|
| T-shirt/top | 859 | 141 |
| Shirt | 106 | 894 |

#### Sneaker vs Sandal (Rodada 1)

1) Parada antecipada

```
Parando antecipadamente na época: 9
```

2) Erro realizado no teste

```
Erro de Teste:
Acurácia: 98.4%, Perda Média: 0.044965
```

3) Resumo ao final

```
Melhor época: 6 | 
perda de validação: 0.0409 | 
acurácia de validação: 0.9862
```

4) Precisão, Recall, F1 e Suporte

```
Classe        Precisão     Recall         F1   Suporte
-------------------------------------------------------
Sneaker         0.9736     0.9950     0.9842      1000
Sandal          0.9949     0.9730     0.9838      1000
-------------------------------------------------------
Média macro     0.9842     0.9840     0.9840      2000

Erro mais frequente: 'Sandal' previsto como 'Sneaker' (27 exemplos)
```

5) Matriz de confusão (contagens)

| Real \ Previsto | Sneaker | Sandal |
|---|---|---|
| Sneaker | 995 | 5 |
| Sandal | 27 | 973 |

#### Dress vs Coat (Rodada 1)

1) Parada antecipada

```
Parando antecipadamente na época: 13
```

2) Erro realizado no teste

```
Erro de Teste:
Acurácia: 96.5%, Perda Média: 0.079003
```

3) Resumo ao final

```
Melhor época: 10 | 
perda de validação: 0.0823 | 
acurácia de validação: 0.9588
```

4) Precisão, Recall, F1 e Suporte

```
Classe        Precisão     Recall         F1   Suporte
-------------------------------------------------------
Dress           0.9688     0.9610     0.9649      1000
Coat            0.9613     0.9690     0.9651      1000
-------------------------------------------------------
Média macro     0.9650     0.9650     0.9650      2000

Erro mais frequente: 'Dress' previsto como 'Coat' (39 exemplos)
```

5) Matriz de confusão (contagens)

| Real \ Previsto | Dress | Coat |
|---|---|---|
| Dress | 961 | 39 |
| Coat | 31 | 969 |

#### Pullover vs Shirt (Rodada 1)

1) Parada antecipada

```
Parando antecipadamente na época: 11
```

2) Erro realizado no teste

```
Erro de Teste:
Acurácia: 91.5%, Perda Média: 0.227070
```

3) Resumo ao final

```
Melhor época: 8 | 
perda de validação: 0.1721 | 
acurácia de validação: 0.9286
```

4) Precisão, Recall, F1 e Suporte

```
Classe        Precisão     Recall         F1   Suporte
-------------------------------------------------------
Pullover        0.9150     0.9150     0.9150      1000
Shirt           0.9150     0.9150     0.9150      1000
-------------------------------------------------------
Média macro     0.9150     0.9150     0.9150      2000

Erro mais frequente: 'Pullover' previsto como 'Shirt' (85 exemplos)
```

5) Matriz de confusão (contagens)

| Real \ Previsto | Pullover | Shirt |
|---|---|---|
| Pullover | 915 | 85 |
| Shirt | 85 | 915 |

#### Comparação entre os pares (Rodada 1)

Pares ordenados do mais difícil para o mais fácil (pela acurácia de teste):

| Par | Acurácia de teste | F1 macro | Erros no teste (de 2.000) | Acurácia de validação | Melhor época | Parou na época |
|---|---|---|---|---|---|---|
| T-shirt/top vs Shirt | 87,65% | 0,8765 | 247 | 87,57% | 12 | 15 |
| Pullover vs Shirt | 91,50% | 0,9150 | 170 | 92,86% | 8 | 11 |
| Dress vs Coat | 96,50% | 0,9650 | 70 | 95,88% | 10 | 13 |
| Sneaker vs Sandal | 98,40% | 0,9840 | 32 | 98,62% | 6 | 9 |

Comentários (referentes a esta configuração):

- **Os pares com Shirt são os mais difíceis.** Os dois piores resultados (247 e 170 erros) contêm a classe Shirt, enquanto o par de calçados errou apenas 32 imagens. Uma explicação plausível é que camisa, camiseta e pulôver são peças de parte de cima com formas parecidas (mangas, gola, botões), enquanto tênis e sandália têm silhuetas bem diferentes. Isso é uma hipótese: as matrizes mostram onde a rede erra, mas não o motivo visual.
- **Os erros nem sempre são simétricos.** Em Sneaker vs Sandal, a maior parte dos erros é de sandálias classificadas como tênis (27 contra 5). Em T-shirt/top vs Shirt, camisetas classificadas como camisa (141) superam o contrário (106). Já em Pullover vs Shirt os dois sentidos têm o mesmo número de erros (85 e 85), e em Dress vs Coat ficam próximos (39 e 31).
- **A parada antecipada acompanha a dificuldade nos extremos.** O par mais difícil teve a melhor época na 12 e o mais fácil na 6. Os dois pares intermediários não seguem essa ordem (Dress vs Coat na 10 e Pullover vs Shirt na 8), então isso é uma tendência, e não uma regra.
- **Cada par foi treinado uma única vez, com uma seed.** A diferença entre os extremos (87,65% e 98,40%) é grande demais para ser acaso, mas diferenças de cerca de 1 ponto percentual entre pares próximos não devem ser interpretadas. Em Pullover vs Shirt, por exemplo, a acurácia cai de 92,86% na validação para 91,50% no teste, o que pode ser em parte variação amostral (o teste tem 2.000 imagens, com erro-padrão de cerca de 0,6 ponto percentual).
