# Justificativas

Trabalho de IA 2026 - Objetivo 2 (CNN com Fashion MNIST)

## Integrantes:
- Lucas Neves Souza, Nro. USP: 15577627
- Willian Jefferson Farias, Nro. USP: 15642665

## Resumo das escolhas técnicas

Para cada escolha, este documento dá a característica básica do método, o valor adotado e a evidência que o sustenta, e indica onde está o detalhe. Os valores são os da configuração final do `config.yaml`.

| Escolha | Valor adotado | Detalhe em |
|---------|---------------|------------|
| Kernel | 3x3, stride 1, padding 1 | `justificativas - rede neural.md` |
| ReLU | após cada convolução e na camada densa escondida | `justificativas - rede neural.md` |
| MaxPool | janela 3x3, stride 2 | `justificativas - rede neural.md` e `justificativas - multiclasse.md` (Rodada D) |
| Otimizador | Adam | `justificativas - multiclasse.md` (Rodada A) e `justificativas - loop de treino.md` |
| Função de perda | `CrossEntropyLoss` | `justificativas - loop de treino.md` |
| Taxa de aprendizado | 0.001 | `justificativas - multiclasse.md` (Rodada A) |
| Tamanho do lote | 64 | `justificativas - multiclasse.md` (Rodada C) |

### 1. Kernel

- **O que é:** uma pequena matriz de pesos que desliza pela imagem e, em cada posição, soma os produtos com os pixels sob ela, gerando um mapa de características. Os pesos são aprendidos no treino e compartilhados por toda a imagem, o que mantém o número de parâmetros baixo.
- **Escolha:** 3x3, com stride 1 e padding 1. É o menor tamanho ímpar (tem um pixel central), e o padding 1 preserva a resolução de 28x28.
- **Evidência:** o tamanho do kernel não foi variado nos experimentos. É o padrão da literatura para esse tipo de imagem.

### 2. ReLU

- **O que é:** função de ativação `max(0, x)`, que zera os valores negativos. É barata de calcular e sofre menos com o desaparecimento do gradiente do que a sigmoide e a tanh.
- **Escolha:** uma ReLU depois de cada convolução e depois da primeira camada densa. Sem não linearidade entre as camadas, a rede inteira seria equivalente a uma única transformação linear.
- **Evidência:** não foi comparada com outras funções de ativação.

### 3. MaxPool

- **O que é:** em cada janela, mantém só o maior valor. Reduz a resolução (menos cálculo nas camadas seguintes) e dá tolerância a pequenos deslocamentos do objeto. Não tem parâmetros treináveis.
- **Escolha:** janela 3x3 com stride 2, que leva 28x28 a 13x13 e depois a 6x6. As janelas se sobrepõem levemente.
- **Evidência:** na Rodada D do multiclasse, o pooling 2x2 com stride 2 teve acurácia de validação 0,52 ponto percentual menor (91,70% contra 92,22%), e o 3x3 foi mantido.

### 4. Otimizador

- **O que é:** o algoritmo que usa os gradientes da perda para atualizar os pesos. O Adam guarda médias móveis do gradiente e do seu quadrado e ajusta o passo de cada peso, então costuma convergir bem com pouco ajuste. O SGD com momentum usa um passo único para todos os pesos e acumula a direção dos gradientes anteriores (momentum 0,9, fixo em `train.build_optimizer`).
- **Escolha:** Adam.
- **Evidência:** na Rodada A, o SGD com lr 0.01 (T4) ficou em 91,65% de acurácia de validação, 0,29 ponto percentual abaixo do Adam com lr 0.001 (T1, 91,84%), dentro do empate técnico. O Adam foi mantido.

### 5. Função de perda

- **O que é:** o número que o treino tenta diminuir. A `CrossEntropyLoss` aplica o softmax aos logits e calcula o logaritmo negativo da probabilidade atribuída à classe correta: é pequena quando a rede acerta com confiança e grande quando erra com confiança.
- **Escolha:** `CrossEntropyLoss`, padrão para classificação. Por isso a rede devolve logits, sem softmax na saída, e a mesma perda serve ao multiclasse (10 logits) e ao binário (2 logits).
- **Evidência:** não foi comparada com outras funções de perda.

### 6. Taxa de aprendizado (`lr`)

- **O que é:** o tamanho do passo de cada atualização dos pesos. Se for alta demais, o treino oscila ou piora; se for baixa demais, converge devagar e pode não terminar dentro do teto de épocas.
- **Escolha:** 0.001, com o Adam.
- **Evidência:** na Rodada A (base T1, lr 0.001, 91,84%), o lr 0.003 (T2) caiu 0,99 ponto percentual e parou cedo (melhor época a 4), e o lr 0.0003 (T3) caiu 0,69 ponto e precisou do teto de 20 épocas (melhor época a 18).

### 7. Tamanho do lote (`batch_size`)

- **O que é:** quantos exemplos entram em cada atualização dos pesos. Lotes pequenos dão mais atualizações por época, com gradientes mais ruidosos; lotes grandes dão gradientes mais estáveis e menos atualizações por época.
- **Escolha:** 64.
- **Evidência:** na Rodada C, o lote 128 (T8) ficou 0,27 ponto percentual abaixo (91,95% contra 92,22%), dentro do empate técnico. O lote 64 foi mantido.

## Para o grupo conferir se todos conseguem explicar cada item

- Por que o kernel é 3x3 e o padding é 1? Qual seria o tamanho da saída sem o padding?
- O que a ReLU faz com os valores negativos, e o que aconteceria sem ela?
- Como o MaxPool 3x3 com stride 2 leva 28x28 a 13x13?
- Qual a diferença entre o Adam e o SGD com momentum?
- O que a `CrossEntropyLoss` mede, e por que a rede não tem softmax na saída?
- O que acontece com o treino se a taxa de aprendizado for alta ou baixa demais?
- O que muda no treino ao passar o lote de 64 para 128?
