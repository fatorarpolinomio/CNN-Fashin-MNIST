# Roteiro para o vídeo de apresentação

## Dinâmica de Treinamento e Teste

## Conjunto de Dados

## Determinação de Parâmetros

## Arquitetura e Dinâmica de Execução

### Visão geral das informações que podemos visualizar na sua implementação via terminal ou via interface gráfica

As funções foram implementadas de modo que as informações sobre o teste sejam visíveis a partir do terminal;

Inicialmente, são impressas no terminal informações gerais sobre o treinamento:

- Dispositivo utilizado para o treinamento. Diz respeito a uma função que usa hardware disponível para treinar com o máximo de eficiência, pode utilizar CPU, GPU, etc;
- O tipo de experimento sendo realizado. No caso, se é multiclasse, HOG ou com par de classes (nesse caso, o par utilizado é indicado);
- A quantidade de dados para **treino**, **validação**, **teste**.

Em seguida, a perda e a acurácia registrada para conjuntos de treino e validação ao fim de cada época específica, assim como sua duração.

Aparecem, também, logs para indicar o uso de parada antecipada se necessário, indicando em qual época aconteceu a parada. Logo em seguida, temos a perda e a acurácia para o conjunto de teste utilizando os pesos da melhor época, assim como qual é o número da época, sua perda e sua acurácia.

Por fim, temos um resumo a respeito de precisão, recall, F1 e Suporte para cada uma das classes, assim como média macro e a classe com erro mais frequente.

### Informações descritivas da arquitetura das camadas de convolução e das camadas densas (parâmetros e valores, funções de kernel, pooling, ativação)

### Erros cometidos pela saída da rede

### Classe apontada para as entradas (no ínicio, durante e no fim do treinamento)

### Matriz de confusão.
