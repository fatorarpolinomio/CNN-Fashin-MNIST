# Justificativas

Trabalho de IA 2026 - Objetivo 2 (CNN com Fashion MNIST)

## Integrantes:
- Lucas Neves Souza, Nro. USP: 15577627
- Willian Jefferson Farias, Nro. USP: 15642665

## Loop de treinamento

A implementação do **Loop de Treinamento** está em `train.py`. Nesse arquivo em específico, temos três funções: `train_loop`, `test_loop` e `model_training`.

As duas primeiras são combinadas e aplicadas em `model_training`, que será a nossa função principal a ser utilizada para treinar o modelo.

A justificativa para essa organização reside no uso de boas práticas de programação: construção de funções com responsabilidade única para melhor escalabilidade e, aqui neste contexto, depuração.

Além delas, o arquivo tem a classe `EarlyStopping` e as funções `build_optimizer` e `get_device_for_training`, descritas ao final. As características do otimizador, da função de perda, da taxa de aprendizado e do tamanho do lote estão em `justificativas.md`.

### train_loop

Realiza o **treinamento do modelo para uma época**. 

1) Preparação:

- `model.train()` coloca o modelo em modo de treino, e cada lote `(X, y)` é movido para o dispositivo de execução (`X.to(device)`), o mesmo do modelo. O progresso é mostrado por uma barra `tqdm`, com a perda do lote atual.

2) Predição & Perda:

- Fazemos a predição através da chamada `model(X)` e, logo em seguida, computamos a perda através da nossa `loss_function`

3) Backpropagation:

- `loss.backward()` calcula os gradientes da perda em relação aos pesos, `optimizer.step()` atualiza os pesos com esses gradientes e `optimizer.zero_grad()` zera os gradientes acumulados, para que não se somem aos do lote seguinte.

4) Métricas da época:

- A perda de cada lote e os acertos (`prediction.argmax(1) == y`) são acumulados. Ao final, a função devolve a perda média por lote e a acurácia de treino da época.

### test_loop

Avalia o modelo em um conjunto de dados **sem alterar os pesos**. É usada tanto para a validação (a cada época) quanto para o teste (uma única vez, no final).

1) Preparação:

- `model.eval()` coloca o modelo em modo de avaliação, e `torch.no_grad()` desliga o cálculo de gradientes, o que economiza memória e tempo.

2) Predição & Métricas:

- Para cada lote, move os dados para o dispositivo, faz a predição e acumula a perda e os acertos (a classe prevista é o índice do maior logit, `pred.argmax(1)`).
- Ao final, devolve a perda média por lote e a acurácia. O parâmetro `imprimir` controla se o resultado aparece no console: a validação roda com `imprimir=False` (o resumo da época é impresso por `model_training`) e o teste final roda com `imprimir=True`.

### model_training

É a função principal: orquestra o treino completo e devolve o histórico por época.

1) Configuração:

- Lê do `config.yaml` o teto de épocas (`treino.epocas`) e os parâmetros da parada antecipada (`parada.patience`, `parada.delta` e `parada.verbose`), e cria o `EarlyStopping`.

2) Laço de épocas:

- Em cada época, chama `train_loop` (treino) e `test_loop` com o conjunto de **validação**, imprime lado a lado a perda e a acurácia de treino e de validação, e registra uma linha no histórico (`epoca`, `loss_treino`, `acc_treino`, `loss_val`, `acc_val`).
- Em seguida, passa a perda de validação ao `EarlyStopping`. Se ele indicar parada, o laço termina antes do teto de épocas.

3) Fim do treino:

- Restaura os pesos da melhor época (a de menor perda de validação) e só então avalia o conjunto de **teste**, uma única vez. Assim o teste não influencia nenhuma decisão do treino.
- Devolve o histórico, que `run_multiclass.py`, `run_binary.py` e `run_hog.py` gravam em `erro_por_iteracao.csv`.

### EarlyStopping

Interrompe o treino quando a perda de validação deixa de melhorar, para evitar o sobreajuste e economizar tempo.

- A cada época, compara a perda de validação com a melhor já vista. Se melhorou por mais que `delta`, guarda uma cópia dos pesos (`copy.deepcopy` do `state_dict`) e zera o contador de épocas sem melhora.
- Se não melhorou, incrementa o contador. Ao chegar a `patience` épocas seguidas sem melhora (3 na configuração final, com `delta` 0), sinaliza a parada.
- Por isso o número de épocas do `config.yaml` funciona como um teto, e o treino costuma terminar antes.

### build_optimizer

Cria o otimizador a partir do `config.yaml`: `Adam` com a taxa de aprendizado `treino.lr` quando `treino.otimizador` é `adam`, e `SGD` com a mesma taxa e momentum 0,9 (fixo no código) caso contrário. Os dois scripts de experimento usam essa função, para que o mesmo valor do `config.yaml` produza sempre o mesmo otimizador.

### get_device_for_training

Escolhe o dispositivo de execução: o acelerador disponível (por exemplo, CUDA ou MPS), se houver, ou a CPU. O modelo e cada lote de dados precisam estar no mesmo dispositivo, por isso o modelo é movido com `.to(device)` antes de criar o otimizador e cada lote é movido dentro dos laços. Todos os treinos registrados neste trabalho rodaram em CPU.
