"""
Trabalho de IA 2026 - Objetivo 2 (CNN com Fashion MNIST)

Integrantes:
    Lucas Neves Souza, Nro. USP: 15577627
    Willian Jefferson Farias, Nro. USP: 15642665

train.py: lógica de treinamento (laço de épocas, função de erro, otimizador e validação).
"""

import torch
import copy
import platform
import time
from tqdm import tqdm

# Classe para implementar a parada antecipada
class EarlyStopping:
    def __init__(self, model, patience=5, delta=0, verbose=False):
        self.model = model
        self.patience = patience # número de épocas consecutivas sem melhora antes de interromper o treino
        self.delta = delta # melhoria mínima exigida na perda de validação
        self.verbose = verbose # indica se mensagens adicionais de depuração serão exibidas
        self.best_loss = None
        self.best_state = None
        self.no_improvement_count = 0
        self.stop_training = False

    def check_early_stop(self, val_loss):

        if self.best_loss is None or val_loss < self.best_loss - self.delta:
            # Guardando a melhor loss que apareceu durante a validação
            self.best_loss = val_loss
            self.best_state = copy.deepcopy(self.model.state_dict())  # cópia dos melhores pesos
            # Zerando contador de ausência de melhorias, dado que uma melhoria aconteceu
            self.no_improvement_count = 0
        else:
            # Sempre que a validation loss falhar na melhoria além do delta,
            # incrementamos no_improvement_count
            self.no_improvement_count += 1

            # Se alcançarmos o limite da paciência, fazemos a parada
            if self.no_improvement_count >= self.patience:
                self.stop_training = True

                # Opção verbosa, para ajudar com depuração
                if self.verbose:
                    print("Fazendo a parada antecipada, dado que melhorias não foram observadas")

# Cria o otimizador utilizando o tipo e a taxa de aprendizado definidos em config.yaml
def build_optimizer(modelo, config):
    t = config["treino"]
    if t["otimizador"] == "adam":
        return torch.optim.Adam(modelo.parameters(), lr=t["lr"])
    return torch.optim.SGD(modelo.parameters(), lr=t["lr"], momentum=0.9)

# Função para treinar modelo, se possível, com um acelerador, e.g. CUDA, MPS, MTIA ou XPU
def get_device_for_training():
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Usando o dispositivo: {device}")
    return device


def _synchronize_device(device):
    """Aguarda operações assíncronas do acelerador antes de medir o tempo."""
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        torch.cuda.synchronize(device_obj)
    elif device_obj.type in ("mps", "xpu", "mtia"):
        backend = getattr(torch, device_obj.type, None)
        synchronize = getattr(backend, "synchronize", None)
        if callable(synchronize):
            synchronize() if device_obj.type == "mps" else synchronize(device_obj)


def _describe_device(device):
    """Retorna um identificador mais informativo do hardware utilizado."""
    device_obj = torch.device(device)
    if device_obj.type == "cuda":
        return f"cuda: {torch.cuda.get_device_name(device_obj)}"
    if device_obj.type == "xpu" and hasattr(torch, "xpu"):
        try:
            return f"xpu: {torch.xpu.get_device_name(device_obj)}"
        except (AttributeError, RuntimeError):
            return str(device_obj)
    if device_obj.type == "mps":
        return "mps (Apple Metal)"
    if device_obj.type == "cpu":
        nome = platform.processor()
        if not nome and platform.system() == "Linux":
            try:
                with open("/proc/cpuinfo", encoding="utf-8") as arquivo:
                    for linha in arquivo:
                        if linha.lower().startswith(("model name", "hardware")):
                            nome = linha.split(":", 1)[-1].strip()
                            if nome:
                                break
            except OSError:
                pass
        nome = nome or platform.machine() or "CPU"
        return f"cpu ({nome})"
    return str(device_obj)

# Laço de repetição para treinamento
def train_loop(train_dataloader, model, loss_function, optimizer, device):

    # Selecionando modo de treino do modelo
    model.train()

    size = len(train_dataloader.dataset)

    # Definindo perda média e acertos acumulados do treinamento
    loss_treino, correct = 0, 0

    # Barra para acompanhar o progresso do treino
    barra = tqdm(train_dataloader, desc="Treino")

    for (X, y) in barra:

        # Utilizando dispositivo de aceleração
        X, y = X.to(device), y.to(device)

        # Computando predição e perda
        prediction = model(X)
        loss = loss_function(prediction, y)

        # Realizando Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Incrementando para dividir depois
        loss_treino += loss.item()
        correct += (prediction.argmax(1) == y).sum().item()

        barra.set_postfix(perda=f"{loss.item():.4f}")   # mostra a perda na própria barra


    # Realizando a divisão da soma pela quantidade de batchs
    loss_treino /= len(train_dataloader)
    acc_treino = correct / size

    return loss_treino, acc_treino

# Laço de repetição para teste
def test_loop(test_dataloader, model, loss_function, device, imprimir=True):

    # Selecionando o modo de avaliação do modelo
    model.eval()
    size = len(test_dataloader.dataset)
    num_batches = len(test_dataloader)
    test_loss, correct = 0, 0

    with torch.no_grad():
        for X, y in test_dataloader:

            # Utilizando dispositivo de aceleração
            X, y = X.to(device), y.to(device)

            # Gerando predição
            pred = model(X)
            test_loss += loss_function(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size

    if imprimir:
        print(f"Teste | perda: {test_loss:>8f} | acurácia: {100*correct:.2f}%\n")

    return test_loss, correct


# Função principal de treinamento do modelo, com parada antecipada
def model_training(
    model,
    train_dataloader,
    validation_dataloader,
    test_dataloader,
    loss_function,
    optimizer,
    device,
    config
):
    # Buscando os hiperparâmetros definidos no config.yaml
    patience = config["parada"]["patience"] # Número de paciência
    delta = config["parada"]["delta"] # mudança mínima na perda
    verbose = config["parada"]["verbose"] # com ou sem print de depuração
    epochs = config["treino"]["epocas"] # número máximo de épocas de treinamento

    # Inicializando mecanismo de parada antecipada
    early_stopping = EarlyStopping(model, patience=patience, delta=delta, verbose=verbose)

    # Definindo lista de histórico
    historico = []

    # Mede o tempo de treinamento + validação; sincroniza aceleradores para
    # contabilizar também operações CUDA/MPS/XPU executadas de forma assíncrona.
    _synchronize_device(device)
    inicio_treinamento = time.perf_counter()

    for t in range(epochs):
        print(f"Época {t+1}/{epochs}\n-------------------")
        loss_treino, acc_treino = train_loop(train_dataloader, model, loss_function, optimizer, device)
        val_loss, val_acc = test_loop(validation_dataloader, model, loss_function, device, imprimir=False)

        # Resumo da época: treino e validação lado a lado
        print(f"Treino    | perda: {loss_treino:>8f} | acurácia: {100*acc_treino:.2f}%")
        print(f"Validação | perda: {val_loss:>8f} | acurácia: {100*val_acc:.2f}%\n")

        # Verificando condição da parada antecipada
        early_stopping.check_early_stop(val_loss)

        # Atribuindo na lista para devolver depois
        historico.append({"epoca": t + 1, "loss_treino": loss_treino, "acc_treino": acc_treino,
                          "loss_val": val_loss, "acc_val": val_acc})

        # Aplicando a parada, se for o caso
        if early_stopping.stop_training:
            print(f"Parando antecipadamente na época: {t+1}")
            break

    if early_stopping.best_state is not None:
        print("Restaurando os pesos da melhor época")
        model.load_state_dict(early_stopping.best_state)

    _synchronize_device(device)
    tempo_treinamento_s = time.perf_counter() - inicio_treinamento
    dispositivo = _describe_device(device)

    # O histórico é salvo pelo script de execução em erro_por_iteracao.csv.
    # Repetir os metadados em cada linha mantém a estrutura compatível com save_csv.
    for registro in historico:
        registro["tempo_treinamento_s"] = tempo_treinamento_s
        registro["dispositivo"] = dispositivo

    print(f"Tempo de treinamento (treino + validação): {tempo_treinamento_s:.2f} s | dispositivo: {dispositivo}")

    
    test_loop(test_dataloader, model, loss_function, device)
    print("Finalizado!")

    return historico
