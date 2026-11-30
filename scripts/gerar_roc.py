"""
Trabalho de IA 2026 - Objetivo 2 (CNN com Fashion MNIST)

Integrantes:
    Lucas Neves Souza, Nro. USP: 15577627
    Willian Jefferson Farias, Nro. USP: 15642665

gerar_roc.py: gera a curva ROC e a AUC de cada par da tarefa binária a partir do
saidas_teste.csv já salvo (não precisa treinar nem carregar os pesos).

Saídas:
    outputs/binary/<par>/roc_curva.png    uma curva por par
    outputs/binary/roc_pares.png          as curvas dos pares juntas

Uso (a partir da raiz do projeto):
    python scripts/gerar_roc.py
"""

import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

import evaluate
import utils

COMPARATIVO_PNG = "roc_pares.png"


def ler_saidas(pasta):
    """Lê o saidas_teste.csv de um par. Devolve (rótulos reais, logits (N, 2), [nome 0, nome 1])."""
    caminho = Path(pasta) / utils.SAIDAS_TESTE_CSV
    if not caminho.is_file():
        raise FileNotFoundError(f"não encontrei {caminho}. Rode o experimento antes.")

    rotulos, logits, nomes = [], [], {}
    with open(caminho, "r", encoding="utf-8", newline="") as arquivo:
        for linha in csv.DictReader(arquivo):
            rotulo = int(linha["rotulo_real"])
            rotulos.append(rotulo)
            logits.append([float(linha["logit_0"]), float(linha["logit_1"])])
            nomes[rotulo] = linha["classe_real"]
    return np.array(rotulos), np.array(logits), [nomes[0], nomes[1]]


def gerar_roc_do_par(pasta):
    """Gera roc_curva.png na pasta do par. Devolve (nomes, fpr, tpr, auc)."""
    rotulos, logits, nomes = ler_saidas(pasta)
    fpr, tpr, auc = evaluate.calcular_roc(rotulos, evaluate.pontuacao_classe_positiva(logits))

    # Ponto de operação (limiar da previsão): matriz de confusão a partir dos rótulos e logits
    previsoes = logits.argmax(axis=1)
    matriz = evaluate.calcular_metricas(rotulos, previsoes, nomes)["matriz"]

    evaluate.salvar_curva_roc(fpr, tpr, auc, Path(pasta) / utils.ROC_CURVA_PNG, nomes,
                              "Curva ROC (teste): " + " vs ".join(nomes),
                              ponto=evaluate.ponto_de_operacao(matriz))
    return nomes, fpr, tpr, auc


def salvar_roc_comparativo(curvas, caminho):
    """Desenha as curvas ROC de todos os pares no mesmo gráfico. curvas: lista de (nomes, fpr, tpr, auc)."""
    fig = Figure(figsize=(6.5, 6), layout="constrained")
    ax = fig.subplots()

    for nomes, fpr, tpr, auc in curvas:
        ax.plot(fpr, tpr, linewidth=2, label=f"{nomes[0]} vs {nomes[1]} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chute (AUC = 0,5)")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.set_title("Curvas ROC (teste): pares da tarefa binária")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    caminho = Path(caminho)
    fig.savefig(caminho, dpi=150)
    return caminho


def main():
    pastas = sorted(p.parent for p in (utils.OUTPUTS_DIR / "binary").glob(f"*/{utils.SAIDAS_TESTE_CSV}"))
    if not pastas:
        sys.exit("nenhum par encontrado em outputs/binary/. Rode scripts/run_binary.py antes.")

    curvas = []
    for pasta in pastas:
        nomes, fpr, tpr, auc = gerar_roc_do_par(pasta)
        curvas.append((nomes, fpr, tpr, auc))
        print(f"{pasta.name:<24} AUC = {auc:.4f}  ->  {pasta / utils.ROC_CURVA_PNG}")

    comparativo = salvar_roc_comparativo(curvas, utils.OUTPUTS_DIR / "binary" / COMPARATIVO_PNG)
    print(f"Comparativo: {comparativo}")


if __name__ == "__main__":
    main()
