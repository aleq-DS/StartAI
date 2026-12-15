import math
import random
import json
import re

def sigmoid(z):
    # Proteção contra overflow matemático em valores extremos
    z = max(-500, min(500, z))
    return 1 / (1 + math.exp(-z))

def derivada_sigmoid(s):
    return s * (1 - s)

def treinar_mlp(dados, num_entradas, num_oculta, num_saidas, epocas=5000, taxa=0.5):
    random.seed(42)
    pesos_oculta = [[random.uniform(-1, 1) for _ in range(num_entradas)] for _ in range(num_oculta)]
    vies_oculta = [random.uniform(-1, 1) for _ in range(num_oculta)]

    pesos_saida = [[random.uniform(-1, 1) for _ in range(num_oculta)] for _ in range(num_saidas)]
    vies_saida = [random.uniform(-1, 1) for _ in range(num_saidas)]

    for _ in range(epocas):
        for entradas, esperado in dados:
            # Forward
            h = [sigmoid(sum(x * w for x, w in zip(entradas, pesos_oculta[i])) + vies_oculta[i]) for i in range(num_oculta)]
            saidas = [sigmoid(sum(o * w for o, w in zip(h, pesos_saida[k])) + vies_saida[k]) for k in range(num_saidas)]

            # Backpropagation
            grad_saida = [(esperado[k] - saidas[k]) * derivada_sigmoid(saidas[k]) for k in range(num_saidas)]
            grad_oculta = [
                sum(grad_saida[k] * pesos_saida[k][i] for k in range(num_saidas)) * derivada_sigmoid(h[i])
                for i in range(num_oculta)
            ]

            # Atualização
            for k in range(num_saidas):
                for i in range(num_oculta):
                    pesos_saida[k][i] += taxa * grad_saida[k] * h[i]
                vies_saida[k] += taxa * grad_saida[k]

            for i in range(num_oculta):
                for j in range(num_entradas):
                    pesos_oculta[i][j] += taxa * grad_oculta[i] * entradas[j]
                vies_oculta[i] += taxa * grad_oculta[i]

    return {
        "pesos_oculta": pesos_oculta,
        "vies_oculta": vies_oculta,
        "pesos_saida": pesos_saida,
        "vies_saida": vies_saida
    }

# ==============================================================================
# 1. TREINANDO O CÉREBRO 1: ENTENDEDOR DE TEXTO (NLP)
# ==============================================================================
vocabulario = [
    "folga", "livre", "feriado", "fim", "semana",
    "trabalho", "trabalhando", "ocupado", "expediente",
    "grana", "dinheiro", "pagou", "recebi", "rico",
    "duro", "liso", "sem", "quebrado", "zerado"
]

def frase_para_vetor(frase):
    tokens = re.sub(r'[^\w\s]', '', frase.lower()).split()
    return [1 if p in tokens else 0 for p in vocabulario]

frases_treino = [
    ("estou de folga e recebi meu dinheiro",      [1, 1]),
    ("hoje estou livre e com grana",             [1, 1]),
    ("chegou o fim de semana e pagou o salario", [1, 1]),
    ("tô de folga mas tô duro",                  [1, 0]),
    ("hoje estou livre mas estou liso",          [1, 0]),
    ("feriado bom mas sem grana e quebrado",     [1, 0]),
    ("tô de folga porém zerado de dinheiro",     [1, 0]),
    ("estou trabalhando hoje mas tenho grana",   [0, 1]),
    ("em pleno expediente mas recebi dinheiro",  [0, 1]),
    ("ocupado no trabalho e ainda estou liso",   [0, 0]),
    ("sem folga e sem dinheiro hoje",            [0, 0]),
]

dados_nlp = [(frase_para_vetor(f), y) for f, y in frases_treino]
memoria_nlp = treinar_mlp(dados_nlp, len(vocabulario), 6, 2, epocas=4000)
memoria_nlp["vocabulario"] = vocabulario

with open("memoria_nlp.json", "w") as f:
    json.dump(memoria_nlp, f, indent=2)

# ==============================================================================
# 2. TREINANDO O CÉREBRO 2: DECISÃO DE DESTINO (Praia, Campo, Casa)
# ==============================================================================
# Entradas: [Clima Santos, Clima Jundiaí, Folga, Trânsito Praia, Dinheiro]
# Saídas:   [1, 0, 0] = Praia | [0, 1, 0] = Campo | [0, 0, 1] = Casa
dados_destinos = [
    # PRAIA (Sol Santos + Folga + Sem Trânsito + Com Grana)
    ([1, 1, 1, 0, 1], [1, 0, 0]),
    ([1, 0, 1, 0, 1], [1, 0, 0]),

    # CAMPO (Sol em Jundiaí + Folga + Sem Grana OU Trânsito pra Praia)
    ([1, 1, 1, 0, 0], [0, 1, 0]),
    ([0, 1, 1, 0, 0], [0, 1, 0]),
    ([1, 1, 1, 1, 0], [0, 1, 0]),
    ([1, 1, 1, 1, 1], [0, 1, 0]),

    # CASA (Sem folga, Chuva geral, ou Chuva no campo + Sem grana)
    ([1, 1, 0, 0, 1], [0, 0, 1]),
    ([1, 1, 0, 0, 0], [0, 0, 1]),
    ([0, 0, 1, 0, 1], [0, 0, 1]),
    ([0, 0, 1, 0, 0], [0, 0, 1]),
    ([0, 0, 0, 1, 0], [0, 0, 1]),
    ([1, 0, 1, 0, 0], [0, 0, 1]),  # Caso de borda corrigido!
    ([1, 0, 1, 1, 0], [0, 0, 1]),  # Caso de borda corrigido!
]

memoria_destinos = treinar_mlp(dados_destinos, 5, 4, 3, epocas=8000)

with open("memoria_destinos_deep.json", "w") as f:
    json.dump(memoria_destinos, f, indent=2)

print("Ambos os cérebros (NLP + Decisão) foram treinados e salvos com sucesso!")