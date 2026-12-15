import math
import random
import json
import re

def sigmoid(z):
    z = max(-500, min(500, z))
    return 1 / (1 + math.exp(-z))

def derivada_sigmoid(s):
    return s * (1 - s)

def softmax(valores):
    max_v = max(valores) if valores else 0.0
    exps = [math.exp(max(-500, min(500, v - max_v))) for v in valores]
    soma = sum(exps)
    return [e / soma for e in exps] if soma > 0 else [0.0 for _ in valores]

def mat_vec_mul(mat, vec):
    return [sum(mat[r][c] * vec[c] for c in range(len(vec))) for r in range(len(mat))]

def positional_encoding(pos, dim):
    pe = []
    for d in range(dim):
        angulo = pos / (5.0 ** ((2 * (d // 2)) / dim))
        pe.append(math.sin(angulo) if d % 2 == 0 else math.cos(angulo))
    return pe

# ==============================================================================
# 1. VOCABULÁRIO E DATASET
# ==============================================================================
vocabulario = [
    "folga", "livre", "feriado", "descanso",
    "trabalho", "trabalhando", "ocupado", "expediente", "chefe",
    "grana", "dinheiro", "pagou", "recebi", "rico",
    "duro", "liso", "quebrado", "zerado",
    "tranquilo", "paz", "leve", "bom",
    "não", "nao", "sem", "nem", "nunca", "pouco"
]

palavra_para_id = {p: i for i, p in enumerate(vocabulario)}
DIM = 4
ESCALA_DK = 0.5  # Escala mais baixa deixa o Softmax mais focado/afiado

random.seed(42)
embeddings = [[random.uniform(-0.4, 0.4) for _ in range(DIM)] for _ in range(len(vocabulario))]
W_Q = [[random.uniform(-0.4, 0.4) for _ in range(DIM)] for _ in range(DIM)]
W_K = [[random.uniform(-0.4, 0.4) for _ in range(DIM)] for _ in range(DIM)]
W_V = [[random.uniform(-0.4, 0.4) for _ in range(DIM)] for _ in range(DIM)]

frases_treino = [
    ("folga",                       [1, 0]),
    ("livre",                       [1, 0]),
    ("feriado descanso",            [1, 0]),
    ("rico",                        [0, 1]),
    ("dinheiro grana",              [0, 1]),
    ("recebi pagou",                [0, 1]),
    ("folga recebi dinheiro",       [1, 1]),
    ("livre grana rico",            [1, 1]),

    ("trabalho",                    [0, 0]),
    ("trabalhando ocupado",         [0, 0]),
    ("expediente chefe",            [0, 0]),
    ("duro",                        [0, 0]),
    ("liso quebrado",               [0, 0]),
    ("folga duro",                  [1, 0]),
    ("livre liso",                  [1, 0]),
    ("trabalhando dinheiro",        [0, 1]),

    ("tranquilo paz",               [0, 0]),
    ("leve bom",                    [0, 0]),
    ("tranquilo trabalho",          [0, 0]),

    ("não folga",                   [0, 0]),
    ("nao livre",                   [0, 0]),
    ("nunca folga",                 [0, 0]),
    ("sem folga",                   [0, 0]),
    ("sem dinheiro",                [0, 0]),
    ("sem grana",                   [0, 0]),
    ("pouco dinheiro",              [0, 0]),
    ("não folga recebi dinheiro",   [0, 1]),
    ("folga sem grana",             [1, 0]),
    ("tranquilo sem grana leve",    [0, 0]),
]

def extrair_ids(frase):
    tokens = re.sub(r'[^\w\s]', '', frase.lower()).split()
    return [palavra_para_id[t] for t in tokens if t in palavra_para_id]

num_oculta = 4
num_saidas = 2
pesos_oculta = [[random.uniform(-0.8, 0.8) for _ in range(DIM)] for _ in range(num_oculta)]
vies_oculta = [random.uniform(-0.5, 0.5) for _ in range(num_oculta)]
pesos_saida = [[random.uniform(-0.8, 0.8) for _ in range(num_oculta)] for _ in range(num_saidas)]
vies_saida = [random.uniform(-0.5, 0.5) for _ in range(num_saidas)]

def forward_nlp(ids):
    n = len(ids)
    X_raw = [list(embeddings[idx]) for idx in ids]
    PE = [positional_encoding(pos, DIM) for pos in range(n)]
    X_pos = [[X_raw[i][d] + 0.5 * PE[i][d] for d in range(DIM)] for i in range(n)]

    Q = [mat_vec_mul(W_Q, x) for x in X_pos]
    K = [mat_vec_mul(W_K, x) for x in X_pos]
    V = [mat_vec_mul(W_V, x) for x in X_pos]

    scores = []
    for i in range(n):
        linha = []
        for j in range(n):
            if n > 1 and i == j:
                linha.append(-1e9)
            else:
                # Viés posicional leve favorecendo tokens vizinhos imediatos
                penalidade_dist = 0.6 * abs(j - i)
                linha.append((sum(Q[i][d] * K[j][d] for d in range(DIM)) / ESCALA_DK) - penalidade_dist)
        scores.append(linha)

    A = [softmax(scores[i]) for i in range(n)]
    Z = []
    for i in range(n):
        att_i = [sum(A[i][j] * V[j][d] for j in range(n)) for d in range(DIM)]
        Z.append([X_raw[i][d] + att_i[d] for d in range(DIM)])

    vetor_frase = [sum(Z[i][d] for i in range(n)) for d in range(DIM)]
    h = [sigmoid(sum(vetor_frase[d] * pesos_oculta[k][d] for d in range(DIM)) + vies_oculta[k]) for k in range(num_oculta)]
    saidas = [sigmoid(sum(h[k] * pesos_saida[m][k] for k in range(num_oculta)) + vies_saida[m]) for m in range(num_saidas)]
    return X_raw, X_pos, Q, K, V, A, vetor_frase, h, saidas

# ==============================================================================
# 2. TREINAMENTO
# ==============================================================================
taxa = 0.08
for _ in range(10000):
    for frase, esperado in frases_treino:
        ids = extrair_ids(frase)
        if not ids:
            continue
        n = len(ids)
        X_raw, X_pos, Q, K, V, A, vetor_frase, h, saidas = forward_nlp(ids)

        grad_saida = [(esperado[m] - saidas[m]) * derivada_sigmoid(saidas[m]) for m in range(num_saidas)]
        grad_oculta = [sum(grad_saida[m] * pesos_saida[m][k] for m in range(num_saidas)) * derivada_sigmoid(h[k]) for k in range(num_oculta)]
        grad_vetor_frase = [sum(grad_oculta[k] * pesos_oculta[k][d] for k in range(num_oculta)) for d in range(DIM)]

        for m in range(num_saidas):
            for k in range(num_oculta):
                pesos_saida[m][k] += taxa * grad_saida[m] * h[k]
            vies_saida[m] += taxa * grad_saida[m]
        for k in range(num_oculta):
            for d in range(DIM):
                pesos_oculta[k][d] += taxa * grad_oculta[k] * vetor_frase[d]
            vies_oculta[k] += taxa * grad_oculta[k]

        dZ = [list(grad_vetor_frase) for _ in range(n)]
        dX = [list(grad_vetor_frase) for _ in range(n)]

        dV = [[0.0] * DIM for _ in range(n)]
        dA = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                dA[i][j] = sum(dZ[i][d] * V[j][d] for d in range(DIM))
                for d in range(DIM):
                    dV[j][d] += A[i][j] * dZ[i][d]

        dScores = [[0.0] * n for _ in range(n)]
        for i in range(n):
            soma_da_a = sum(dA[i][j] * A[i][j] for j in range(n))
            for j in range(n):
                if not (n > 1 and i == j):
                    dScores[i][j] = A[i][j] * (dA[i][j] - soma_da_a) / ESCALA_DK

        dQ = [[sum(dScores[i][j] * K[j][d] for j in range(n)) for d in range(DIM)] for i in range(n)]
        dK = [[sum(dScores[i][j] * Q[i][d] for j in range(n)) for d in range(DIM)] for j in range(n)]

        for i in range(n):
            for r in range(DIM):
                for c in range(DIM):
                    dX[i][c] += dQ[i][r] * W_Q[r][c] + dK[i][r] * W_K[r][c] + dV[i][r] * W_V[r][c]
                    W_Q[r][c] += taxa * dQ[i][r] * X_pos[i][c]
                    W_K[r][c] += taxa * dK[i][r] * X_pos[i][c]
                    W_V[r][c] += taxa * dV[i][r] * X_pos[i][c]

        for idx_pos, vocab_id in enumerate(ids):
            for d in range(DIM):
                embeddings[vocab_id][d] += taxa * dX[idx_pos][d]

# ==============================================================================
# 3. AUDITORIA DE ATENÇÃO + PREVISÕES REAIS
# ==============================================================================
print("==================================================================")
print("        AUDITORIA QKV + PREVISÕES DE CONTEXTO                     ")
print("==================================================================")
frases_auditoria = [
    "não folga recebi dinheiro",
    "folga sem grana",
    "tranquilo sem grana leve"
]
for f_teste in frases_auditoria:
    ids_t = extrair_ids(f_teste)
    tokens_t = [vocabulario[i] for i in ids_t]
    _, _, _, _, _, A_t, _, _, s_t = forward_nlp(ids_t)
    print(f"\nFrase: '{f_teste}'")
    print(f"  -> Saída NLP: Folga={s_t[0]*100:.0f}% | Dinheiro={s_t[1]*100:.0f}%")
    print(f"  -> Foco de '{tokens_t[0]}': " + ", ".join(f"{tok}={p*100:.0f}%" for tok, p in zip(tokens_t, A_t[0])))

with open("memoria_embeddings.json", "w") as f:
    json.dump({
        "vocabulario": vocabulario,
        "embeddings": embeddings,
        "W_Q": W_Q,
        "W_K": W_K,
        "W_V": W_V,
        "pesos_oculta": pesos_oculta,
        "vies_oculta": vies_oculta,
        "pesos_saida": pesos_saida,
        "vies_saida": vies_saida
    }, f, indent=2)
print("\n==================================================================")
print("Salvo em 'memoria_embeddings.json'!")