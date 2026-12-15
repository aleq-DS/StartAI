import urllib.request
import urllib.parse
import json
import math
import re

STOPWORDS_PADRAO = {
    "eu", "tu", "ele", "ela", "nós", "vocês", "eles", "me", "mim", "comigo",
    "tô", "to", "estou", "está", "esteja", "estava", "ta", "tá", "sou", "fiquei", "ando",
    "faz", "fazer", "feito", "ter", "tenho", "tem", "tinha", "ir", "vou", "vai",
    "hoje", "ontem", "amanhã", "agora", "dia", "vida", "coisa", "vez", "aquilo",
    "de", "do", "da", "dos", "das", "com", "na", "no", "nas", "nos", "em",
    "a", "o", "as", "os", "e", "mas", "porém", "contudo", "todavia", "embora", "apesar",
    "muito", "pouco", "bem", "mal", "um", "uma", "uns", "umas", "meu", "minha", "que", "pra", "pro", "por"
}
NEGACOES = {"não", "nao", "sem", "nem", "nunca"}

# ==============================================================================
# 1. FUNÇÕES MATEMÁTICAS BÁSICAS
# ==============================================================================
def sigmoid(z):
    z = max(-500, min(500, z))
    return 1 / (1 + math.exp(-z))

def softmax(valores, temperatura=1.0):
    max_v = max(valores) if valores else 0.0
    exps = [math.exp(max(-500, min(500, (v - max_v) * temperatura))) for v in valores]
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

def rodar_rede(entradas, memoria):
    saidas_oculta = [
        sigmoid(sum(x * w for x, w in zip(entradas, pesos_n)) + vies_n)
        for pesos_n, vies_n in zip(memoria["pesos_oculta"], memoria["vies_oculta"])
    ]
    saidas_finais = [
        sigmoid(sum(h * w for h, w in zip(saidas_oculta, pesos_s)) + vies_s)
        for pesos_s, vies_s in zip(memoria["pesos_saida"], memoria["vies_saida"])
    ]
    return saidas_finais

# ==============================================================================
# 2. SELF-ATTENTION APRENDIDO (Matrizes W_Q, W_K, W_V + Positional Encoding)
# ==============================================================================
def aplicar_self_attention_qkv(tokens_validos, vetores_brutos, memoria_nlp):
    """
    Executa a camada de Self-Attention usando as matrizes treinadas W_Q, W_K e W_V,
    sem nenhuma regra condicional manual.
    """
    W_Q = memoria_nlp["W_Q"]
    W_K = memoria_nlp["W_K"]
    W_V = memoria_nlp["W_V"]

    n = len(tokens_validos)
    dim = len(vetores_brutos[0])
    escala_dk = 0.5

    X_raw = [list(v) for v in vetores_brutos]
    PE = [positional_encoding(pos, dim) for pos in range(n)]
    X_pos = [[X_raw[i][d] + 0.5 * PE[i][d] for d in range(dim)] for i in range(n)]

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
                penalidade_dist = 0.6 * abs(j - i)
                linha.append((sum(Q[i][d] * K[j][d] for d in range(dim)) / escala_dk) - penalidade_dist)
        scores.append(linha)

    A = [softmax(scores[i]) for i in range(n)]

    print("\n[Self-Attention QKV] Mapa de atenção aprendido pela rede:")
    for i, tok_q in enumerate(tokens_validos):
        if n > 1:
            foco_max = max(A[i])
            idx_max = A[i].index(foco_max)
            print(f"  • '{tok_q:<12}' -> focou mais em '{tokens_validos[idx_max]}' ({foco_max*100:.0f}%)")
        else:
            print(f"  • '{tok_q:<12}' -> token único (sem vizinhos)")

    # Saída da atenção + Conexão Residual (X + Atenção)
    vetores_contextualizados = []
    for i in range(n):
        att_i = [sum(A[i][j] * V[j][d] for j in range(n)) for d in range(dim)]
        vetores_contextualizados.append([X_raw[i][d] + att_i[d] for d in range(dim)])

    return vetores_contextualizados

# ==============================================================================
# 3. API DE DICIONÁRIO COM BUSCA EM 2 SALTOS (2-Hop Semantic Bridge)
# ==============================================================================
def consultar_api_dicionario(palavra, stopwords_ativas):
    palavra_url = urllib.parse.quote(palavra)
    url = f"https://api.dicionario-aberto.net/word/{palavra_url}"
    req = urllib.request.urlopen(url, timeout=4)
    dados = json.loads(req.read().decode("utf-8"))

    if not dados:
        return None, [], []

    xml_bruto = dados[0].get("xml", "")
    definicoes = re.findall(r'<def>(.*?)</def>', xml_bruto, flags=re.DOTALL)
    texto_limpo = " | ".join(re.sub(r'<[^>]+>', ' ', d).strip() for d in definicoes)
    texto_limpo = re.sub(r'[_*]+', '', texto_limpo)
    texto_limpo = re.sub(r'\s+', ' ', texto_limpo)

    tokens_brutos = re.sub(r'[^\w\s]', '', texto_limpo.lower()).split()
    tokens_limpos = [
        t for t in tokens_brutos
        if t not in stopwords_ativas and t not in NEGACOES and t != palavra and len(t) > 2
    ]
    return texto_limpo, tokens_brutos, list(dict.fromkeys(tokens_limpos))

def buscar_ponte_semantica(tokens_brutos, palavra_para_id):
    for idx_def, p_def in enumerate(tokens_brutos):
        if p_def in palavra_para_id and p_def not in NEGACOES:
            janela_anterior = tokens_brutos[max(0, idx_def - 2):idx_def]
            invertido = any(neg in janela_anterior for neg in NEGACOES)
            return p_def, invertido
    return None, False

def aprender_palavra(nova_palavra, memoria_nlp, stopwords_ativas, caminho_json="memoria_embeddings.json"):
    vocabulario = memoria_nlp["vocabulario"]
    embeddings = memoria_nlp["embeddings"]
    palavra_para_id = {p: i for i, p in enumerate(vocabulario)}

    print(f"\n[Aprendizado] Palavra desconhecida: '{nova_palavra}'")
    print("  1) Consultando API do Dicionário Aberto (Salto 1)...")

    definicao_texto, tokens_brutos, candidatos = None, [], []
    try:
        definicao_texto, tokens_brutos, candidatos = consultar_api_dicionario(nova_palavra, stopwords_ativas)
    except Exception:
        pass

    if definicao_texto:
        print(f"  -> Definição: \"{definicao_texto[:130]}...\"")

        p_ancora, invertido = buscar_ponte_semantica(tokens_brutos, palavra_para_id)

        if not p_ancora and candidatos:
            print(f"  2) Investigando 2º salto nos termos extraídos: {', '.join(candidatos[:3])}...")
            for cand in candidatos[:3]:
                try:
                    _, tokens_salto2, _ = consultar_api_dicionario(cand, stopwords_ativas)
                    p_ancora, invertido = buscar_ponte_semantica(tokens_salto2, palavra_para_id)
                    if p_ancora:
                        print(f"  -> Ponte encontrada via '{cand}' -> '{p_ancora}'!")
                        break
                except Exception:
                    continue

        if p_ancora:
            fator = -1.0 if invertido else 1.0
            vetor_novo = [fator * val for val in embeddings[palavra_para_id[p_ancora]]]

            vocabulario.append(nova_palavra)
            embeddings.append(vetor_novo)
            with open(caminho_json, "w") as f:
                json.dump(memoria_nlp, f, indent=2)

            tipo_rel = "oposto a" if invertido else "sinônimo de"
            print(f"  -> Aprendido automaticamente! '{nova_palavra}' = {tipo_rel} '{p_ancora}'.")
            return len(vocabulario) - 1

        if candidatos:
            print(f"  -> Termos candidatos limpos: {', '.join(candidatos[:6])}")
    else:
        print("  -> Nenhuma definição retornada (gíria ou termo composto).")

    conceitos_visiveis = [p for p in vocabulario if p not in NEGACOES]
    print(f"  3) Conceitos na memória: {', '.join(conceitos_visiveis)}")
    opcao = input(f"     Ensinar '{nova_palavra}' por (S)inônimo, (A)ntônimo ou (I)gnorar? [S/A/I]: ").strip().upper()

    if opcao in ("S", "A"):
        ref = input("     Qual conceito acima representa o sentido na frase?: ").strip().lower()
        if ref in palavra_para_id and ref not in NEGACOES:
            fator = -1.0 if opcao == "A" else 1.0
            vetor_novo = [fator * val for val in embeddings[palavra_para_id[ref]]]

            vocabulario.append(nova_palavra)
            embeddings.append(vetor_novo)
            novo_indice = len(vocabulario) - 1
            print(f"  -> Salvo! '{nova_palavra}' = {'antônimo (-1.0)' if opcao == 'A' else 'sinônimo (+1.0)'} de '{ref}'.")

            antonimo_direto = input(f"     Cadastrar antônimo direto de '{nova_palavra}'? (Enter para pular): ").strip().lower()
            if antonimo_direto and antonimo_direto not in vocabulario:
                vocabulario.append(antonimo_direto)
                embeddings.append([-1.0 * val for val in vetor_novo])
                print(f"  -> Bônus! '{antonimo_direto}' salvo como oposto (-1.0) de '{nova_palavra}'.")

            if candidatos and opcao == "S":
                absorver = input(f"     Absorver também os termos ({', '.join(candidatos[:3])}) no mesmo sentido? [S/N]: ").strip().upper()
                if absorver == "S":
                    for cand in candidatos[:3]:
                        if cand not in vocabulario:
                            vocabulario.append(cand)
                            embeddings.append(list(vetor_novo))
                    print("  -> Vocabulário expandido em lote com sucesso!")

            with open(caminho_json, "w") as f:
                json.dump(memoria_nlp, f, indent=2)
            return novo_indice
        else:
            print(f"  -> Referência '{ref}' não encontrada na memória.")
            return None

    stopwords_ativas.add(nova_palavra)
    memoria_nlp["stopwords_aprendidas"] = list(stopwords_ativas - STOPWORDS_PADRAO)
    with open(caminho_json, "w") as f:
        json.dump(memoria_nlp, f, indent=2)
    print(f"  -> '{nova_palavra}' salva na lista permanente de palavras ignoradas.")
    return None

# ==============================================================================
# 4. PIPELINE NLP COMPLETO (Tokenização -> Aprendizado -> Self-Attention QKV -> MLP)
# ==============================================================================
def interpretar_texto(frase, memoria_nlp, stopwords_ativas, caminho_json="memoria_embeddings.json"):
    vocabulario = memoria_nlp["vocabulario"]
    embeddings = memoria_nlp["embeddings"]
    dim = len(embeddings[0])

    tokens_brutos = re.sub(r'[^\w\s]', '', frase.lower()).split()
    tokens_validos = []
    vetores_validos = []

    for token in tokens_brutos:
        if token in stopwords_ativas:
            continue

        if token in vocabulario:
            idx = vocabulario.index(token)
            tokens_validos.append(token)
            vetores_validos.append(embeddings[idx])
        else:
            novo_idx = aprender_palavra(token, memoria_nlp, stopwords_ativas, caminho_json)
            if novo_idx is not None:
                tokens_validos.append(token)
                vetores_validos.append(embeddings[novo_idx])

    if not tokens_validos:
        print("\n[NLP] Nenhum conceito relevante identificado. Assumindo dia comum.")
        return 0, 0, [0.0, 0.0]

    # Aplica o Self-Attention treinado (W_Q, W_K, W_V)
    vetores_contexto = aplicar_self_attention_qkv(tokens_validos, vetores_validos, memoria_nlp)

    vetor_frase = [0.0] * dim
    for vec in vetores_contexto:
        for d in range(dim):
            vetor_frase[d] += vec[d]

    saidas = rodar_rede(vetor_frase, memoria_nlp)
    tem_folga = 1 if saidas[0] >= 0.5 else 0
    tem_dinheiro = 1 if saidas[1] >= 0.5 else 0
    return tem_folga, tem_dinheiro, saidas

# ==============================================================================
# 5. COLETORES DE API REAL (Clima e Trânsito)
# ==============================================================================
def buscar_clima(latitude, longitude):
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={latitude}&longitude={longitude}&current=temperature_2m,weather_code"
    )
    req = urllib.request.urlopen(url, timeout=10)
    dados = json.loads(req.read().decode("utf-8"))
    return dados["current"]["temperature_2m"], dados["current"]["weather_code"]

def buscar_transito_jundiai_santos():
    url = "http://router.project-osrm.org/route/v1/driving/-46.88,-23.18;-46.33,-23.96?overview=false"
    req = urllib.request.urlopen(url, timeout=10)
    dados = json.loads(req.read().decode("utf-8"))
    return dados["routes"][0]["duration"], dados["routes"][0]["distance"] / 1000

# ==============================================================================
# 6. EXECUÇÃO PRINCIPAL DA STARTIA
# ==============================================================================
if __name__ == "__main__":
    try:
        with open("memoria_embeddings.json", "r") as f:
            memoria_nlp = json.load(f)
        with open("memoria_destinos_deep.json", "r") as f:
            memoria_destinos = json.load(f)
    except FileNotFoundError:
        print("ERRO: Certifique-se de rodar 'treinar_embeddings.py' e 'treinar_startia.py' primeiro!")
        exit()

    if "W_Q" not in memoria_nlp:
        print("ERRO: Rode a versão atualizada do 'treinar_embeddings.py' para gerar as matrizes W_Q, W_K e W_V!")
        exit()

    stopwords_ativas = set(STOPWORDS_PADRAO) | set(memoria_nlp.get("stopwords_aprendidas", []))

    print("==================================================")
    print("       STARTIA - SELF-ATTENTION QKV APRENDIDO     ")
    print("==================================================")
    frase_usuario = input("Como está seu dia hoje?\n> ")

    x3_folga, x5_dinheiro, conf_nlp = interpretar_texto(frase_usuario, memoria_nlp, stopwords_ativas)
    print(f"\n[1. Compreensão Final de Texto]")
    print(f"• Folga detectada:    {'Sim' if x3_folga else 'Não'} (confiança: {conf_nlp[0]*100:.0f}%)")
    print(f"• Dinheiro detectado: {'Sim' if x5_dinheiro else 'Não'} (confiança: {conf_nlp[1]*100:.0f}%)")

    print("\n[2. Consultando APIs de Clima e Trânsito...]")
    temp_santos, cod_santos = buscar_clima(-23.96, -46.33)
    x1_santos = 1 if cod_santos <= 3 else 0

    temp_jundiai, cod_jundiai = buscar_clima(-23.18, -46.88)
    x2_jundiai = 1 if cod_jundiai <= 3 else 0

    segundos, km = buscar_transito_jundiai_santos()
    minutos = segundos / 60
    x4_transito = 1 if minutos > 130 else 0

    print(f"• Santos:  {temp_santos}°C (Cód {cod_santos}) -> x1 = {x1_santos}")
    print(f"• Jundiaí: {temp_jundiai}°C (Cód {cod_jundiai}) -> x2 = {x2_jundiai}")
    print(f"• Rota:    {minutos:.0f} min ({km:.0f}km) -> x4 = {x4_transito}")

    vetor_final = [x1_santos, x2_jundiai, x3_folga, x4_transito, x5_dinheiro]
    brutos = rodar_rede(vetor_final, memoria_destinos)
    probs = softmax(brutos, temperatura=5.0)

    destinos = ["IR PARA A PRAIA", "IR PARA O CAMPO", "FICAR EM CASA"]
    vencedor_idx = probs.index(max(probs))

    print("\n==================================================")
    print(f"Vetor Unificado [5 vars]: {vetor_final}")
    print("--------------------------------------------------")
    for nome, p in zip(destinos, probs):
        barra = "█" * int(p * 20)
        print(f"{nome:<16}: {p*100:5.1f}%  {barra}")
    print("--------------------------------------------------")
    print(f"VEREDITO DA STARTIA: {destinos[vencedor_idx]}!")
    print("==================================================")