import math
import json

# ==============================================================================
# 1. MOTOR DE SIMILARIDADE DE COSSENO (Em Python Puro)
# ==============================================================================
def similaridade_cosseno(vec_a, vec_b):
    produto_escalar = sum(a * b for a, b in zip(vec_a, vec_b))
    norma_a = math.sqrt(sum(a * a for a in vec_a))
    norma_b = math.sqrt(sum(b * b for b in vec_b))
    
    if norma_a == 0 or norma_b == 0:
        return 0.0
    return produto_escalar / (norma_a * norma_b)

# ==============================================================================
# 2. EXPLORADOR SEMÂNTICO (Lista Sinônimos e Antônimos no Espaço Vetorial)
# ==============================================================================
def explorar_palavra(palavra, memoria):
    vocabulario = memoria["vocabulario"]
    embeddings = memoria["embeddings"]
    
    if palavra not in vocabulario:
        print(f"A palavra '{palavra}' ainda não está no vocabulário.")
        return
        
    idx_alvo = vocabulario.index(palavra)
    vec_alvo = embeddings[idx_alvo]
    
    ranking = []
    for i, outra_palavra in enumerate(vocabulario):
        if i == idx_alvo:
            continue
        score = similaridade_cosseno(vec_alvo, embeddings[i])
        ranking.append((outra_palavra, score))
        
    # Ordena do mais parecido (+1.0) para o mais oposto (-1.0)
    ranking.sort(key=lambda item: item[1], reverse=True)
    
    print(f"\n==================================================")
    print(f"  MAPA SEMÂNTICO DE: '{palavra.upper()}'")
    print(f"  Coordenadas [4D]: {[round(v, 2) for v in vec_alvo]}")
    print(f"--------------------------------------------------")
    print("  MAIS PARECIDOS (Sinônimos / Mesmo Contexto):")
    for p, score in ranking[:3]:
        print(f"   • {p:<14} -> {score:+.2f} ({score*100:+.0f}%)")
        
    print("\n  MAIS OPOSTOS (Antônimos / Direção Contrária):")
    for p, score in reversed(ranking[-3:]):
        print(f"   • {p:<14} -> {score:+.2f} ({score*100:+.0f}%)")
    print(f"==================================================\n")

# ==============================================================================
# 3. APRENDIZADO ATIVO BIDIRECIONAL (Sinônimo +1.0 ou Antônimo -1.0)
# ==============================================================================
def ensinar_palavra_nova(nova_palavra, memoria, caminho_json="memoria_embeddings.json"):
    vocabulario = memoria["vocabulario"]
    embeddings = memoria["embeddings"]
    
    print(f"\n[Aprendizado Ativo] Ensinando '{nova_palavra}'...")
    print(f"Vocabulário atual: {', '.join(vocabulario)}")
    
    tipo = input("Você quer ensinar por (S)inônimo ou (A)ntônimo? [S/A]: ").strip().upper()
    referencia = input("Qual palavra conhecida será a referência?: ").strip().lower()
    
    if referencia not in vocabulario:
        print("Palavra de referência não encontrada.")
        return
        
    vec_ref = embeddings[vocabulario.index(referencia)]
    
    if tipo == "A":
        # Multiplica cada dimensão por -1.0 para apontar na direção oposta (180 graus)!
        novo_vetor = [-1.0 * val for val in vec_ref]
        relacao = "oposto a"
    else:
        # Clona o vetor na mesma direção (0 graus)
        novo_vetor = list(vec_ref)
        relacao = "parecido com"
        
    vocabulario.append(nova_palavra)
    embeddings.append(novo_vetor)
    
    with open(caminho_json, "w") as f:
        json.dump(memoria, f, indent=2)
        
    print(f"-> Sucesso! '{nova_palavra}' foi salva como {relacao} '{referencia}'.")

# ==============================================================================
# 4. MENU INTERATIVO DE TESTE
# ==============================================================================
if __name__ == "__main__":
    with open("memoria_embeddings.json", "r") as f:
        memoria = json.load(f)
        
    while True:
        comando = input("\nDigite uma palavra para explorar (ou 'ensinar' / 'sair'): ").strip().lower()
        if comando == "sair":
            break
        elif comando == "ensinar":
            nova = input("Qual palavra nova deseja ensinar?: ").strip().lower()
            if nova and nova not in memoria["vocabulario"]:
                ensinar_palavra_nova(nova, memoria)
            else:
                print("Palavra inválida ou já existente.")
        else:
            explorar_palavra(comando, memoria)