import urllib.request
import urllib.parse
import json
import re

def aprender_via_dicionario(nova_palavra, memoria_nlp, caminho_json="memoria_embeddings.json"):
    vocabulario = memoria_nlp["vocabulario"]
    embeddings = memoria_nlp["embeddings"]
    palavra_para_id = {p: i for i, p in enumerate(vocabulario)}

    print(f"[Auto-Aprendizado] Palavra '{nova_palavra}' desconhecida. Consultando dicionário online...")

    try:
        palavra_url = urllib.parse.quote(nova_palavra)
        url = f"https://api.dicionario-aberto.net/word/{palavra_url}"
        req = urllib.request.urlopen(url, timeout=5)
        dados = json.loads(req.read().decode("utf-8"))

        if dados:
            # Extrai o texto XML/HTML da definição retornada pela API
            xml_bruto = dados[0].get("xml", "")
            texto_definicao = re.sub(r'<[^>]+>', ' ', xml_bruto).lower()
            palavras_definicao = re.sub(r'[^\w\s]', '', texto_definicao).split()

            # Procura se alguma palavra que a StartIA JÁ CONHECE aparece na definição!
            for p_def in palavras_definicao:
                if p_def in palavra_para_id:
                    vetor_clonado = list(embeddings[palavra_para_id[p_def]])
                    vocabulario.append(nova_palavra)
                    embeddings.append(vetor_clonado)

                    with open(caminho_json, "w") as f:
                        json.dump(memoria_nlp, f, indent=2)

                    print(f"-> Conectado via Dicionário! '{nova_palavra}' foi associada a '{p_def}'.")
                    return len(vocabulario) - 1

    except Exception as e:
        print(f"-> Falha ao consultar dicionário ({e}).")

    # Plano B: Se a API não encontrou âncora conhecida, pergunta ao humano!
    print(f"-> Não achei conexão automática. Palavras conhecidas: {', '.join(vocabulario[:10])}...")
    sinonimo = input(f"Qual palavra conhecida tem sentido parecido com '{nova_palavra}'? (ou Enter): ").strip().lower()
    if sinonimo in palavra_para_id:
        vocabulario.append(nova_palavra)
        embeddings.append(list(embeddings[palavra_para_id[sinonimo]]))
        with open(caminho_json, "w") as f:
            json.dump(memoria_nlp, f, indent=2)
        print(f"-> Aprendido com você! '{nova_palavra}' = '{sinonimo}'.")
        return len(vocabulario) - 1

    return None