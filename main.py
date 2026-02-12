import pandas as pd
from collections import Counter

from authors import aplicar_normalizacao  # seu módulo de autores

import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

# ✅ NOVO: relatorios via PDF (mesmo que estejam em relatorios_word/)
from extract_reports import processar_relatorios_pdf

# ✅ NOVO: learning_gc atualizado
from learning_gc import (
    avaliar_relatorios,
    resumo_aprendizagem,
    inteligencia_aprendizagem,
    por_mes,
    por_pesquisador,
)

# -----------------------------------
# 1️⃣ Ler planilha Excel
# -----------------------------------
df = pd.read_excel("data/producao_cientifica.xlsx")
df.columns = df.columns.str.strip().str.lower()

# -----------------------------------
# ⚠️ IMPORTANTE: colunas reais
# -----------------------------------
COL_AUTORES = "autores (equipe/pesquisadores responsáveis)"
COL_TEMA = "tema/objetivos"
COL_STATUS = "status"
COL_TITULO = "título provisório"
COL_PERIODICO = "periódico alvo com if ou abs/evento"

# -----------------------------------
# ✅ Normalização de autores
# -----------------------------------
df = aplicar_normalizacao(df, COL_AUTORES)
COL_AUTORES_NORM = "autores_normalizados"
COL_AUTORES_REVISAR = "autores_revisar"

# ============================================================
# 🧠 GC: Temática (texto livre -> clusters gerenciais)
# ============================================================

STOPWORDS_PT = [
    "a","o","os","as","um","uma","uns","umas",
    "de","do","da","dos","das","em","no","na","nos","nas",
    "para","por","com","sem","sobre","entre","até","após","antes",
    "e","ou","mas","também","ainda","já","não","sim",
    "que","quem","qual","quais","quando","como","onde",
    "se","ao","aos","à","às","ser","estar","ter","têm","há",
    "sua","seu","suas","seus","nossa","nosso","nossos","nossas",
    "este","esta","estes","estas","isso","isto","aquele","aquela",
    "mais","menos","muito","pouco","todo","toda","todos","todas",
    "cada","outro","outra","outros","outras",
    # comuns em objetivos acadêmicos (reduz ruído)
    "analisar","avaliar","investigar","estudar","propor","desenvolver","apresentar",
    "contexto","objetivo","objetivos","metodologia","resultados","pesquisa","estudo",
]

def _limpar_texto_tema(s: str) -> str:
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _shannon_entropy(counts: np.ndarray) -> float:
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def _hhi(counts: np.ndarray) -> float:
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return float((p ** 2).sum())

def aplicar_gestao_tematica_gc(
    df: pd.DataFrame,
    col_tema: str,
    n_clusters: int = 8,
    top_terms: int = 6
) -> pd.DataFrame:
    """
    Cria colunas:
      - tema_texto_limpo
      - tema_cluster_id
      - tema_cluster_label
    """
    df = df.copy()
    df["tema_texto_limpo"] = df[col_tema].apply(_limpar_texto_tema)

    corpus = df["tema_texto_limpo"].fillna("").tolist()
    n_docs = len([c for c in corpus if c.strip()])

    if n_docs < 3:
        df["tema_cluster_id"] = -1
        df["tema_cluster_label"] = "Sem cluster (dados insuficientes)"
        return df

    n_clusters = max(2, min(n_clusters, n_docs))

    vectorizer = TfidfVectorizer(
        max_features=500,
        ngram_range=(1, 2),
        stop_words=STOPWORDS_PT,
        token_pattern=r"(?u)\b[a-zA-ZÀ-ÿ]{3,}\b"
    )
    X = vectorizer.fit_transform(corpus)

    km = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42)
    df["tema_cluster_id"] = km.fit_predict(X)

    terms = np.array(vectorizer.get_feature_names_out())
    centers = km.cluster_centers_
    labels = {}

    for i in range(n_clusters):
        top_idx = centers[i].argsort()[::-1][:top_terms]
        top_words = [w for w in terms[top_idx] if w]
        labels[i] = " | ".join(top_words) if top_words else f"Cluster {i}"

    df["tema_cluster_label"] = df["tema_cluster_id"].map(labels)
    return df

def diagnostico_concentracao_tematica_gc(df: pd.DataFrame) -> dict:
    counts = df["tema_cluster_id"].value_counts().sort_values(ascending=False)
    arr = counts.values.astype(float)
    return {
        "num_clusters": int(counts.shape[0]),
        "top1_share": float(arr[0] / arr.sum()) if arr.sum() else 0.0,
        "hhi": _hhi(arr),
        "entropia": _shannon_entropy(arr),
        "counts": counts
    }

def risco_tema_por_baixa_redundancia(df: pd.DataFrame) -> pd.DataFrame:
    temp = df[[COL_TITULO, COL_STATUS, "tema_cluster_label", COL_AUTORES_NORM]].copy()
    temp = temp.dropna(subset=["tema_cluster_label"])

    temp["autor"] = temp[COL_AUTORES_NORM].fillna("").apply(
        lambda s: [a.strip() for a in s.split(";") if a.strip()]
    )
    temp = temp.explode("autor")

    resumo = temp.groupby("tema_cluster_label").agg(
        projetos=(COL_TITULO, "nunique"),
        pesquisadores_unicos=("autor", pd.Series.nunique),
    ).reset_index()

    resumo["score_risco"] = resumo.apply(
        lambda r: (r["projetos"] / r["pesquisadores_unicos"]) if r["pesquisadores_unicos"] else r["projetos"],
        axis=1
    )

    return resumo.sort_values(["score_risco", "projetos"], ascending=False)

# aplica clusters uma vez
df = aplicar_gestao_tematica_gc(df, COL_TEMA, n_clusters=8, top_terms=6)

# -----------------------------------
# 2️⃣ FUNÇÃO — Distribuição por status
# -----------------------------------
def distribuicao_por_status():
    contagem = df[COL_STATUS].value_counts()
    print("\n📊 DISTRIBUIÇÃO POR STATUS:\n")
    for status, qtd in contagem.items():
        print(f"{status}: {qtd} projetos")

# -----------------------------------
# 3️⃣ FUNÇÃO — Buscar projetos por tema (texto livre)
# -----------------------------------
def buscar_projetos_por_tema(tema_busca):
    resultados = df[df[COL_TEMA].str.contains(tema_busca, case=False, na=False)]
    print(f"\n🔎 PROJETOS RELACIONADOS A '{tema_busca}':\n")

    if resultados.empty:
        print("Nenhum projeto encontrado.")
        return

    for _, row in resultados.iterrows():
        print(f"• {row[COL_TITULO]}")
        print(f"  Autores (orig): {row[COL_AUTORES]}")
        print(f"  Autores (norm): {row[COL_AUTORES_NORM]}")
        if str(row[COL_AUTORES_REVISAR]).strip():
            print(f"  ⚠️ Revisar: {row[COL_AUTORES_REVISAR]}")
        print(f"  Status: {row[COL_STATUS]}")
        print(f"  Periódico: {row[COL_PERIODICO]}")
        print("")

# -----------------------------------
# 4️⃣ FUNÇÃO — Mapa de pesquisadores
# -----------------------------------
def pesquisadores_por_tema():
    print("\n👥 MAPA DE PESQUISADORES:\n")
    for _, row in df.iterrows():
        print(f"• {row[COL_AUTORES_NORM]}")
        if str(row[COL_AUTORES_REVISAR]).strip():
            print(f"  ⚠️ Revisar: {row[COL_AUTORES_REVISAR]}")
        print(f"  Tema/Objetivos: {row[COL_TEMA]}")
        print("")

# -----------------------------------
# 5️⃣ FUNÇÃO — Panorama Estratégico Básico
# -----------------------------------
def panorama_estrategico():
    print("\n📊 PANORAMA ESTRATÉGICO DO CENTRO\n")

    total = len(df)
    print(f"Total de projetos registrados: {total}\n")

    status_counts = df[COL_STATUS].value_counts()
    print("🔄 Pipeline de produção científica:")
    for status, qtd in status_counts.items():
        percentual = (qtd / total) * 100
        print(f"  {status}: {qtd} projetos ({percentual:.1f}%)")

    print("\n")

    autores_series = df[COL_AUTORES_NORM].dropna().str.split(";")
    todos_autores = [a.strip() for sublist in autores_series for a in sublist if a.strip()]
    autores_count = Counter(todos_autores)

    print("👥 Pesquisadores mais presentes:")
    for autor, qtd in autores_count.most_common(5):
        print(f"  {autor}: {qtd} projetos")

    print("\n----------------------------------------\n")

# -----------------------------------
# 6️⃣ FUNÇÃO — Panorama Estratégico AVANÇADO
# -----------------------------------
def panorama_estrategico_avancado():
    print("\n📊 PANORAMA ESTRATÉGICO AVANÇADO\n")

    total = len(df)
    print(f"Total de projetos registrados: {total}\n")

    status_counts = df[COL_STATUS].value_counts()
    print("🔄 Pipeline de produção científica:")
    for status, qtd in status_counts.items():
        perc = round((qtd / total) * 100, 1)
        print(f"  {status}: {qtd} projetos ({perc}%)")

    submetidos = status_counts.get("Submetido", 0)
    aceitos = status_counts.get("Aceito", 0)

    taxa_submissao = round((submetidos / total) * 100, 1) if total else 0
    taxa_aceite = round((aceitos / total) * 100, 1) if total else 0

    print(f"\n📈 Taxa de submissão: {taxa_submissao}%")
    print(f"📈 Taxa de aceite: {taxa_aceite}%")

    autores_series = df[COL_AUTORES_NORM].dropna().str.split(";")
    lista_autores = [a.strip() for sublist in autores_series for a in sublist if a.strip()]
    contagem_autores = Counter(lista_autores)

    top3 = contagem_autores.most_common(3)
    projetos_top3 = sum([qtd for _, qtd in top3])
    perc_top3 = round((projetos_top3 / total) * 100, 1) if total else 0

    print("\n👥 Top 3 pesquisadores mais produtivos:")
    for nome, qtd in top3:
        print(f"  {nome}: {qtd} projetos")
    print(f"\n📊 Concentração nos 3 principais: {perc_top3}% dos projetos")

    num_autores_por_projeto = df[COL_AUTORES_NORM].dropna().apply(
        lambda x: len([a for a in x.split(";") if a.strip()])
    )
    media_autores = round(num_autores_por_projeto.mean(), 2) if len(num_autores_por_projeto) else 0

    projetos_individuais = sum(num_autores_por_projeto == 1)
    perc_individual = round((projetos_individuais / total) * 100, 1) if total else 0

    print(f"\n🤝 Média de autores por projeto: {media_autores}")
    print(f"📄 Projetos individuais: {perc_individual}%")

    print("\n✅ Análise concluída.\n")

# -----------------------------------
# 7️⃣ FUNÇÃO — Listar inconsistências (autoria)
# -----------------------------------
def listar_inconsistencias_autoria():
    problemas = df[df[COL_AUTORES_REVISAR].fillna("").str.strip() != ""]
    print("\n⚠️ AUTORES A REVISAR (NÃO NORMALIZADOS):\n")
    if problemas.empty:
        print("Nenhuma inconsistência encontrada ✅")
        return
    for _, row in problemas.iterrows():
        print(f"• {row[COL_TITULO]}")
        print(f"  Campo original: {row[COL_AUTORES]}")
        print(f"  Revisar: {row[COL_AUTORES_REVISAR]}")
        print("")

# -----------------------------------
# 8️⃣ FUNÇÃO — Concentração temática GC (clusters)
# -----------------------------------
def concentracao_tematica_gc():
    print("\n🧠 CONCENTRAÇÃO TEMÁTICA (GC - CLUSTERS GERENCIAIS)\n")

    diag = diagnostico_concentracao_tematica_gc(df)

    print(f"Clusters (temas gerenciais) encontrados: {diag['num_clusters']}")
    print(f"Participação do maior cluster (Top1 Share): {diag['top1_share']*100:.1f}%")
    print(f"HHI (concentração): {diag['hhi']:.3f}  (↑ = mais concentrado)")
    print(f"Entropia (diversidade): {diag['entropia']:.3f}  (↑ = mais diverso)\n")

    counts = diag["counts"]
    if counts.empty:
        print("Sem dados suficientes para gerar clusters.")
        return

    print("📌 Ranking de temas gerenciais (rótulo -> #projetos):")
    for cluster_id, qtd in counts.head(10).items():
        label = df.loc[df["tema_cluster_id"] == cluster_id, "tema_cluster_label"].iloc[0]
        print(f"  • {label}: {qtd} projetos")

    print("\n🧠 INTERPRETAÇÕES (GC):")
    if diag["hhi"] > 0.25:
        print("⚠️ Alta concentração temática: risco de dependência em poucos eixos.")
    elif diag["hhi"] > 0.15:
        print("⚠️ Concentração moderada: monitorar equilíbrio temático.")
    else:
        print("✅ Concentração baixa: portfólio relativamente distribuído.")

    if diag["top1_share"] > 0.35:
        print("⚠️ Um único tema gerencial domina muitos projetos (Top1 Share elevado).")

    print("\n⚠️ Temas críticos por baixa redundância de pesquisadores (Top 10):")
    risco_df = risco_tema_por_baixa_redundancia(df).head(10)
    for _, r in risco_df.iterrows():
        print(f"  • {r['tema_cluster_label']}")
        print(f"    projetos: {int(r['projetos'])} | pesquisadores únicos: {int(r['pesquisadores_unicos'])} | score: {r['score_risco']:.2f}")

    print("")

# -----------------------------------
# 9️⃣ FUNÇÃO — Inteligência GC (Relatórios em PDF)
# -----------------------------------
def inteligencia_gc_relatorios():
    print("\n🧠 INTELIGÊNCIA GC A PARTIR DOS RELATÓRIOS (PDF)\n")

    # 1) Processa PDFs -> gera/atualiza data/relatorios_mensais.xlsx
    df_rel = processar_relatorios_pdf()  # usa data/relatorios_word/ como default (se for sua estrutura)

    # 2) Avalia lições em formato longo
    df_long = avaliar_relatorios(df_rel)

    # 3) Resumo básico (compatível)
    r = resumo_aprendizagem(df_long)
    print("📌 Resumo de aprendizagem (básico):")
    print(f"  Total lições: {r['total_licoes']}")
    print(f"  Qualidade média (0–4): {r['qualidade_media']}")
    print(f"  % com ação futura: {r['pct_acionaveis']}%")
    print(f"  % reaplicáveis: {r['pct_reaplicaveis']}%")

    # 4) Inteligência GC avançada (IEC/IPC/DAP)
    intel = inteligencia_aprendizagem(df_rel, df_long, total_projetos=len(df))
    print("\n🧠 Indicadores GC (avançado):")
    print(f"  IEC (externalização): {intel['IEC']}")
    print(f"  IPC (perda de conhecimento): {intel['IPC']}")
    print(f"  DAP (lições/projeto): {intel['DAP']}")
    print(f"  Qualidade média: {intel['Qualidade']}")

    # 5) Quebra por mês e por pesquisador (útil para auditoria)
    print("\n📈 Por mês:")
    pm = por_mes(df_long)
    if pm.empty:
        print("  (sem dados)")
    else:
        print(pm.to_string(index=False))

    print("\n👥 Por pesquisador:")
    pp = por_pesquisador(df_long)
    if pp.empty:
        print("  (sem dados)")
    else:
        print(pp.to_string(index=False))

    print("")

# -----------------------------------
# 10️⃣ MENU PRINCIPAL
# -----------------------------------
print("""
Escolha uma opção:

1 - Distribuição por status
2 - Buscar projetos por tema (texto livre)
3 - Mapa de pesquisadores (normalizado)
4 - Panorama estratégico básico
5 - Panorama estratégico avançado
6 - Listar autores a revisar (normalização)
7 - GC Temática (clusters, concentração, risco)
8 - Inteligência GC (Relatórios PDF: IEC/IPC/DAP)
""")

opcao = input("Digite o número: ").strip()

if opcao == "1":
    distribuicao_por_status()
elif opcao == "2":
    tema = input("Digite um termo para buscar: ")
    buscar_projetos_por_tema(tema)
elif opcao == "3":
    pesquisadores_por_tema()
elif opcao == "4":
    panorama_estrategico()
elif opcao == "5":
    panorama_estrategico_avancado()
elif opcao == "6":
    listar_inconsistencias_autoria()
elif opcao == "7":
    concentracao_tematica_gc()
elif opcao == "8":
    inteligencia_gc_relatorios()
else:
    print("Opção inválida.")