import streamlit as st
import pandas as pd
from collections import Counter
from authors import aplicar_normalizacao

import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

import os

from extract_reports import processar_relatorios_docx
from learning_gc import avaliar_relatorios, resumo_aprendizagem, gerar_inteligencia_gc


# ------------------------------
# CONFIGURAÇÃO
# ------------------------------
st.set_page_config(page_title="Agente Estratégico de Produção Científica", layout="wide")
st.title("📊 Agente Estratégico de Gestão do Conhecimento")
st.markdown("Diagnóstico estratégico da produção científica do centro")


# ------------------------------
# COLUNAS (Produção científica)
# ------------------------------
COL_AUTORES = "autores (equipe/pesquisadores responsáveis)"
COL_TEMA = "tema/objetivos"
COL_STATUS = "status"
COL_TITULO = "título provisório"
COL_PERIODICO = "periódico alvo com if ou abs/evento"

COL_AUTORES_NORM = "autores_normalizados"
COL_AUTORES_REVISAR = "autores_revisar"


# ============================================================
# GC: Temática (produção científica)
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
    "analisar","avaliar","investigar","estudar","propor","desenvolver","apresentar",
    "contexto","objetivo","objetivos","metodologia","resultados","pesquisa","estudo",
]

def _limpar_texto_tema(s: str) -> str:
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def aplicar_gestao_tematica_gc(df: pd.DataFrame, col_tema: str, n_clusters: int = 8, top_terms: int = 6) -> pd.DataFrame:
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

    try:
        km = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42)
    except TypeError:
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)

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

def pivot_tema_status(df: pd.DataFrame) -> pd.DataFrame:
    piv = pd.pivot_table(
        df,
        index="tema_cluster_label",
        columns=COL_STATUS,
        values=COL_TITULO,
        aggfunc="count",
        fill_value=0
    )
    piv["Total"] = piv.sum(axis=1)
    return piv.sort_values("Total", ascending=False)


# ------------------------------
# CARREGAR PRODUÇÃO
# ------------------------------
@st.cache_data
def carregar_dados_producao(n_clusters: int, top_terms: int):
    df = pd.read_excel("data/producao_cientifica.xlsx")
    df.columns = df.columns.str.strip().str.lower()
    df = aplicar_normalizacao(df, COL_AUTORES)
    df = aplicar_gestao_tematica_gc(df, COL_TEMA, n_clusters=n_clusters, top_terms=top_terms)
    return df


# ------------------------------
# SIDEBAR
# ------------------------------
st.sidebar.header("🔎 Navegação")

st.sidebar.subheader("⚙️ Temas (produção)")
gran = st.sidebar.radio(
    "Granularidade (temas)",
    ["Baixa", "Média (recomendado)", "Alta"],
    index=1
)
gran_map = {"Baixa": 5, "Média (recomendado)": 8, "Alta": 12}
n_clusters_prod = gran_map[gran]

top_terms_prod = st.sidebar.slider("Detalhe do rótulo (temas)", 3, 10, 6)

df_prod = carregar_dados_producao(n_clusters=n_clusters_prod, top_terms=top_terms_prod)
total = len(df_prod)

opcao = st.sidebar.radio(
    "Escolha a visualização:",
    [
        "Panorama Geral",
        "Pipeline Científico",
        "Mapa de Pesquisadores",
        "GC Temática (Clusters + Gargalos)",
        "Memória Organizacional Reutilizável (DOCX)"
    ]
)


# ------------------------------
# PANORAMA
# ------------------------------
if opcao == "Panorama Geral":
    st.subheader("📌 Visão Geral")

    col1, col2, col3 = st.columns(3)
    status_counts = df_prod[COL_STATUS].value_counts()

    submetidos = status_counts.get("Submetido", 0)
    aceitos = status_counts.get("Aceito", 0)

    taxa_submissao = round((submetidos / total) * 100, 1) if total else 0
    taxa_aceite = round((aceitos / total) * 100, 1) if total else 0

    col1.metric("Total de Projetos", total)
    col2.metric("Taxa de Submissão (%)", taxa_submissao)
    col3.metric("Taxa de Aceite (%)", taxa_aceite)


elif opcao == "Pipeline Científico":
    st.subheader("🔄 Pipeline de Produção Científica")
    status_counts = df_prod[COL_STATUS].value_counts()
    st.bar_chart(status_counts)
    st.dataframe(status_counts)


elif opcao == "Mapa de Pesquisadores":
    st.subheader("👥 Pesquisadores mais ativos (normalizado)")

    autores_series = df_prod[COL_AUTORES_NORM].dropna().str.split(";")
    lista_autores = [a.strip() for sublist in autores_series for a in sublist if a.strip()]
    contagem_autores = Counter(lista_autores)

    top_autores = pd.DataFrame(contagem_autores.most_common(10), columns=["Pesquisador", "Projetos"])
    st.bar_chart(top_autores.set_index("Pesquisador"))
    st.dataframe(top_autores)


elif opcao == "GC Temática (Clusters + Gargalos)":
    st.subheader("🧠 GC Temática: clusters gerenciais (produção)")

    cluster_counts = (
        df_prod.groupby("tema_cluster_label")[COL_TITULO]
        .count()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={COL_TITULO: "Projetos"})
    )

    st.bar_chart(cluster_counts.set_index("tema_cluster_label").head(12))
    st.dataframe(cluster_counts)

    st.divider()
    st.subheader("🧩 Gargalos: Tema × Status")
    st.dataframe(pivot_tema_status(df_prod))


# ------------------------------
# MEMÓRIA ORGANIZACIONAL (DOCX) — GC aplicada (sem cluster label)
# ------------------------------
elif opcao == "Memória Organizacional Reutilizável (DOCX)":
    st.subheader("🧠 Memória Organizacional Reutilizável (Relatórios DOCX)")

    colA, colB = st.columns([1, 2])

    with colA:
        if st.button("Atualizar base a partir dos DOCX"):
            try:
                df_rel = processar_relatorios_docx()
                st.success(f"Atualizado! {len(df_rel)} relatórios processados.")
            except Exception as e:
                st.error(f"Erro ao processar relatórios: {e}")

        st.caption("Pasta: `data/relatorios_word/`  |  Saída: `data/relatorios_mensais.xlsx`")

    if not os.path.exists("data/relatorios_mensais.xlsx"):
        st.warning("Ainda não existe `data/relatorios_mensais.xlsx`. Clique em **Atualizar** após colocar os DOCX.")
        st.stop()

    df_rel = pd.read_excel("data/relatorios_mensais.xlsx")

    obrig = ["arquivo", "pesquisador", "ano_mes", "licoes_aprendidas"]
    faltando = [c for c in obrig if c not in df_rel.columns]
    if faltando:
        st.error(f"A base está sem colunas obrigatórias: {', '.join(faltando)}")
        st.stop()

    df_long = avaliar_relatorios(df_rel)
    resumo = resumo_aprendizagem(df_long)

    st.divider()
    st.subheader("📌 Indicadores GC")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Relatórios", len(df_rel))
    c2.metric("Lições extraídas", resumo["total_licoes"])
    c3.metric("Qualidade média (0–4)", resumo["qualidade_media"])
    c4.metric("% com ação futura", f"{resumo['pct_acionaveis']}%")
    st.metric("% reaplicáveis (reuso)", f"{resumo['pct_reaplicaveis']}%")

    if df_long is None or df_long.empty or resumo["total_licoes"] < 3:
        st.info("Ainda não há lições suficientes extraídas para gerar inteligência organizacional.")
        st.caption("Se isso acontecer, normalmente é porque a seção de lições no DOCX não está sendo capturada pelo extrator.")
        st.stop()

    st.divider()
    st.subheader("🧩 Cartões de Conhecimento Reutilizável (GC aplicada)")
    intel = gerar_inteligencia_gc(df_long, top_n=10)

    cartoes = intel["cartoes"]
    if cartoes.empty:
        st.info("Não foi possível gerar cartões (verifique extração de lições).")
        st.stop()

    # Mostra como "cartões" (mais claro que tabela crua)
    for _, r in cartoes.iterrows():
        with st.container():
            st.markdown(f"### ✅ {r['padrao_gc']}")
            st.caption(r["acao_recomendada"])

            a, b, c, d = st.columns(4)
            a.metric("Lições", int(r["licoes"]))
            b.metric("Pesquisadores", int(r["pesquisadores_unicos"]))
            c.metric("% com ação", f"{r['pct_com_acao']}%")
            d.metric("% reaplicável", f"{r['pct_reaplicavel']}%")

            st.divider()

    st.divider()
    st.subheader("📌 Backlog de Padronização (reuso alto, mas sem fechamento)")
    backlog = intel["backlog"]
    if backlog is None or backlog.empty:
        st.success("✅ Não há backlog crítico: itens reaplicáveis estão, em geral, sendo fechados com ação.")
    else:
        st.dataframe(backlog, use_container_width=True)

    st.divider()
    st.subheader("⚠️ Alertas GC")
    alertas = intel["alertas"]
    if alertas is None or alertas.empty:
        st.success("✅ Sem alertas críticos no momento.")
    else:
        st.dataframe(alertas, use_container_width=True)

    st.divider()
    st.subheader("🔥 Cruzamento: Padrões GC × Pesquisadores (disseminação / dependência)")
    heat = intel["heatmap"]
    if heat is None or heat.empty:
        st.info("Sem dados suficientes para heatmap.")
    else:
        st.dataframe(heat, use_container_width=True)

    st.divider()
    st.subheader("📊 Frequência de padrões (visão gerencial)")
    freq = df_long["padrao_gc"].value_counts()
    st.bar_chart(freq)