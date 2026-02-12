# learning_gc.py
# ✅ GC aplicada (explicável): padrões + cartões + backlog + alertas
# ✅ Compatível Python 3.9 (sem "str | None")
# ✅ Espera df_rel com colunas: pesquisador, ano_mes, licoes_aprendidas (texto)

import re
import pandas as pd
from typing import Dict, List, Tuple


# -------------------------
# Utilidades de texto
# -------------------------
def _norm(s: str) -> str:
    s = "" if s is None else str(s)
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

def _split_licoes(texto: str) -> List[str]:
    """
    Extrai lições em formato bullet/linhas.
    - •, -, –, *, 1), 1., etc.
    - quebra de linha
    Se vier tudo em 1 parágrafo, tenta quebrar por ';' ou ' - '
    """
    t = _norm(texto)
    if not t:
        return []

    linhas = [l.strip() for l in re.split(r"[\r\n]+", t) if l.strip()]

    if len(linhas) == 1:
        if ";" in linhas[0]:
            linhas = [p.strip() for p in linhas[0].split(";") if p.strip()]
        elif " - " in linhas[0]:
            linhas = [p.strip() for p in linhas[0].split(" - ") if p.strip()]

    licoes = []
    for l in linhas:
        l = re.sub(r"^\s*(•|-|–|\*|\u2022)\s*", "", l)
        l = re.sub(r"^\s*\d+[\.\)]\s*", "", l)
        l = _norm(l)
        if len(l) < 8:
            continue
        licoes.append(l)

    seen = set()
    out = []
    for x in licoes:
        k = x.lower()
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


# -------------------------
# Heurísticas GC (explicáveis)
# -------------------------
CUES_PROBLEMA = [
    "problema", "dificuldade", "gargalo", "risco", "falha", "erro",
    "atraso", "retrabalho", "inconsist", "bloque", "imped", "desafio"
]

CUES_ACAO_FUTURA = [
    "vamos", "iremos", "pretend", "próxim", "na próxima", "planej",
    "implementar", "criar", "definir", "padronizar", "documentar",
    "automatizar", "treinar", "revisar", "ajustar", "corrigir"
]

CUES_REAPLICAVEL = [
    "padron", "template", "checklist", "document", "manual",
    "replic", "reaplic", "boas práticas", "procedimento", "fluxo",
    "guia", "orienta", "modelo"
]

# Tipos de conhecimento (taxonomia operacional simples)
TIPOS_REGRAS = [
    ("Processo/Fluxo", [
        r"\bfluxo\b", r"\bprocesso\b", r"\betapa\b", r"\bprocedimento\b", r"\bchecklist\b"
    ]),
    ("Tecnologia/Ferramenta", [
        r"\bsistema\b", r"\bdrive\b", r"\bstreamlit\b", r"\bpython\b", r"\bscript\b",
        r"\bautom(a|á)tic\b", r"\bextra(c|ç)"
    ]),
    ("Gestão/Planejamento", [
        r"\bprazo\b", r"\bcronograma\b", r"\bplanej", r"\bprior", r"\bentrega\b"
    ]),
    ("Comunicação/Alinhamento", [
        r"\breuni", r"\balinh", r"\bcomunica", r"\bfeedback\b", r"\barticula"
    ]),
    ("Qualidade/Padronização", [
        r"\bpadron", r"\btemplate\b", r"\bmodelo\b", r"\bdocument", r"\bmanual\b", r"\bguia\b"
    ]),
    ("Pesquisa/Conhecimento científico", [
        r"\bartigo\b", r"\bbibliom", r"\brefer", r"\bmetodolog", r"\ban(a|á)lise\b"
    ]),
]

# Padrões GC (o que queremos extrair)
PADROES = [
    ("Padronização/Externalização", [
        r"\bpadron", r"\btemplate\b", r"\bchecklist\b", r"\bmanual\b", r"\bdocument"
    ]),
    ("Automação do trabalho informacional", [
        r"\bautomat", r"\bscript\b", r"\bextra(c|ç)", r"\bparser\b", r"\betl\b"
    ]),
    ("Gestão de prazos e previsibilidade", [
        r"\bprazo\b", r"\bcronograma\b", r"\batras", r"\bentrega\b"
    ]),
    ("Integração e qualidade de dados", [
        r"\bplanilha\b", r"\bcoluna\b", r"\bbase\b", r"\bdado", r"\bnormaliz", r"\binconsist"
    ]),
    ("Alinhamento e governança", [
        r"\breuni", r"\balinh", r"\bdecis", r"\brespons", r"\bpapel\b", r"\bgovernan"
    ]),
    ("Reuso de conhecimento (boas práticas)", [
        r"\breaplic", r"\breplic", r"\bboas práticas\b", r"\bli(c|ç)ão\b"
    ]),
]

ACOES_SUGERIDAS = {
    "Padronização/Externalização": "Criar artefato (template/checklist) e publicar na base do Centro",
    "Automação do trabalho informacional": "Automatizar rotina + registrar instrução de execução (runbook)",
    "Gestão de prazos e previsibilidade": "Definir marco/cronograma mínimo e gatilhos de alerta",
    "Integração e qualidade de dados": "Definir dicionário de dados + validações automáticas",
    "Alinhamento e governança": "Definir dono, rito e decisão registrada (memória de decisão)",
    "Reuso de conhecimento (boas práticas)": "Registrar como prática recomendada e onde reaplicar",
    "Outros": "Sintetizar e classificar; falta padrão dominante"
}


def classificar_tipo(licao: str) -> str:
    txt = (licao or "").lower()
    for tipo, regs in TIPOS_REGRAS:
        for rg in regs:
            if re.search(rg, txt):
                return tipo
    return "Outros"

def classificar_padrao(licao: str) -> str:
    txt = (licao or "").lower()
    best = ("Outros", 0)
    for nome, regs in PADROES:
        score = 0
        for rg in regs:
            if re.search(rg, txt):
                score += 1
        if score > best[1]:
            best = (nome, score)
    return best[0]

def rubrica_score(licao: str) -> Tuple[int, bool, bool]:
    """
    Score (0–4) explicável:
      +1 se tem “contexto mínimo” (tamanho)
      +1 se sinaliza problema (diagnóstico)
      +1 se sinaliza ação futura (fechamento)
      +1 se sinaliza reaplicabilidade (reuso)
    """
    txt = (licao or "").lower()

    contexto_ok = len(txt) >= 25
    tem_problema = any(c in txt for c in CUES_PROBLEMA)
    tem_acao = any(c in txt for c in CUES_ACAO_FUTURA)
    tem_reuso = any(c in txt for c in CUES_REAPLICAVEL)

    score = 0
    score += 1 if contexto_ok else 0
    score += 1 if tem_problema else 0
    score += 1 if tem_acao else 0
    score += 1 if tem_reuso else 0

    return score, tem_acao, tem_reuso


# -------------------------
# API principal (usada no app)
# -------------------------
def avaliar_relatorios(df_rel: pd.DataFrame) -> pd.DataFrame:
    """
    Entrada: df_rel com colunas pesquisador, ano_mes, licoes_aprendidas
    Saída: df_long com uma linha por lição.
    """
    if df_rel is None or df_rel.empty:
        return pd.DataFrame()

    col_licoes = "licoes_aprendidas"
    col_pesq = "pesquisador"
    col_mes = "ano_mes"

    for c in [col_licoes, col_pesq, col_mes]:
        if c not in df_rel.columns:
            raise KeyError(f"Coluna obrigatória ausente em df_rel: {c}")

    rows = []
    for _, r in df_rel.iterrows():
        pesquisador = _norm(r.get(col_pesq, ""))
        ano_mes = _norm(r.get(col_mes, ""))
        texto = r.get(col_licoes, "")

        licoes = _split_licoes(texto)

        for l in licoes:
            score, tem_acao, tem_reuso = rubrica_score(l)
            padrao = classificar_padrao(l)
            tipo = classificar_tipo(l)

            rows.append({
                "pesquisador": pesquisador,
                "ano_mes": ano_mes,
                "licao": l,
                "score": int(score),
                "acao_futura": bool(tem_acao),
                "reaplicabilidade": bool(tem_reuso),
                "padrao_gc": padrao,
                "tipo_conhecimento": tipo,
                "acao_recomendada": ACOES_SUGERIDAS.get(padrao, ACOES_SUGERIDAS["Outros"]),
            })

    df_long = pd.DataFrame(rows)
    if df_long.empty:
        return df_long

    df_long["pesquisador"] = df_long["pesquisador"].fillna("").astype(str).str.strip()
    df_long["ano_mes"] = df_long["ano_mes"].fillna("").astype(str).str.strip()
    df_long["licao"] = df_long["licao"].fillna("").astype(str).str.strip()
    df_long = df_long[df_long["licao"] != ""].copy()

    return df_long


def resumo_aprendizagem(df_long: pd.DataFrame) -> Dict[str, float]:
    if df_long is None or df_long.empty:
        return {
            "total_licoes": 0,
            "qualidade_media": 0.0,
            "pct_acionaveis": 0.0,
            "pct_reaplicaveis": 0.0
        }

    total = int(len(df_long))
    qualidade_media = float(df_long["score"].mean()) if "score" in df_long.columns else 0.0
    pct_acionaveis = float(df_long["acao_futura"].mean() * 100) if "acao_futura" in df_long.columns else 0.0
    pct_reap = float(df_long["reaplicabilidade"].mean() * 100) if "reaplicabilidade" in df_long.columns else 0.0

    return {
        "total_licoes": total,
        "qualidade_media": round(qualidade_media, 2),
        "pct_acionaveis": round(pct_acionaveis, 1),
        "pct_reaplicaveis": round(pct_reap, 1),
    }


def gerar_inteligencia_gc(df_long: pd.DataFrame, top_n: int = 8) -> Dict[str, pd.DataFrame]:
    """
    GC aplicada (explicável), sem clusters:
      - cartoes: padrões com evidência + ação sugerida
      - backlog: itens candidatos a padronização (reuso alto, ação baixa)
      - alertas: riscos GC (aprendizagem sem fechamento e dependência)
      - heatmap: cruzamento padrão x pesquisador
    """
    if df_long is None or df_long.empty:
        return {
            "cartoes": pd.DataFrame(),
            "backlog": pd.DataFrame(),
            "alertas": pd.DataFrame(),
            "heatmap": pd.DataFrame(),
        }

    base = df_long.copy()

    # Cartões por padrão
    cartoes = base.groupby("padrao_gc").agg(
        licoes=("licao", "count"),
        pesquisadores_unicos=("pesquisador", pd.Series.nunique),
        score_medio=("score", "mean"),
        pct_com_acao=("acao_futura", lambda x: round(x.mean() * 100, 1)),
        pct_reaplicavel=("reaplicabilidade", lambda x: round(x.mean() * 100, 1)),
    ).reset_index()

    cartoes["score_medio"] = cartoes["score_medio"].round(2)
    cartoes["acao_recomendada"] = cartoes["padrao_gc"].map(
        lambda p: ACOES_SUGERIDAS.get(p, ACOES_SUGERIDAS["Outros"])
    )

    # risco de dependência (muito conteúdo em poucos pesquisadores)
    denom = cartoes["pesquisadores_unicos"].replace(0, pd.NA)
    cartoes["risco_dependencia"] = (cartoes["licoes"] / denom).fillna(cartoes["licoes"]).round(2)

    cartoes = cartoes.sort_values(["risco_dependencia", "licoes"], ascending=False)

    # Backlog: reaplicável mas sem ação futura
    base["sem_fechamento"] = (~base["acao_futura"].fillna(False).astype(bool))
    backlog = base[
        base["reaplicabilidade"].fillna(False).astype(bool) & base["sem_fechamento"]
    ].copy()

    if not backlog.empty:
        backlog["prioridade"] = backlog["score"].fillna(0).astype(int)
        backlog = backlog.sort_values(["prioridade"], ascending=False).head(top_n)[
            ["pesquisador", "ano_mes", "padrao_gc", "tipo_conhecimento", "licao", "acao_recomendada", "score"]
        ]
    else:
        backlog = pd.DataFrame()

    # Alertas
    alertas_rows = []
    pct_sem_fech = float(base["sem_fechamento"].mean() * 100) if len(base) else 0.0
    if pct_sem_fech > 50:
        alertas_rows.append({
            "tipo_alerta": "Aprendizagem sem fechamento",
            "evidencia": f"{pct_sem_fech:.1f}% das lições não indicam ação futura",
            "acao_gc": "Criar rito de fechamento: toda lição deve gerar ação/dono/prazo (mínimo)."
        })

    depend = cartoes.head(1)
    if not depend.empty and float(depend["risco_dependencia"].iloc[0]) >= 2.5:
        alertas_rows.append({
            "tipo_alerta": "Risco de dependência",
            "evidencia": f"Padrão '{depend['padrao_gc'].iloc[0]}' concentrado (razão {depend['risco_dependencia'].iloc[0]})",
            "acao_gc": "Disseminar: checklist/runbook + sessão curta de compartilhamento (30min)."
        })

    alertas = pd.DataFrame(alertas_rows)

    # Heatmap (padrões x pesquisadores)
    top_pad = cartoes["padrao_gc"].head(6).tolist()
    top_pesq = base["pesquisador"].value_counts().head(8).index.tolist()

    heat = pd.pivot_table(
        base[base["padrao_gc"].isin(top_pad) & base["pesquisador"].isin(top_pesq)],
        index="padrao_gc",
        columns="pesquisador",
        values="licao",
        aggfunc="count",
        fill_value=0
    )

    return {
        "cartoes": cartoes.head(top_n),
        "backlog": backlog,
        "alertas": alertas,
        "heatmap": heat
    }