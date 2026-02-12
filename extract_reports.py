# extract_reports.py
# ✅ Extrator robusto de relatórios DOCX -> data/relatorios_mensais.xlsx
# Lê .docx em data/relatorios_word/
# Extrai: pesquisador, ano_mes, licoes_aprendidas (ou fallback), texto_extraido

import os
import re
from typing import Optional, List
import pandas as pd

try:
    from docx import Document
except Exception:
    Document = None


# ------------------------------
# Helpers
# ------------------------------

def _normalizar_espacos(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()

def _listar_docx(pasta: str) -> List[str]:
    if not os.path.exists(pasta):
        return []
    out = []
    for fn in os.listdir(pasta):
        if fn.lower().endswith(".docx") and not fn.startswith("~$"):
            out.append(os.path.join(pasta, fn))
    return sorted(out)

def _extrair_texto_docx(caminho: str) -> str:
    """
    Extrai texto preservando parágrafos.
    """
    if Document is None:
        raise RuntimeError("python-docx não está instalado. Rode: pip install python-docx")

    doc = Document(caminho)
    partes = []
    for p in doc.paragraphs:
        t = (p.text or "").strip()
        if t:
            partes.append(t)

    return "\n".join(partes).strip()

def _inferir_pesquisador(texto: str, nome_arquivo: str) -> str:
    """
    1) tenta achar "Bolsista: Nome"
    2) tenta inferir por padrão no nome do arquivo: PD_<Nome>_<YYYY-MM>.docx
    """
    m = re.search(r"(?im)\bbolsista\s*:\s*(.+)$", texto)
    if m:
        return _normalizar_espacos(m.group(1))

    base = os.path.splitext(os.path.basename(nome_arquivo))[0]
    m2 = re.search(r"(?i)^pd[_\-\s]+(.+?)[_\-\s]+(\d{4}[-_]\d{2})$", base)
    if m2:
        return _normalizar_espacos(m2.group(1).replace("_", " ").replace("-", " "))

    m3 = re.search(r"(?i)^pd[_\-\s]+(.+)$", base)
    if m3:
        nome = _normalizar_espacos(m3.group(1).replace("_", " ").replace("-", " "))
        if not re.fullmatch(r"\d{4}[-_]\d{2}", nome):
            return nome

    return ""

def _inferir_ano_mes(texto: str, nome_arquivo: str) -> str:
    """
    1) tenta achar "Período: Fevereiro/2026" ou "Período: 02/2026"
    2) tenta achar YYYY-MM no nome do arquivo
    """
    m = re.search(r"(?im)\bper[ií]odo\s*:\s*([^\n]+)", texto)
    if m:
        raw = _normalizar_espacos(m.group(1))

        m2 = re.search(r"(?i)(\d{1,2})\s*/\s*(\d{4})", raw)
        if m2:
            mm = int(m2.group(1))
            yyyy = int(m2.group(2))
            if 1 <= mm <= 12:
                return f"{yyyy:04d}-{mm:02d}"

        meses = {
            "janeiro": 1, "fevereiro": 2, "março": 3, "marco": 3, "abril": 4,
            "maio": 5, "junho": 6, "julho": 7, "agosto": 8,
            "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12
        }
        m3 = re.search(r"(?i)\b([a-zçãáéíóúôê]+)\s*/\s*(\d{4})\b", raw)
        if m3:
            mes_nome = m3.group(1).lower()
            yyyy = int(m3.group(2))
            if mes_nome in meses:
                return f"{yyyy:04d}-{meses[mes_nome]:02d}"

        m4 = re.search(r"(?i)\b([a-zçãáéíóúôê]+)\s+de\s+(\d{4})\b", raw)
        if m4:
            mes_nome = m4.group(1).lower()
            yyyy = int(m4.group(2))
            meses = {
                "janeiro": 1, "fevereiro": 2, "março": 3, "marco": 3, "abril": 4,
                "maio": 5, "junho": 6, "julho": 7, "agosto": 8,
                "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12
            }
            if mes_nome in meses:
                return f"{yyyy:04d}-{meses[mes_nome]:02d}"

    base = os.path.splitext(os.path.basename(nome_arquivo))[0]
    mfile = re.search(r"(\d{4})[-_](\d{2})", base)
    if mfile:
        yyyy = int(mfile.group(1))
        mm = int(mfile.group(2))
        if 1 <= mm <= 12:
            return f"{yyyy:04d}-{mm:02d}"

    return ""

def _extrair_secao_licoes(texto: str) -> str:
    """
    Tenta capturar seção de lições/aprendizados.
    Se não achar, captura "Atividades desenvolvidas".
    Se não achar, devolve tudo (fallback).
    """
    if not (texto or "").strip():
        return ""

    padroes = [
        r"(?is)(li[cç][oõ]es\s+aprendidas.*?)(?:\n\s*\d+\.\s+|$)",
        r"(?is)(aprendizados.*?)(?:\n\s*\d+\.\s+|$)",
        r"(?is)(li[cç][oõ]es.*?)(?:\n\s*\d+\.\s+|$)",
        r"(?is)(atividades\s+desenvolvidas.*?)(?:\n\s*\d+\.\s+|$)",
    ]
    for p in padroes:
        m = re.search(p, texto)
        if m:
            return m.group(1).strip()

    return texto.strip()


# ------------------------------
# API pública
# ------------------------------

def processar_relatorios_docx(pasta: Optional[str] = None) -> pd.DataFrame:
    """
    Lê DOCX da pasta indicada e gera data/relatorios_mensais.xlsx

    Retorna colunas:
      - arquivo
      - pesquisador
      - ano_mes
      - licoes_aprendidas
      - texto_extraido
      - fonte_pasta
    """
    pasta = pasta or "data/relatorios_word"

    arquivos = _listar_docx(pasta)

    rows = []
    for caminho in arquivos:
        nome = os.path.basename(caminho)

        try:
            texto = _extrair_texto_docx(caminho)
        except Exception:
            texto = ""

        pesquisador = _inferir_pesquisador(texto, nome)
        ano_mes = _inferir_ano_mes(texto, nome)
        secao = _extrair_secao_licoes(texto)

        rows.append({
            "arquivo": nome,
            "pesquisador": pesquisador,
            "ano_mes": ano_mes,
            "licoes_aprendidas": secao,
            "texto_extraido": texto[:12000],
            "fonte_pasta": os.path.dirname(caminho),
        })

    df = pd.DataFrame(rows)

    # garante schema
    colunas = ["arquivo", "pesquisador", "ano_mes", "licoes_aprendidas", "texto_extraido", "fonte_pasta"]
    for c in colunas:
        if c not in df.columns:
            df[c] = ""

    os.makedirs("data", exist_ok=True)
    df.to_excel("data/relatorios_mensais.xlsx", index=False)

    return df