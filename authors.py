# authors.py
import re
import unicodedata
import pandas as pd


# =========================================
# 1) LISTA CANÔNICA (NOMES COMPLETOS)
# =========================================
NOMES_COMPLETOS = [
    "Adriana Fiorani Pennabel",
    "Ana Elisa dos Santos",
    "Beatriz Rosa Pinheiro dos Santos",
    "Camila Pires de Angelucci",
    "Daniel Duarte da Silva",
    "Diego de Castro Rodrigues",
    "Emanuele Seicenti de Brito",
    "Étore Braga e Santos",
    "Gilson Oliveira da Silva Tardim",
    "Giovanna Furlaneto Janino",
    "João Sergio Beserra de Lima",
    "Júlia Gaspar Gomes Siufi",
    "Júlia Navarro Perioto",
    "Laís Melo Souza",
    "Luiz Ricardo Brito Ribeiro",
    "Luiza Germano Gaudeoso",
    "Maria Eduarda Chiarelli Nale Ramella",
    "Maurílio Benite",
    "Natalia Chernicharo Guimarães",
    "Natália Marques Andrade",
    "Nick Maciel Alexander",
    "Thiago Pavarina Nuncio",
    "Victor Serrani Valera",
    "Viviane Cristina Vieira",
    "Yara Gabriela Vernillo",
    "Yasmine Tomasella Rodrigues",
    "Amaury Patrick Gremaud",
    "Ieda Pelogia Martins Damian",
    "Ildeberto Aparecido Rodello",
    "Ivan César Ribeiro",
    "João Roberto Bertini Júnior",
    "Luciana Romano Morilas",
    "Maria Paula Costa Bertran",
    "Rafael de Freitas Souza",
    "Roni Cleber Bonizio",
    "Silvia Inês Dallavalle de Pádua",
]


# =========================================
# 2) HELPERS
# =========================================
def _strip_accents(txt: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", txt)
        if unicodedata.category(c) != "Mn"
    )

def _clean_spaces(txt: str) -> str:
    txt = (txt or "").strip()
    return re.sub(r"\s+", " ", txt)

def _key(txt: str) -> str:
    """
    Chave agressiva p/ matching:
    - uppercase
    - sem acento
    - remove pontos e espaços
    - mantém vírgula só para o padrão 'SOBRENOME,INICIAIS'
    """
    txt = _strip_accents(txt.upper())
    txt = txt.replace(".", "")
    txt = _clean_spaces(txt)
    txt = txt.replace(" ,", ",").replace(", ", ",")
    return txt

def _key_nopunct(txt: str) -> str:
    txt = _key(txt)
    return re.sub(r"[^A-Z,]", "", txt)  # só letras e vírgula

def _split_authors(raw: str) -> list[str]:
    """
    Lê o campo bruto e separa autores.
    Aceita ';' como separador principal (seu caso).
    Se não houver ';', tenta separar por ' ; ' etc.
    """
    if pd.isna(raw) or not str(raw).strip():
        return []

    s = str(raw)
    s = s.replace("*", "")  # remove asterisco (tratar como 'correspondente' depois, se quiser)
    s = _clean_spaces(s)

    # separador principal é ';'
    parts = [p.strip() for p in s.split(";") if p.strip()]
    return parts


# =========================================
# 3) AUTHORITY MAP (VARIANTES -> NOME CANÔNICO)
# =========================================
def _build_authority(nomes_completos: list[str]) -> dict[str, str]:
    authority = {}

    for full in nomes_completos:
        full_clean = _clean_spaces(full)

        # chave por nome completo
        authority[_key_nopunct(full_clean)] = full_clean

        # gerar chave ABNT "SOBRENOME, INICIAIS"
        parts = full_clean.split()
        if len(parts) >= 2:
            sobrenome = parts[-1]
            iniciais = "".join([p[0] for p in parts[:-1] if p])
            abnt = f"{sobrenome}, {iniciais}"
            authority[_key_nopunct(abnt)] = full_clean

            # versão com só primeira inicial (ex.: "Siufi, J")
            abnt1 = f"{sobrenome}, {iniciais[:1]}"
            authority[_key_nopunct(abnt1)] = full_clean

    # ---- Overrides / casos da sua planilha (mapeamento direto) ----
    # (essas chaves são sem acento, sem ponto e sem espaço)
    authority[_key_nopunct("DIEGO")] = "Diego de Castro Rodrigues"
    authority[_key_nopunct("RODRIGUES,DC")] = "Diego de Castro Rodrigues"
    authority[_key_nopunct("BRITO,ES")] = "Emanuele Seicenti de Brito"
    authority[_key_nopunct("DAMIAN,IPM")] = "Ieda Pelogia Martins Damian"
    authority[_key_nopunct("SIUFI,J")] = "Júlia Gaspar Gomes Siufi"
    authority[_key_nopunct("PERIOTO,JN")] = "Júlia Navarro Perioto"
    authority[_key_nopunct("MORILAS,LR")] = "Luciana Romano Morilas"
    authority[_key_nopunct("NALE,MEC")] = "Maria Eduarda Chiarelli Nale Ramella"
    authority[_key_nopunct("GUIMARAES,NC")] = "Natalia Chernicharo Guimarães"
    authority[_key_nopunct("ANDRADE,NM")] = "Natália Marques Andrade"
    authority[_key_nopunct("RODELLO,I")] = "Ildeberto Aparecido Rodello"
    authority[_key_nopunct("DALLAVALE,S")] = "Silvia Inês Dallavalle de Pádua"
    authority[_key_nopunct("GREMAUD,AP")] = "Amaury Patrick Gremaud"
    authority[_key_nopunct("BONIZIO,RC")] = "Roni Cleber Bonizio"
    authority[_key_nopunct("LIMA,JS")] = "João Sergio Beserra de Lima"
    authority[_key_nopunct("VERNILLO,YG")] = "Yara Gabriela Vernillo"
    authority[_key_nopunct("FIORANI,A")] = "Adriana Fiorani Pennabel"
    authority[_key_nopunct("JANINO,GF")] = "Giovanna Furlaneto Janino"
    authority[_key_nopunct("SANTOS,BRP")] = "Beatriz Rosa Pinheiro dos Santos"

    return authority

AUTHORITY = _build_authority(NOMES_COMPLETOS)


def canonicalizar_nome(token: str) -> tuple[str, bool]:
    """
    Retorna (nome_canonico_ou_token, ok)
    """
    t = _clean_spaces(token)
    if not t:
        return ("", True)

    k = _key_nopunct(t)
    if k in AUTHORITY:
        return (AUTHORITY[k], True)

    # fallback: às vezes vem "Santos, D." e isso conflita com vários; não adivinhar.
    return (t, False)


def normalizar_autores_campo(raw: str) -> tuple[str, str]:
    """
    Retorna:
      - autores_normalizados (separados por ';' e nomes completos quando possível)
      - autores_revisar (tokens que não bateram no authority)
    """
    tokens = _split_authors(raw)
    canon = []
    revisar = []

    for tok in tokens:
        nome, ok = canonicalizar_nome(tok)
        if ok:
            canon.append(nome)
        else:
            revisar.append(tok)

    # remover duplicados mantendo ordem
    seen = set()
    canon_unique = []
    for a in canon:
        if a and a not in seen:
            seen.add(a)
            canon_unique.append(a)

    return ("; ".join(canon_unique), "; ".join(revisar))


def aplicar_normalizacao(df: pd.DataFrame, col_autores: str) -> pd.DataFrame:
    """
    Adiciona colunas:
      - autores_normalizados
      - autores_revisar
      - num_autores
    """
    if col_autores not in df.columns:
        raise KeyError(f"Coluna de autores não encontrada: {col_autores}")

    norm = df[col_autores].apply(normalizar_autores_campo)
    df = df.copy()
    df["autores_normalizados"] = norm.apply(lambda x: x[0])
    df["autores_revisar"] = norm.apply(lambda x: x[1])

    df["num_autores"] = df["autores_normalizados"].apply(
        lambda s: 0 if not s else len([x for x in s.split(";") if x.strip()])
    )

    return df