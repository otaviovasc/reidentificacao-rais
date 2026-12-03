"""Baixa a RAIS 2025 (vínculos, região Norte) e recorta Canaã dos Carajás (PA).

    python preparar_dados.py

Fonte: microdados públicos do Ministério do Trabalho e Emprego (PDET),
ftp://ftp.mtps.gov.br/pdet/microdados/RAIS/2025/. O arquivo da região Norte tem
212 MB compactado e 1,5 GB aberto; o recorte final tem 2 MB.
"""
import ftplib
from pathlib import Path

import pandas as pd
import py7zr

FTP = "ftp.mtps.gov.br"
ARQ = "/pdet/microdados/RAIS/2025/RAIS_VINC_PUB_NORTE.7z"
ARQ_LAYOUT = "/pdet/microdados/RAIS/Layouts/vínculos/RAIS_vinculos_layout2020.xls"
MUNICIPIO = "150215"  # Canaã dos Carajás (IBGE 1502152, sem o dígito verificador)

AQUI = Path(__file__).parent
BRUTO = AQUI / "dados" / "bruto"
SAIDA = AQUI / "dados" / "canaa_dos_carajas_2025.csv"
SAIDA_CBO = AQUI / "dados" / "cbo2002.csv"


def baixa(caminho, destino):
    if not destino.exists():
        print("baixando", caminho)
        # o servidor usa latin-1 nos nomes ("vínculos")
        with ftplib.FTP(FTP, encoding="latin-1", timeout=120) as ftp, open(destino, "wb") as f:
            ftp.login()
            ftp.retrbinary(f"RETR {caminho}", f.write)
    return destino


def main():
    BRUTO.mkdir(parents=True, exist_ok=True)
    arq7z = baixa(ARQ, BRUTO / "RAIS_VINC_PUB_NORTE_2025.7z")
    comt = BRUTO / "RAIS_VINC_PUB_NORTE.COMT"
    if not comt.exists():
        with py7zr.SevenZipFile(arq7z) as z:
            z.extractall(BRUTO)

    partes = []
    for bloco in pd.read_csv(comt, sep=",", encoding="latin1", dtype=str, chunksize=500_000):
        bloco.columns = [c.strip() for c in bloco.columns]
        partes.append(bloco[(bloco["Município - Código"] == MUNICIPIO)
                            & (bloco["Ind Vínculo Ativo 31/12 - Código"] == "1")])
    d = pd.concat(partes)

    num = lambda c: pd.to_numeric(d[c].str.replace(",", ".").str.strip())
    out = pd.DataFrame({
        # quase-identificadores
        "idade": num("Idade").astype(int),
        "sexo": num("Sexo - Código").astype(int),
        "raca": num("Raça Cor - Código").astype(int),
        "escolaridade": num("Escolaridade Após 2005 - Código").astype(int),
        "setor": d["CNAE 2.0 Classe - Código"].str.strip().str[:2].astype(int),
        "tamanho_estab": num("Tamanho Estabelecimento - Código").astype(int),
        "ocupacao": d["CBO 2002 Ocupação - Código"].str.strip().str[:4].astype(int),
        "anos_casa": (num("Tempo Emprego") // 12).astype(int),
        "horas": num("Qtd Hora Contr").astype(int),
        "tipo_vinculo": num("Tipo Vínculo - Código").astype(int),
        "pcd": num("Ind Portador Defic - Código").astype(int),
        # o que vaza
        "cbo": d["CBO 2002 Ocupação - Código"].str.strip(),
        "cnae_classe": d["CNAE 2.0 Classe - Código"].str.strip(),
        "remuneracao_media": num("Vl Rem Média Nom"),
        "causa_afastamento": num("Causa Afastamento 1 - Código").astype(int),
        "dias_afastamento": num("Qtd Dias Afastamento").astype(int),
    })
    out.to_csv(SAIDA, index=False)
    print(f"{len(out)} vínculos ativos em 31/12/2025 -> {SAIDA}")

    # nomes das ocupações, para ler o resultado
    xls = baixa(ARQ_LAYOUT, BRUTO / "RAIS_vinculos_layout2020.xls")
    cbo = pd.read_excel(xls, sheet_name="ocupação", header=None, dtype=str).iloc[1:, 0]
    cbo = cbo.str.split(":", n=1, expand=True)
    cbo.columns = ["cbo", "nome"]
    cbo.to_csv(SAIDA_CBO, index=False)


if __name__ == "__main__":
    main()
