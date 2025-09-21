import os
import pandas as pd
from typing import Iterable, Dict

class DataIO:
    def __init__(self, colunas_desejadas: Iterable[str]):
        self.colunas_desejadas = list(colunas_desejadas)
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)

    def carregar_csv_ordenado(self, caminho_arquivo: str) -> pd.DataFrame:
        df = pd.read_csv(caminho_arquivo)
        presentes = [c for c in self.colunas_desejadas if c in df.columns]
        ausentes = [c for c in self.colunas_desejadas if c not in df.columns]
        extras = [c for c in df.columns if c not in self.colunas_desejadas]

        if ausentes:
            print(f"⚠️ [{os.path.basename(caminho_arquivo)}] Colunas ausentes: {ausentes}")
        if extras:
            print(f"ℹ️ [{os.path.basename(caminho_arquivo)}] Colunas extras ignoradas: {extras}")

        return df[presentes]

    def processar_csvs_diretorio(self, diretorio: str) -> tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
        dataframes_individuais: Dict[str, pd.DataFrame] = {}
        df_pai = pd.DataFrame()

        for arquivo in os.listdir(diretorio):
            if arquivo.endswith(".csv"):
                caminho = os.path.join(diretorio, arquivo)
                nome_base = os.path.splitext(arquivo)[0]
                try:
                    df = self.carregar_csv_ordenado(caminho)
                    dataframes_individuais[nome_base] = df
                    df_pai = pd.concat([df_pai, df], ignore_index=True)
                except Exception as e:
                    print(f"❌ Erro ao processar '{arquivo}': {e}")
        return dataframes_individuais, df_pai
