import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from analytics import (
    CATEGORICAL_MAPS, COLUNAS_DESEJADAS, COLUNAS_CHAVE_PARA_COMPARACAO,
    DataIO, TextToNumeric, Normalizer,
    ParallelPlotter, PairParallelPlotter,
)

if __name__ == '__main__':
    # 1) IO
    io = DataIO(COLUNAS_DESEJADAS)
    dir_path = "datasets\\references"
    dfs_individuais, df_pai = io.processar_csvs_diretorio(dir_path)

    # 2) remover linhas incompletas + reindex
    df_completo = df_pai.dropna(how="any").reset_index(drop=True)
    df_completo.to_csv('dataset_semnulos_valorespreservados.csv')

    # 3) normalizar (strings -> números)
    normalizer = Normalizer(TextToNumeric(), categorical_maps=CATEGORICAL_MAPS)
    df_normalizado = normalizer.transform(df_completo, fator_percentual_dividir_por_100=False, verbose=True)\
                               .dropna(how="any")

    df_sem_falhas_leitura = df_normalizado[df_normalizado["Nº de falhas na memória"] <= 0].reset_index(drop=True)


    # dataframe com erros induzidos
    temp, df_erros = io.processar_csvs_diretorio("datasets")
    df_erros_normalizados = normalizer.transform(df_erros, fator_percentual_dividir_por_100=False, verbose=True)\
                               .dropna(how="any")

# region plotargraficos

#    6) coordenadas paralelas “cruas” (valores originais em cada eixo)
 #   ParallelPlotter.plot_raw(
 #       df_num=df_erros_normalizados,
 #       alpha=0.10, linewidth=1.0, figsize=(14, 6),
 #       tick_count=4, outdir="plots_raw", filename="parallel_coords_raw.png", show=True, exclude=None
 #   )

#   ParallelPlotter.plot_raw(
#       df_num=df_erros_normalizados,
#       alpha=0.10, linewidth=1.0, figsize=(14, 6),
#       tick_count=4, outdir="plots_raw", filename="parallel_coords_raw_erros.png", show=True, exclude=None
#   )



#    # 7) pares 2×2 (feature | Y) para todas as colunas
#    PairParallelPlotter.plot_all_pairs(
#        df_num=df_normalizado,
#        target=TARGET_DEFAULT,
#        exclude=None, sample=5000,
#        alpha=0.12, linewidth=1.0, figsize=(6, 5),
#        tick_count=4, outdir="parcoords_pairs_raw", show_each=False
#    )


    # Visualizações para entender a distribuição
#    for param in COLUNAS_CHAVE_PARA_COMPARACAO:
#        plt.figure(figsize=(10, 4))
#        sns.histplot(df_sem_falhas_leitura[param].dropna(), color="blue", label="Normal", kde=True, stat="density", linewidth=0)
#        sns.histplot(df_erros_normalizados[param].dropna(), color="red", label="Falha", kde=True, stat="density", linewidth=0)
#        plt.title(f'Distribuição de {param}')
#        plt.legend()
#        plt.show()
# endregion


# region preparação para o treinamento
    from sklearn.preprocessing import StandardScaler, MinMaxScaler

    # Vamos considerar apenas algumas colunas para o treinamento/validação
    x_train = df_sem_falhas_leitura[COLUNAS_CHAVE_PARA_COMPARACAO]
    x_fault = df_erros_normalizados[COLUNAS_CHAVE_PARA_COMPARACAO]

    # --- NOVO: Salvar as estatísticas do x_train original (não escalonado) ---
    x_train_stats = {
        'mean': x_train.mean().to_dict(),
        'std': x_train.std().to_dict()
    }
    joblib.dump(x_train_stats, 'x_train_stats.pkl')
    print("Estatísticas do x_train (não escalonado) salvas para análise de anomalias.")


    # Inicializar o escalonador
    scaler = StandardScaler()
    # Ajustar o escalonador apenas nos dados de treinamento
    x_train_scaled = scaler.fit_transform(x_train)

    # Transformar os dados de exemplo de falha usando o *mesmo* escalonador
    x_fault_example_scaled = scaler.transform(x_fault)

    print("Primeiras 5 linhas dos dados de treinamento normalizados:")
    print(x_train[:5])

    print("\nDados escalonados para treinamento e exemplo de falha.")
    print("Primeiras 5 linhas dos dados de treinamento escalonados:")
    print(x_train_scaled[:5])

    #endregion

    #region treinando o modelo

    # Para modelos de detecção de anomalias (exemplos)
    from sklearn.ensemble import IsolationForest
    from sklearn.svm import OneClassSVM
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    from sklearn.model_selection import train_test_split

    # Para persistência do modelo

    model = IsolationForest(random_state=42, contamination=0.001)  # 0.1% de anomalias no treino

    # Treinar o modelo
    model.fit(x_train_scaled)

    print("\nModelo de detecção de falhas treinado com sucesso nos dados de referência.")

    # Opcional: Salvar o modelo treinado e o escalonador
    joblib.dump(model, 'fault_detection_model.pkl')
    joblib.dump(scaler, 'data_scaler.pkl')

    print("Modelo e escalonador salvos.")

    #endregion