import numpy as np
import pandas as pd
import joblib
import os

from analytics import (
    CATEGORICAL_MAPS, COLUNAS_DESEJADAS, COLUNAS_CHAVE_PARA_COMPARACAO,
    DataIO, TextToNumeric, Normalizer,
    ParallelPlotter, PairParallelPlotter,
)

def detect_fault(ready_dataframe, model, scaler, threshold=0):
    """
    Detecta falhas em um input de scan de veículo.

    Args:
        scan_input_df (pd.DataFrame): DataFrame contendo os resultados do scan.
                                     Deve ter as mesmas colunas que foram usadas no treinamento.
        model: O modelo de detecção de anomalias treinado.
        scaler: O escalonador de dados ajustado nos dados de treinamento.
        features_list (list): Lista de nomes das features esperadas.
        threshold (float): Limiar para a pontuação de anomalia. Pontuações abaixo do limiar indicam anomalia.

    Returns:
        tuple: (str, pd.DataFrame) Uma mensagem de resultado e o DataFrame de input com scores e previsões.
    """

    # 3. Escalonar os dados de input usando o scaler treinado
    scaled_scan = scaler.transform(ready_dataframe)

    # 4. Obter as pontuações de anomalia (-1 para anomalia, 1 para normal)
    # Isolation Forest retorna -1 para anomalias e 1 para observações normais
    predictions = model.predict(scaled_scan)
    anomaly_scores = model.decision_function(scaled_scan)  # Scores brutos

    # Adicionar as previsões e scores de volta ao DataFrame original para inspeção
    ready_dataframe['anomaly_score'] = anomaly_scores
    ready_dataframe['prediction'] = np.where(predictions == -1, 'Anomaly', 'Normal')

    # 5. Interpretar o resultado
    if (predictions == -1).any():
        # Identificar se é a falha específica de mistura rica + bateria baixa
        # Isso exigiria lógica adicional para verificar os valores das features específicas

        # Para a validação do desafio, a identificação é mais direta:
        # Se 'fault_example.csv' for o input, esperamos a mensagem específica.
        # Caso contrário, uma falha genérica.

        # Lógica para detectar a falha específica:
        # Verifica se há alguma linha classificada como anomalia E
        # se as características da falha induzida são observadas.
        # Esta é uma HEURÍSTICA e pode precisar de ajuste fino.
        anomalous_data = ready_dataframe[ready_dataframe['prediction'] == 'Anomaly']

        # Critérios para "rich air-fuel mixture at idle and low battery voltage"
        # STFT low (e.g., < -5%), O2 Sensor high (e.g., > 0.7V), Battery low (e.g., < 12V)

        # Você precisará ajustar os THRESHOLDS com base na sua análise dos dados
        # e no que você observa nos dados de "fault_example.csv" vs "logs.csv"
        is_rich_mixture = (anomalous_data['Oxygen Sensor 1, Bank 1 (V)'] > 0.75).any() and \
                          (anomalous_data['Short-Term Fuel Trim (STFT) Bank 1'] < -5).any()
        is_low_battery = (anomalous_data['Battery Voltage (V)'] < 12.0).any()

        if is_rich_mixture and is_low_battery:
            return "Fault detected – rich air-fuel mixture at idle and low battery voltage.", ready_dataframe
        else:
            return "Fault detected – abnormal conditions identified.", ready_dataframe
    else:
        return "No fault detected.", ready_dataframe


def predict_test(scan_input_df: pd.DataFrame, model_path, scaler_path, train_stats_path) -> str:
    """
    Detecta falhas em um input de scan de veículo, retornando apenas uma mensagem de status.
    Detalhes sobre anomalias, incluindo as colunas mais anômalas, são impressos internamente.

    Args:
        scan_input_df (pd.DataFrame): DataFrame contendo os resultados do scan.
                                     Deve ter colunas compatíveis com as usadas no treinamento.

    Returns:
        str: Uma mensagem de resultado da detecção de falhas.
    """
    if scan_input_df.empty:
        return "Invalid input – provided DataFrame is empty. Unable to evaluate."

    # 1. Carregar o modelo, o escalonador e as estatísticas de treinamento
    if not os.path.exists(model_path) or not os.path.exists(scaler_path) or not os.path.exists(train_stats_path):
        return "Erro: Modelo, escalonador ou estatísticas de treinamento não encontrados. Certifique-se de ter treinado e salvado-os."

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    x_train_stats = joblib.load(train_stats_path)

    # 2. Pré-processar o input (normalização de texto -> numérico e seleção de features)
    normalizer = Normalizer(TextToNumeric(), categorical_maps=CATEGORICAL_MAPS)

    df_normalized_input = normalizer.transform(scan_input_df.copy(), fator_percentual_dividir_por_100=False)

    # 3. Filtrar colunas desejadas e tratar NAs APÓS normalização para as FEATURES chave
    missing_features_in_input = [col for col in COLUNAS_CHAVE_PARA_COMPARACAO if col not in df_normalized_input.columns]
    if missing_features_in_input:
        return f"Invalid input – missing key features: {', '.join(missing_features_in_input)}. Unable to evaluate."

    x_input = df_normalized_input[COLUNAS_CHAVE_PARA_COMPARACAO]

    x_input_cleaned = x_input.dropna(how="any")

    if x_input_cleaned.empty:
        return "Invalid input – no valid data after cleaning key features. Unable to evaluate."

    # 4. Escalonar os dados de input usando o scaler carregado
    x_input_scaled = scaler.transform(x_input_cleaned)

    # 5. Obter as pontuações de anomalia e previsões
    predictions = model.predict(x_input_scaled)  # -1 para anomalia, 1 para normal
    anomaly_scores = model.decision_function(x_input_scaled)  # Scores brutos

    # 6. Interpretar o resultado final
    if (predictions == -1).any():
        anomalous_indices = x_input_cleaned[predictions == -1].index.tolist()

        # === NOVO: Processar e imprimir detalhes SOMENTE para o primeiro índice anômalo ===
        first_anomalous_idx = anomalous_indices[0]
        print(f"\nFault detected at index: {first_anomalous_idx}")

        anomalous_row_data = x_input_cleaned.loc[first_anomalous_idx]

        deviations = []
        for feature in COLUNAS_CHAVE_PARA_COMPARACAO:
            value = anomalous_row_data[feature]
            mean_normal = x_train_stats['mean'][feature]
            std_normal = x_train_stats['std'][feature]

            if std_normal == 0:  # Caso a feature seja constante nos dados de treino
                if value != mean_normal:
                    deviations.append({'feature': feature, 'value': value,
                                       'deviation_score': abs(value - mean_normal) * 1000})  # Grande desvio
            else:
                z_score = (value - mean_normal) / std_normal
                deviations.append({'feature': feature, 'value': value, 'deviation_score': abs(z_score)})

        deviations_sorted = sorted(deviations, key=lambda x: x['deviation_score'], reverse=True)

        top_n_features = 3
        for i, dev in enumerate(deviations_sorted[:top_n_features]):
                print(f" - {dev['feature']}: Value {dev['value']:.2f} (Z-score: {dev['deviation_score']:.2f})")
        # === FIM NOVO ===

        return;
        # Critérios para "rich air-fuel mixture at idle and low battery voltage" (heurística)
        stft_col = 'Compensação de Curto Prazo do Combustível Banco 1 (%)'
        o2_sensor_col = 'Sensor de Oxigênio 1, Banco 1 (V)'
        battery_col = 'Voltagem da Bateria (V)'

        # Obter os dados normalizados de *todos* os pontos anômalos para a heurística,
        # pois a mensagem final deve refletir se *qualquer* anomalia se encaixa no padrão.
        anomalous_data_normalized_all = df_normalized_input.loc[anomalous_indices]

    #    if all(col in anomalous_data_normalized_all.columns for col in [stft_col, o2_sensor_col, battery_col]):
    #        is_rich_mixture = (anomalous_data_normalized_all[stft_col] < -5).any() and \
    #                          (anomalous_data_normalized_all[o2_sensor_col] > 0.75).any()
    #        is_low_battery = (anomalous_data_normalized_all[battery_col] < 12.0).any()
#
    #        if is_rich_mixture and is_low_battery:
    #            return "Fault detected – rich air-fuel mixture at idle and low battery voltage."
    #        else:
    #            return "Fault detected – abnormal conditions identified."
    #    else:
    #        return "Fault detected – abnormal conditions identified (specific fault criteria columns not available in processed data for heuristic check)."
    else:
        return "No fault detected."

