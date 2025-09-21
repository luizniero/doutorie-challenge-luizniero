# Certifique-se de que estas variáveis globais ou constantes estejam definidas
MODEL_PATH = 'fault_detection_model.pkl'
SCALER_PATH = 'data_scaler.pkl'
TRAIN_STATS_PATH = 'x_train_stats.pkl' # NOVO: Caminho para as estatísticas de treinamento


from analytics import (COLUNAS_DESEJADAS, DataIO)
from detect_anomaly import predict_test

if __name__ == '__main__':

    file_path = "datasets\\fault_example.csv"
    print(f" ... Predicting values of dataset: {file_path}")
    io = DataIO(COLUNAS_DESEJADAS)
    df = io.carregar_csv_ordenado(file_path)
    df_completo = df.dropna(how="any").reset_index(drop=True)
    result_str = predict_test(df_completo, MODEL_PATH, SCALER_PATH, TRAIN_STATS_PATH)
    #print(f" ... Result :: {result_str}")

