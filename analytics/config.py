# -*- coding: utf-8 -*-
CATEGORICAL_MAPS = {
    "Estado do sistema de combustível": {"Malha aberta": 0, "Malha fechada": 1},
}

COLUNAS_DESEJADAS = [
    "Sonda lambda - Banco 1, sensor 1",
    "Ajuste de combustível de curto prazo - Banco 1, sensor 1",
    "Sonda lambda - Banco 1, sensor 2",
    "Pressão barométrica",
    "Estado do sistema de combustível",
    "Carga calculada do motor",
    "Temperatura do líquido de arrefecimento do motor - CTS",
    "Ajuste de combustível de curto prazo - Banco 1",
    "Ajuste de combustível de longo prazo - Banco 1",
    "Pressão no coletor de admissão - MAP",
    "Tensão do módulo",
    "Rotação do motor - RPM",
    "Carga absoluta do motor",
    "Posição relativa da borboleta - TPS",
    "Temperatura do ar admitido - ACT",
    "Temperatura do ar ambiente",
    "Posição absoluta da borboleta - Sensor B",
    "Posição absoluta da borboleta - TPS",
    "Nº de falhas na memória",
    "Altitude",
]

COLUNAS_CHAVE_PARA_COMPARACAO = [
    # Orientadas no documento
    "Temperatura do líquido de arrefecimento do motor - CTS",
    "Carga calculada do motor",
    "Rotação do motor - RPM",

    # Que fazem parte dos parâmetros com falhas esperadas
    "Ajuste de combustível de curto prazo - Banco 1",
    "Sonda lambda - Banco 1, sensor 1",
    "Pressão no coletor de admissão - MAP",

    # Informação adicional do documento
    "Tensão do módulo"
]