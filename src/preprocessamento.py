"""
@author: Vitor Augusto Tibério - vitortiberio@usp.br - SEL/EESC/USP
"""

## Importando as bibliotecas ##
import numpy as np

## Normalizando os pontos de interesse ##
def normalizar_landmarks(landmarks):
    '''
    A ideia dessa função é diminuir a influência da posição
    e do tamanho da mão nas características que serão
    utilizadas posteriormente pela rede neural.
    '''

    ## Convertendo os landmarks para um array do numpy ##
    pontos = np.array([[p.x,p.y,p.z] for p in landmarks],dtype=np.float32)

    # Verifica se temos os 21 pontos de interesse e coordenadas válidas
    if pontos.shape != (21,3) or not np.all(np.isfinite(pontos)):
        return None

    ## Centralizando os pontos em relação ao punho ##
    '''
    O ponto de índice 0 corresponde ao punho da mão.
    Vamos utilizar ele como origem do nosso sistema de coordenadas.
    '''
    pontos = pontos - pontos[0]

    ## Calculando as distâncias euclidianas ##
    distancias = np.linalg.norm(pontos,axis=1)
    distancia_max = np.max(distancias) ## Obtém a maior distância em relação ao punho

    ## Normalizando as coordenadas ##
    if distancia_max <= 1e-8: ## Evita uma possível divisão por zero
        return None

    pontos = pontos / distancia_max

    ## Transformando a matriz em um vetor ##
    '''
    Inicialmente temos uma matriz 21x3, onde cada linha corresponde às coordenadas x, y e z de um ponto.
    Como vamos utilizar esses dados na entrada de uma MLP, vamos transformar essa matriz em um vetor de 63 elementos.
    '''
    caracteristicas = pontos.flatten()

    return caracteristicas


## Extraindo as características das mãos detectadas ##
def extrair_caracteristicas(resultado):
    caracteristicas_maos = []

    # Percorre todas as mãos detectadas pelo MediaPipe
    for mao in resultado.hand_world_landmarks:
        caracteristicas = normalizar_landmarks(mao)
        # Adiciona somente as mãos que foram normalizadas corretamente
        if caracteristicas is not None:
            caracteristicas_maos.append(caracteristicas)
    return caracteristicas_maos