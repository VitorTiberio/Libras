"""
@author: Vitor Augusto Tibério - vitortiberio@usp.br - SEL/EESC/USP
"""

## Importando as bibliotecas ##
import numpy as np
from types import SimpleNamespace
from src.preprocessamento import normalizar_landmarks


## Criando pontos genéricos para testar a função ##
rng = np.random.default_rng(42)
pontos = rng.random((21,3))
landmarks = [SimpleNamespace(x=x,y=y,z=z) for x,y,z in pontos]


## Normalizando os pontos ##
caracteristicas = normalizar_landmarks(landmarks)

print('Quantidade de caracteristicas:',len(caracteristicas))
print('Dimensao do vetor:',caracteristicas.shape)
print('Valor minimo:',np.min(caracteristicas))
print('Valor maximo:',np.max(caracteristicas))
print('\nCoordenadas do punho:',caracteristicas[:3]) ## Verificando as coordenadas do punho ##
pontos_normalizados = caracteristicas.reshape(21,3) ## Verificando a maior distância após a normalização ##
distancias = np.linalg.norm(pontos_normalizados,axis=1)

print('Maior distancia:',np.max(distancias))


## Testando a influência da escala e da posição ##
'''
Vamos multiplicar os pontos por 2 e deslocar eles
para verificar se a normalização continua funcionando.
'''
pontos_modificados = pontos * 2 + np.array([3,5,2])

landmarks_modificados = [
    SimpleNamespace(x=x,y=y,z=z)
    for x,y,z in pontos_modificados
]

caracteristicas_modificadas = normalizar_landmarks(landmarks_modificados)


## Comparando os resultados ##
if np.allclose(caracteristicas,caracteristicas_modificadas,atol=1e-6):
    print('\nNormalizacao funcionando certinho! =)')
else:
    print('\nDeu ruim na normalizacao! =(')