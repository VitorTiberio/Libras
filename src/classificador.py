"""
@author: Vitor Augusto Tibério - vitortiberio@usp.br - SEL/EESC/USP
"""

## Importando as bibliotecas ##
import torch.nn as nn


## Definindo a arquitetura da rede neural ##
class ClassificadorLibras(nn.Module):

    def __init__(self,num_classes):

        super().__init__()

        '''
        Como temos 21 pontos de interesse e cada ponto
        possui três coordenadas, teremos 63 características
        na entrada da nossa rede neural.
        '''

        self.rede = nn.Sequential(

            ## Primeira camada oculta ##
            nn.Linear(63,128),
            nn.ReLU(),
            nn.Dropout(0.2),

            ## Segunda camada oculta ##
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Dropout(0.2),

            ## Camada de saída ##
            nn.Linear(64,num_classes)
        )


    ## Realizando a propagação direta pela rede ##
    def forward(self,x):

        return self.rede(x)