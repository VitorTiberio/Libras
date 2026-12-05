"""
@author: Vitor Augusto Tibério - vitortiberio@usp.br - SEL/EESC/USP
"""

## Importando as bibliotecas ##
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from src.classificador import ClassificadorLibras


## Definindo as bases dos arquivos ##
base_dir = Path(__file__).resolve().parent
arquivo_dataset = base_dir / 'datasets' / 'landmarks.csv'
arquivo_modelo = base_dir / 'models' / 'classificador_mlp_v2.pth'


## Definindo as características do dataset ##
colunas = [f'{eixo}{i}' for i in range(21) for eixo in ('x','y','z')]
letras = ['A','B','C','D','E', 'DESCONHECIDO']


## Definindo os hiperparâmetros da rede neural ##
num_epocas = 100
batch_size = 64
learning_rate = 0.001
paciencia = 15 ## Quantidade de épocas sem melhora na validação antes de encerrar o treinamento


## Preparando os dados ##
def preparar_dados(dados,sessoes,embaralhar=False):

    '''
    Vamos separar os dados por sessão de aquisição,
    pq não queremos que amostras muito semelhantes
    estejam presentes no treinamento e no teste.
    '''

    amostras = dados[dados['sessao'].isin(sessoes)]

    if set(amostras['letra']) != set(letras):
        raise ValueError(f'Faltam letras nas sessões {sessoes}!')


    ## Obtendo as características das mãos ##
    x = torch.tensor(amostras[colunas].to_numpy(dtype=np.float32))


    ## Convertendo as letras em valores numéricos ##
    '''
    A rede neural não trabalha diretamente com as letras.

    Então vamos associar cada letra a um valor inteiro:

    A = 0
    B = 1
    C = 2
    D = 3
    E = 4
    '''

    y = torch.tensor(amostras['letra'].map({letra:i for i,letra in enumerate(letras)}).to_numpy(),dtype=torch.long)


    ## Organizando os dados em batches ##
    dataset = TensorDataset(x,y)

    return DataLoader(dataset,batch_size=batch_size,shuffle=embaralhar)


## Executando uma época ##
def executar_epoca(modelo,dados,criterio,otimizador=None):

    '''
    Essa função será utilizada tanto no treinamento
    quanto na validação da rede neural.

    A diferença é que durante a validação não vamos
    atualizar os pesos e os bias da rede.
    '''

    treinamento = otimizador is not None

    modelo.train(treinamento) ## Ativa ou desativa o modo de treinamento

    perda_total = 0.0
    corretas = 0
    total = 0


    ## Percorrendo os batches ##
    with torch.set_grad_enabled(treinamento):

        for x,y in dados:

            if treinamento:
                otimizador.zero_grad() ## Zera os gradientes calculados anteriormente


            ## Realizando a propagação direta ##
            saida = modelo(x)


            ## Calculando a função de perda ##
            perda = criterio(saida,y)


            ## Realizando a retropropagação ##
            if treinamento:

                perda.backward() ## Calcula os gradientes
                otimizador.step() ## Atualiza os pesos e bias da rede neural


            ## Calculando as métricas ##
            perda_total += perda.item() * len(y)

            predicoes = saida.argmax(dim=1)

            corretas += (predicoes == y).sum().item()

            total += len(y)


    ## Calculando a perda média e a acurácia ##
    perda_media = perda_total / total
    acuracia = corretas / total

    return perda_media,acuracia


## Função principal ##
def main():

    ## Definindo algumas configurações do PyTorch ##
    torch.manual_seed(42) ## Pra facilitar a reprodução dos resultados
    torch.set_num_threads(2)


    ## Carregando o dataset ##
    dados = pd.read_csv(arquivo_dataset)

    if dados[['letra','sessao'] + colunas].isna().any().any() or not np.isfinite(dados[colunas].to_numpy(dtype=np.float32)).all():
        raise ValueError('Deu ruim nos dados! =(')


    ## Separando os dados ##
    treino = preparar_dados(dados,['S01','S02'],True)
    validacao = preparar_dados(dados,['S03'])
    teste = preparar_dados(dados,['S04'])

    '''
    Treinamento: S01 e S02
    Validação: S03
    Teste: S04

    Vamos embaralhar somente os dados de treinamento.
    '''


    ## Inicializando a rede neural ##
    modelo = ClassificadorLibras(len(letras))

    criterio = nn.CrossEntropyLoss()

    otimizador = torch.optim.Adam(modelo.parameters(),lr=learning_rate)


    ## Criando a pasta destinada aos modelos ##
    arquivo_modelo.parent.mkdir(parents=True,exist_ok=True)


    ## Inicializando as variáveis do treinamento ##
    melhor_perda = float('inf')
    sem_melhora = 0

    historico_treino = []
    historico_validacao = []


    ## Realizando o treinamento da rede neural ##
    for epoca in range(num_epocas):

        perda_treino,acuracia_treino = executar_epoca(modelo,treino,criterio,otimizador)

        perda_validacao,acuracia_validacao = executar_epoca(modelo,validacao,criterio)


        ## Armazenando os valores das funções de perda ##
        historico_treino.append(perda_treino)
        historico_validacao.append(perda_validacao)


        ## Exibindo os resultados de cada época ##
        print(f'Epoca {epoca + 1:03d} | Treino: {perda_treino:.4f} ({acuracia_treino:.1%}) | Validacao: {perda_validacao:.4f} ({acuracia_validacao:.1%})')


        ## Armazenando os melhores pesos da rede neural ##
        '''
        Não necessariamente os pesos da última época
        são os melhores pesos obtidos durante o treinamento.

        Vamos salvar o modelo sempre que a função de perda
        da validação diminuir.
        '''

        if perda_validacao < melhor_perda:

            melhor_perda = perda_validacao
            sem_melhora = 0

            torch.save({
                'pesos':modelo.state_dict(),
                'letras':letras,
                'epoca':epoca + 1
            },arquivo_modelo)

        else:

            sem_melhora += 1


        ## Verificando o critério de parada do treinamento ##
        '''
        Se a função de perda da validação não melhorar
        durante 15 épocas consecutivas, vamos interromper
        o treinamento (Early Stopping).
        '''

        if sem_melhora >= paciencia:
            print('Early stopping!')
            break


    ## Carregando os melhores pesos obtidos ##
    checkpoint = torch.load(arquivo_modelo,map_location='cpu',weights_only=True)

    modelo.load_state_dict(checkpoint['pesos'])

    modelo.eval() ## Desativa o Dropout durante a avaliação


    ## Realizando o teste da rede neural ##
    reais = []
    preditas = []

    with torch.no_grad():

        for x,y in teste:

            saida = modelo(x)

            predicoes = saida.argmax(dim=1)

            reais.extend(y.tolist())
            preditas.extend(predicoes.tolist())


    ## Exibindo as métricas de classificação ##
    print('\n## Resultados do teste ##')

    print('Melhor epoca:',checkpoint['epoca'])

    print(classification_report(
        reais,
        preditas,
        labels=list(range(len(letras))),
        target_names=letras,
        zero_division=0
    ))


    ## Exibindo as curvas de treinamento e validação ##
    plt.figure(figsize=(8,5))

    epocas = range(1,len(historico_treino) + 1)

    plt.plot(epocas,historico_treino,label='Treinamento')
    plt.plot(epocas,historico_validacao,label='Validacao')

    plt.xlabel('Epoca')
    plt.ylabel('Loss')

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()


 ## Exibindo a matriz de confusão ##
    ConfusionMatrixDisplay.from_predictions(
    reais,
    preditas,
    labels=list(range(len(letras))),
    display_labels=letras,
    cmap='Blues',
    values_format='d',
    xticks_rotation=45
)

    plt.title('Matriz de confusao - S04 - Experimento 02')
    plt.tight_layout()

    plt.show()


## Executando o programa ##
if __name__ == '__main__':
    main()