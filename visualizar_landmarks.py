"""
@author: Vitor Augusto Tibério - vitortiberio@usp.br - SEL/EESC/USP
"""

## Importando as bibliotecas ##
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Button


## Definindo as bases dos arquivos ##
base_dir = Path(__file__).resolve().parent
arquivo_dataset = base_dir / 'datasets' / 'landmarks.csv'


## Definindo as conexões entre os pontos de interesse ##
conexoes = [
    (0,1),(1,2),(2,3),(3,4),       ## Polegar
    (0,5),(5,6),(6,7),(7,8),       ## Indicador
    (5,9),(9,10),(10,11),(11,12),  ## Médio
    (9,13),(13,14),(14,15),(15,16), ## Anelar
    (13,17),(17,18),(18,19),(19,20), ## Mindinho
    (17,0) ## Fechando o contorno da palma
]


## Definindo as colunas correspondentes aos pontos ##
colunas = [f'{eixo}{i}' for i in range(21) for eixo in ('x','y','z')]


## Função principal ##
def main():

    ## Carregando o dataset ##
    if not arquivo_dataset.is_file():
        raise FileNotFoundError('Não encontrei o dataset! Verificar o caminho do arquivo. =(')

    dados = pd.read_csv(arquivo_dataset)

    # Verifica se temos as colunas necessárias
    if not set(colunas + ['letra','participante','sessao','mao']).issubset(dados.columns):
        raise ValueError('O dataset não possui todas as colunas necessárias!')

    if dados.empty:
        raise ValueError('O dataset está vazio!')

    # Verifica se temos coordenadas válidas
    if not np.isfinite(dados[colunas].to_numpy(dtype=float)).all():
        raise ValueError('Deu ruim nas coordenadas do dataset! =(')


    ## Inicializando as variáveis ##
    letras = sorted(dados['letra'].unique()) ## Obtém todas as letras disponíveis no dataset
    letra = letras[0]
    indice = 0

    amostras = dados[dados['letra'] == letra].reset_index(drop=True)

    print('LiTibraSin Vision - Visualizador de landmarks')
    print(f'Quantidade de amostras: {len(dados)}')
    print(f'Letras disponíveis: {letras}')


    ## Criando a figura ##
    fig = plt.figure(figsize=(10,7))
    fig.subplots_adjust(left=0.25,bottom=0.15,right=0.97,top=0.88)

    ax = fig.add_subplot(111,projection='3d')
    ax.view_init(elev=15,azim=-75)

    fig.suptitle('LiTibraSin Vision - Visualizador de landmarks')


    ## Criando o seletor das letras ##
    '''
    A ideia é selecionar as letras diretamente na figura,
    sem precisar ficar encerrando o código pra visualizar
    as amostras de uma outra letra.
    '''
    ax_letras = fig.add_axes([0.04,0.40,0.15,0.35])
    seletor = RadioButtons(ax_letras,letras)
    ax_letras.set_title('Letras')


    ## Criando os botões para navegar entre as amostras ##
    ax_anterior = fig.add_axes([0.33,0.04,0.20,0.06])
    ax_proxima = fig.add_axes([0.57,0.04,0.20,0.06])

    botao_anterior = Button(ax_anterior,'Anterior')
    botao_proxima = Button(ax_proxima,'Próxima')


    ## Atualizando a visualização dos pontos ##
    def atualizar():

        ## Obtendo os pontos da amostra selecionada ##
        amostra = amostras.iloc[indice]

        '''
        No dataset, as características estão armazenadas
        em um vetor de 63 elementos.

        Pra conseguir visualizar os pontos novamente,
        precisamos transformar esse vetor em uma matriz 21x3.
        '''
        pontos = amostra[colunas].to_numpy(dtype=float).reshape(21,3)


        ## Salvando a orientação atual da figura ##
        '''
        Essa parte é pra não perder a orientação que estamos
        visualizando quando mudamos de amostra.
        '''
        elevacao, azimute = ax.elev, ax.azim
        ax.clear()


        ## Separando as coordenadas dos pontos ##
        x,y,z = pontos.T


        ## Desenhando as conexões entre os pontos ##
        '''
        Utilizei -y no eixo vertical da figura pra visualizar
        a mão de uma forma mais intuitiva.

        Essa mudança é feita somente na visualização,
        não estamos alterando os valores do dataset.
        '''
        for a,b in conexoes:
            ax.plot(x[[a,b]],z[[a,b]],-y[[a,b]],color='royalblue',linewidth=2)


        ## Desenhando os pontos de interesse ##
        ax.scatter(x,z,-y,color='green',s=30)

        # Destacando o punho, que corresponde à origem
        ax.scatter(x[0],z[0],-y[0],color='red',s=45)


        ## Numerando os pontos de interesse ##
        for i in range(21):
            ax.text(x[i],z[i],-y[i],str(i),fontsize=8)


        ## Definindo os eixos da figura ##
        ax.set_xlabel('x')
        ax.set_ylabel('z')
        ax.set_zlabel('-y')

        '''
        Como os pontos foram normalizados, sabemos que
        suas coordenadas estão compreendidas entre -1 e 1.

        Vamos manter os limites dos eixos fixos pra facilitar
        a comparação entre as diferentes amostras.
        '''
        ax.set_xlim(-1.05,1.05)
        ax.set_ylim(-1.05,1.05)
        ax.set_zlim(-1.05,1.05)

        ax.set_box_aspect((1,1,1)) ## Mantém a mesma escala visual nos três eixos


        ## Recuperando a orientação da figura ##
        ax.view_init(elev=elevacao,azim=azimute)


        ## Exibindo as informações da amostra ##
        ax.set_title(
            f'Letra {letra} | Amostra {indice + 1}/{len(amostras)}\n'
            f'{amostra["participante"]} | {amostra["sessao"]} | {amostra["mao"]}'
        )

        fig.canvas.draw_idle() ## Atualiza a figura


    ## Selecionando uma nova letra ##
    def selecionar_letra(valor):

        nonlocal letra, indice, amostras

        letra = valor
        indice = 0 ## Volta pra primeira amostra da letra selecionada

        amostras = dados[dados['letra'] == letra].reset_index(drop=True)

        atualizar()


    ## Visualizando a amostra anterior ##
    def anterior(evento):
        nonlocal indice
        indice = (indice - 1) % len(amostras)
        atualizar()


    ## Visualizando a próxima amostra ##
    def proxima(evento):
        nonlocal indice
        indice = (indice + 1) % len(amostras)
        atualizar()


    ## Associando os botões às suas respectivas funções ##
    seletor.on_clicked(selecionar_letra)
    botao_anterior.on_clicked(anterior)
    botao_proxima.on_clicked(proxima)

    ## Exibindo a primeira amostra ##
    atualizar()
    plt.show()


## Executando o programa ##
if __name__ == '__main__':
    main()