"""
@author: Vitor Augusto Tibério - vitortiberio@usp.br - SEL/EESC/USP
"""

## Importando as bibliotecas ##
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


## Definindo as bases dos arquivos ##
base_dir = Path(__file__).resolve().parent
arquivo_dataset = base_dir / 'datasets' / 'landmarks.csv'


## Definindo as colunas correspondentes aos pontos ##
colunas = [f'{eixo}{i}' for i in range(21) for eixo in ('x','y','z')]


## Verificando a integridade do dataset ##
def verificar_dataset(dados):

    if dados.empty:
        raise ValueError('O dataset está vazio! =(')

    colunas_necessarias = ['letra','participante','sessao','mao'] + colunas

    if not set(colunas_necessarias).issubset(dados.columns):
        raise ValueError('Deu ruim nas colunas do dataset!')

    if dados[colunas_necessarias].isnull().any().any():
        raise ValueError('Foram encontrados valores ausentes no dataset!')

    caracteristicas = dados[colunas].to_numpy(dtype=float)

    if not np.isfinite(caracteristicas).all():
        raise ValueError('Foram encontrados valores inválidos!')

    print('\nDataset carregado corretamente! =)')


## Verificando a normalização dos pontos ##
def verificar_normalizacao(caracteristicas):

    '''
    Como normalizamos os pontos em relação ao punho,
    esperamos que suas coordenadas sejam (0,0,0).

    Além disso, a maior distância entre o punho e os
    demais pontos deve ser aproximadamente igual a 1.
    '''

    pontos = caracteristicas.reshape(-1,21,3)

    punhos = pontos[:,0,:] ## Obtém as coordenadas dos punhos de todas as amostras

    distancias = np.linalg.norm(pontos,axis=2)
    distancias_max = np.max(distancias,axis=1)

    erro_punho = np.max(np.abs(punhos))
    erro_normalizacao = np.max(np.abs(distancias_max - 1))

    print('\n## Verificação da normalização ##')
    print(f'Menor coordenada: {caracteristicas.min():.6f}')
    print(f'Maior coordenada: {caracteristicas.max():.6f}')
    print(f'Erro máximo dos punhos: {erro_punho:.2e}')
    print(f'Erro máximo da normalização: {erro_normalizacao:.2e}')

    if erro_punho < 1e-6 and erro_normalizacao < 1e-6:
        print('Normalização funcionando certinho! =)')
    else:
        print('Verificar a normalização dos pontos! =(')


## Verificando possíveis outliers ##
def verificar_outliers(caracteristicas):

    '''
    A ideia aqui é verificar quais amostras estão muito
    distantes do comportamento médio de uma determinada letra.

    Vamos utilizar a distância euclidiana em relação ao centro
    da classe e o MAD (Median Absolute Deviation).

    Não vamos excluir nenhuma amostra automaticamente,
    pq uma amostra diferente não necessariamente está errada.
    '''

    centro = np.mean(caracteristicas,axis=0)

    ## Calculando as distâncias em relação ao centro da classe ##
    distancias = np.linalg.norm(caracteristicas - centro,axis=1)

    mediana = np.median(distancias)
    mad = np.median(np.abs(distancias - mediana))

    if mad <= 1e-8: ## Evita uma possível divisão por zero
        return np.array([],dtype=int)

    ## Calculando o Z-score modificado ##
    z_score = 0.67448975 * (distancias - mediana) / mad

    # Considera como possíveis outliers as amostras com Z-score maior que 3.5
    indices = np.where(z_score > 3.5)[0]

    return indices


## Realizando a análise estatística das letras ##
def analisar_letras(dados):

    letras = sorted(dados['letra'].unique())

    print('\n## Análise estatística das letras ##')

    for letra in letras:

        amostras = dados[dados['letra'] == letra]
        caracteristicas = amostras[colunas].to_numpy(dtype=float)

        ## Calculando a média e o desvio padrão das características ##
        media = np.mean(caracteristicas,axis=0)
        desvio = np.std(caracteristicas,axis=0)

        desvio_medio = np.mean(desvio)

        ## Verificando possíveis outliers ##
        outliers = verificar_outliers(caracteristicas)

        print(f'\nLetra: {letra}')
        print(f'Quantidade de amostras: {len(amostras)}')
        print(f'Desvio padrão médio: {desvio_medio:.6f}')
        print(f'Possíveis outliers: {len(outliers)}')

        if len(outliers) > 0:
            print('Amostras:',(outliers + 1).tolist()) ## Soma 1 pq no Python os índices começam em 0


## Realizando a análise de componentes principais (PCA) ##
def analisar_pca(dados,caracteristicas):

    '''
    Cada mão está sendo representada por 63 características.

    Como não conseguimos visualizar um espaço de 63 dimensões,
    vamos utilizar o PCA pra representar os dados em duas e
    três dimensões.

    Por enquanto, o PCA será utilizado somente pra análise
    do dataset, não vamos modificar a entrada da nossa rede.
    '''

    pca = PCA(n_components=3)
    componentes = pca.fit_transform(caracteristicas)

    variancia = pca.explained_variance_ratio_ * 100

    print('\n## Análise de componentes principais ##')

    for i in range(3):
        print(f'PC{i + 1}: {variancia[i]:.2f}%')

    print(f'Variância acumulada em 2D: {sum(variancia[:2]):.2f}%')
    print(f'Variância acumulada em 3D: {sum(variancia):.2f}%')


    ## Obtendo as letras disponíveis no dataset ##
    letras = sorted(dados['letra'].unique())
    cores = plt.get_cmap('tab20',len(letras))


    ## Criando a figura correspondente ao PCA 2D ##
    fig_2d, ax_2d = plt.subplots(figsize=(9,7))

    for i, letra in enumerate(letras):

        indices = dados['letra'].to_numpy() == letra

        ax_2d.scatter(
            componentes[indices,0],
            componentes[indices,1],
            color=cores(i),
            label=letra,
            alpha=0.7
        )

    ax_2d.set_title('LiTibraSin Vision - PCA 2D')
    ax_2d.set_xlabel(f'PC1 ({variancia[0]:.2f}%)')
    ax_2d.set_ylabel(f'PC2 ({variancia[1]:.2f}%)')

    ax_2d.legend(title='Letras')
    ax_2d.grid(alpha=0.3)

    fig_2d.tight_layout()


    ## Criando a figura correspondente ao PCA 3D ##
    fig_3d = plt.figure(figsize=(10,8))
    ax_3d = fig_3d.add_subplot(111,projection='3d')

    for i, letra in enumerate(letras):

        indices = dados['letra'].to_numpy() == letra

        ax_3d.scatter(
            componentes[indices,0],
            componentes[indices,1],
            componentes[indices,2],
            color=cores(i),
            label=letra,
            alpha=0.7
        )

    ax_3d.set_title('LiTibraSin Vision - PCA 3D')
    ax_3d.set_xlabel(f'PC1 ({variancia[0]:.2f}%)')
    ax_3d.set_ylabel(f'PC2 ({variancia[1]:.2f}%)')
    ax_3d.set_zlabel(f'PC3 ({variancia[2]:.2f}%)')

    ax_3d.legend(title='Letras')

    fig_3d.tight_layout()


## Verificando o balanceamento do dataset ##
def visualizar_distribuicao(dados):

    quantidade = dados['letra'].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8,5))

    barras = ax.bar(quantidade.index,quantidade.values,color='royalblue')

    ax.set_title('LiTibraSin Vision - Distribuição das amostras')
    ax.set_xlabel('Letras')
    ax.set_ylabel('Quantidade de amostras')

    ax.bar_label(barras,padding=3)
    ax.set_ylim(0,quantidade.max() * 1.15)
    ax.grid(axis='y',alpha=0.3)

    fig.tight_layout()


## Função principal ##
def main():

    ## Carregando o dataset ##
    if not arquivo_dataset.is_file():
        raise FileNotFoundError('Não encontrei o dataset! =(')

    dados = pd.read_csv(arquivo_dataset)

    verificar_dataset(dados)


    ## Extraindo as características ##
    caracteristicas = dados[colunas].to_numpy(dtype=float)


    ## Exibindo as informações do dataset ##
    print('\n## Informações gerais do dataset ##')
    print(f'Quantidade de amostras: {len(dados)}')
    print(f'Quantidade de características: {caracteristicas.shape[1]}')
    print(f'Quantidade de letras: {dados["letra"].nunique()}')
    print(f'Quantidade de participantes: {dados["participante"].nunique()}')
    print(f'Quantidade de sessões: {len(dados[["participante","sessao"]].drop_duplicates())}')
    print(f'Amostras duplicadas: {dados.duplicated().sum()}')

    print('\nDistribuição das amostras:')
    print(dados['letra'].value_counts().sort_index())


    ## Verificando a normalização ##
    verificar_normalizacao(caracteristicas)


    ## Realizando a análise estatística ##
    analisar_letras(dados)


    ## Realizando a análise de componentes principais ##
    analisar_pca(dados,caracteristicas)


    ## Verificando o balanceamento do dataset ##
    visualizar_distribuicao(dados)


    ## Exibindo os gráficos ##
    plt.show()


## Executando o programa ##
if __name__ == '__main__':
    main()