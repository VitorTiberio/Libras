# LiTiBraSin - Detecção de Libras

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/Status-Em%20desenvolvimento-orange)

Sistema de reconhecimento de Língua Brasileira de Sinais (Libras)
utilizando técnicas de visão computacional, processamento de imagens
e aprendizado de máquina.

O projeto tem como objetivo desenvolver uma ferramenta capaz de
identificar letras e, futuramente, sinais da Libras em tempo real,
utilizando imagens adquiridas por uma webcam convencional.

Atualmente, o sistema é capaz de reconhecer as letras A, B, C, D e E
do alfabeto manual da Libras, além de identificar determinadas
configurações das mãos que não pertencem às classes conhecidas.

---

## Sumário

- [Objetivos do projeto](#objetivos-do-projeto)
- [Tecnologias utilizadas](#tecnologias-utilizadas)
- [Metodologia](#metodologia)
- [Construção do dataset](#construção-do-dataset)
- [Visualização e análise exploratória](#visualização-e-análise-exploratória)
- [Arquitetura da rede neural](#arquitetura-da-rede-neural)
- [Resultados experimentais](#resultados-experimentais)
- [Reconhecimento em tempo real](#reconhecimento-em-tempo-real)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Instalação](#instalação)
- [Executando o projeto](#executando-o-projeto)
- [Etapas de desenvolvimento](#etapas-de-desenvolvimento)
- [Trabalhos futuros](#trabalhos-futuros)
- [Referências e documentação](#referências-e-documentação)
- [Autor](#autor)

---

## Objetivos do projeto

- Detectar e rastrear mãos em tempo real;
- Extrair pontos anatômicos tridimensionais das mãos;
- Desenvolver técnicas de pré-processamento e normalização dos dados;
- Construir um dataset próprio de Libras;
- Desenvolver ferramentas de visualização e análise das características;
- Implementar e treinar redes neurais para classificação dos sinais;
- Realizar o reconhecimento de letras em tempo real;
- Desenvolver técnicas de rejeição de gestos desconhecidos;
- Investigar técnicas de aumento artificial de dados;
- Avaliar diferentes métodos de extração de características;
- Investigar técnicas de reconhecimento de sinais dinâmicos.

---

## Tecnologias utilizadas

| Tecnologia | Aplicação |
|---|---|
| Python | Linguagem de programação |
| OpenCV | Aquisição e processamento de imagens |
| MediaPipe | Detecção e rastreamento das mãos |
| NumPy | Processamento numérico e vetorial |
| Pandas | Manipulação e organização do dataset |
| Matplotlib | Visualização gráfica dos resultados |
| Scikit-learn | Análise de dados e métricas de classificação |
| PyTorch | Implementação e treinamento das redes neurais |
| Git | Controle de versionamento |
| GitHub | Armazenamento e documentação do projeto |

---

## Metodologia

O sistema foi desenvolvido de maneira modular, permitindo que cada
etapa do processamento seja analisada e aprimorada de forma independente.

O fluxo de processamento utilizado pelo sistema é apresentado a seguir:

```mermaid
flowchart TD
    A[Aquisição de imagens pela webcam] --> B[Detecção das mãos]
    B --> C{Mão válida detectada?}

    C -->|Não| D[Aguardar próximo frame]
    C -->|Sim| E[Extração dos landmarks 3D]

    E --> F[Centralização dos landmarks]
    F --> G[Normalização das coordenadas]
    G --> H[Vetor de 63 características]
    H --> I[Classificação pela MLP]
    I --> J[Softmax]
    J --> K{Classificação aceita?}

    K -->|Sim| L[Exibição da letra reconhecida]
    K -->|Não| M[Gesto não reconhecido]
```

### 1. Aquisição das imagens

A aquisição das imagens é realizada utilizando uma webcam convencional
e a biblioteca OpenCV.

O sistema foi desenvolvido considerando a execução em ambientes
Windows e Linux, permitindo a configuração da resolução de captura
e da quantidade máxima de mãos detectadas.

### 2. Detecção e rastreamento das mãos

A detecção das mãos é realizada utilizando o MediaPipe Hand Landmarker,
que permite identificar 21 pontos anatômicos para cada mão detectada.

Além das coordenadas dos pontos, o modelo fornece informações
relacionadas à lateralidade da mão.

O sistema permite a detecção de até duas mãos simultaneamente,
totalizando 42 pontos anatômicos.

Entretanto, na versão atual, a classificação das letras é realizada
somente quando uma única mão direita é detectada, uma vez que o
dataset experimental foi construído utilizando essa lateralidade.

### 3. Extração dos landmarks

Para cada mão detectada, são utilizadas as coordenadas tridimensionais
fornecidas pelo MediaPipe, denominadas hand world landmarks.

Cada ponto anatômico é representado por três coordenadas espaciais:

$$
P_i = (x_i,y_i,z_i)
$$

São utilizados 21 pontos anatômicos, distribuídos entre o punho
e as articulações dos dedos.

### 4. Pré-processamento dos landmarks

Para diminuir a influência da posição e do tamanho da mão sobre
as características utilizadas pela rede neural, são realizadas
duas operações de pré-processamento:

- Centralização dos pontos em relação ao punho;
- Normalização das coordenadas pela maior distância euclidiana.

#### Centralização

A centralização dos pontos é realizada por:

$$
P'_i = P_i - P_0
$$

em que $P_0$ representa o ponto anatômico correspondente ao punho.

Dessa forma, o punho passa a corresponder à origem do sistema
de coordenadas.

$$
P'_0 = (0,0,0)
$$

#### Normalização

Determina-se a maior distância euclidiana entre o punho e os
demais pontos anatômicos:

$$
d_{\max} =
\max_{i \in \{0,\ldots,20\}}
\left\|P'_i\right\|_2
$$

Em seguida, realiza-se a normalização das coordenadas:

$$
P''_i = \frac{P'_i}{d_{\max}}
$$

Esse procedimento reduz a influência de diferenças de escala
entre as amostras.

A orientação da mão é preservada, uma vez que essa informação
pode ser relevante para a diferenciação dos sinais da Libras.

#### Vetor de características

Após o pré-processamento, cada mão é representada por um vetor
de 63 características:

$$
21 \times 3 = 63
$$

O vetor de características pode ser representado por:

$$
\mathbf{x} =
[x_0,y_0,z_0,\ldots,x_{20},y_{20},z_{20}]^T
$$

As características são utilizadas como entrada da rede neural.

---

## Construção do dataset

O dataset utilizado no projeto é construído a partir de aquisições
realizadas pela própria webcam.

As imagens adquiridas são processadas pelo MediaPipe, e os pontos
anatômicos tridimensionais são centralizados e normalizados antes
de serem armazenados em um arquivo CSV.

Não são armazenadas as imagens originais dos participantes,
somente as características extraídas das mãos e as informações
associadas à aquisição.

Cada amostra possui 67 atributos:

| Informação | Quantidade |
|---|---:|
| Classe correspondente | 1 |
| Identificação do participante | 1 |
| Sessão de aquisição | 1 |
| Lateralidade da mão | 1 |
| Coordenadas normalizadas | 63 |
| **Total** | **67** |

### Dataset experimental inicial

Inicialmente, foram utilizadas cinco letras do alfabeto manual
da Libras:

- A;
- B;
- C;
- D;
- E.

Foram realizadas quatro sessões de aquisição, com 100 amostras
por letra em cada sessão.

O dataset inicial foi constituído por 2.000 amostras.

### Inclusão da classe DESCONHECIDO

Durante os primeiros testes de reconhecimento em tempo real,
observou-se que a rede neural apresentava classificações indevidas
diante de gestos que não pertenciam às classes utilizadas
durante o treinamento.

Para minimizar esse problema, foi acrescentada uma sexta classe,
denominada `DESCONHECIDO`.

Essa classe representa exemplos de configurações que não
correspondem às cinco letras inicialmente reconhecidas.

Foram adquiridas 800 novas amostras, distribuídas em quatro
sessões de aquisição.

### Dataset atual

| Sessão | A | B | C | D | E | DESCONHECIDO | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| S01 | 100 | 100 | 100 | 100 | 100 | 200 | 700 |
| S02 | 100 | 100 | 100 | 100 | 100 | 200 | 700 |
| S03 | 100 | 100 | 100 | 100 | 100 | 200 | 700 |
| S04 | 100 | 100 | 100 | 100 | 100 | 200 | 700 |
| **Total** | **400** | **400** | **400** | **400** | **400** | **800** | **2.800** |

O dataset possui atualmente:

| Informação | Quantidade |
|---|---:|
| Participantes | 1 |
| Sessões de aquisição | 4 |
| Classes | 6 |
| Amostras de letras conhecidas | 2.000 |
| Amostras desconhecidas | 800 |
| Características por amostra | 63 |
| Total de amostras | 2.800 |

As aquisições foram realizadas por um único participante,
utilizando a mão direita.

O dataset não está disponibilizado neste repositório.

---

## Visualização e análise exploratória

Foram desenvolvidas ferramentas específicas para a análise
das características armazenadas no dataset.

### Visualização tridimensional dos landmarks

O visualizador permite reconstruir tridimensionalmente os esqueletos
das mãos utilizando as coordenadas normalizadas.

A ferramenta possibilita:

- Selecionar diferentes classes;
- Navegar entre as amostras adquiridas;
- Rotacionar os esqueletos tridimensionalmente;
- Visualizar os índices dos pontos anatômicos;
- Analisar a configuração espacial das mãos;
- Identificar possíveis inconsistências nas aquisições.

### Análise exploratória dos dados

A análise exploratória contempla:

- Verificação da integridade do dataset;
- Verificação da distribuição das classes;
- Identificação de valores ausentes ou inválidos;
- Identificação de amostras duplicadas;
- Validação da centralização e normalização dos pontos;
- Análise estatística das características;
- Identificação de possíveis outliers;
- Análise de Componentes Principais (PCA);
- Visualização das características em duas e três dimensões.

O PCA é utilizado exclusivamente como ferramenta de análise
exploratória, mantendo-se as 63 características originais
na entrada da rede neural.

---

## Arquitetura da rede neural

Para a classificação das letras estáticas, foi implementada uma
rede neural do tipo Multilayer Perceptron (MLP), utilizando PyTorch.

A arquitetura recebe como entrada as 63 características extraídas
dos pontos anatômicos normalizados.

### Arquitetura atual

```mermaid
flowchart TD
    A[Entrada - 63 características]
    B[Linear - 128 neurônios]
    C[ReLU]
    D[Dropout - 20%]
    E[Linear - 64 neurônios]
    F[ReLU]
    G[Dropout - 20%]
    H[Linear - 6 neurônios]
    I[Softmax durante a inferência]

    A --> B --> C --> D --> E --> F --> G --> H --> I

    I --> J[A]
    I --> K[B]
    I --> L[C]
    I --> M[D]
    I --> N[E]
    I --> O[DESCONHECIDO]
```

### Configuração das camadas

| Camada | Dimensão | Ativação |
|---|---:|---|
| Entrada | 63 | - |
| Camada oculta 1 | 128 | ReLU |
| Dropout | 20% | - |
| Camada oculta 2 | 64 | ReLU |
| Dropout | 20% | - |
| Saída | 6 | Linear |

A arquitetura atual possui 16.838 parâmetros treináveis.

A quantidade de neurônios da camada de saída é definida
dinamicamente, permitindo a inclusão de novas classes sem
a necessidade de modificar as camadas ocultas.

### Função de ativação ReLU

A função de ativação utilizada nas camadas ocultas é a
Rectified Linear Unit (ReLU), definida por:

$$
f(x) = \max(0,x)
$$

### Dropout

O Dropout é utilizado como técnica de regularização durante
o treinamento da rede neural.

Nas duas camadas ocultas, é utilizada uma probabilidade de
Dropout de 20%.

Durante a validação, o teste e a inferência, o Dropout
é desativado.

### Função Softmax

Durante a inferência, a função Softmax é aplicada aos logits
produzidos pela camada de saída:

$$
p_i =
\frac{e^{z_i}}
{\sum_{j=1}^{N}e^{z_j}}
$$

em que $N$ corresponde à quantidade de classes.

A classe predita corresponde ao índice associado ao maior
valor produzido pela função Softmax.

$$
\hat{y} = \arg\max_i(p_i)
$$

### Hiperparâmetros

| Parâmetro | Configuração |
|---|---|
| Otimizador | Adam |
| Função de perda | CrossEntropyLoss |
| Learning rate | 0,001 |
| Batch size | 64 |
| Número máximo de épocas | 100 |
| Dropout | 0,2 |
| Early stopping | 15 épocas |
| Seed | 42 |
| Dispositivo de treinamento | CPU |

Os melhores pesos da rede neural são armazenados considerando
o menor valor da função de perda obtido durante a validação.

---

## Resultados experimentais

### Experimento 01 - Classificação das letras A até E

O primeiro experimento foi realizado utilizando 2.000 amostras,
distribuídas igualmente entre cinco classes.

A separação dos conjuntos de treinamento, validação e teste
foi realizada considerando as sessões de aquisição, evitando
a distribuição aleatória de amostras consecutivas entre
os conjuntos.

#### Separação dos dados

| Conjunto | Sessões | Amostras | Percentual |
|---|---|---:|---:|
| Treinamento | S01 e S02 | 1.000 | 50% |
| Validação | S03 | 500 | 25% |
| Teste | S04 | 500 | 25% |
| **Total** | | **2.000** | **100%** |

#### Curvas de treinamento e validação

As curvas de perda apresentam uma redução significativa durante
as primeiras épocas, seguida pela convergência para valores
próximos de zero.

<p align="center">
    <img src="resultados/curva_treinamento_1.png"
         width="750"
         alt="Curvas de treinamento e validação da MLP v1">
</p>

#### Matriz de confusão

O modelo foi avaliado utilizando as 500 amostras correspondentes
à sessão S04.

<p align="center">
    <img src="resultados/matriz_treinamento_1.png"
         width="550"
         alt="Matriz de confusão da MLP v1">
</p>

#### Métricas de classificação

| Letra | Precisão | Recall | F1-score | Amostras |
|---|---:|---:|---:|---:|
| A | 100% | 100% | 1,00 | 100 |
| B | 100% | 100% | 1,00 | 100 |
| C | 100% | 100% | 1,00 | 100 |
| D | 100% | 100% | 1,00 | 100 |
| E | 100% | 100% | 1,00 | 100 |

| Métrica | Resultado |
|---|---:|
| Acurácia | 100% |
| Precisão macro | 100% |
| Recall macro | 100% |
| F1-score macro | 1,00 |
| Predições corretas | 500 |
| Predições incorretas | 0 |

#### Considerações sobre os resultados

Os resultados obtidos demonstram que a metodologia de extração
e normalização dos landmarks foi capaz de representar características
discriminativas das cinco letras avaliadas nas condições experimentais.

Entretanto, durante os testes realizados em tempo real,
foram observadas algumas limitações:

- Classificação indevida de gestos desconhecidos;
- Classificações indevidas associadas a falsas detecções de mãos;
- Sensibilidade à orientação espacial das mãos;
- Necessidade de posicionamento preciso de determinadas letras.

Essas limitações motivaram o desenvolvimento de um segundo
experimento.

Os pesos da primeira versão da rede neural estão armazenados em:

```text
models/classificador_mlp.pth
```

---

### Experimento 02 - Inclusão da classe DESCONHECIDO

Para minimizar a ocorrência de classificações indevidas,
foi acrescentada uma sexta classe à rede neural,
denominada DESCONHECIDO.

Foram adquiridas 800 novas amostras, totalizando 2.800 amostras
distribuídas entre seis classes.

Foram mantidas as características de entrada, as camadas
ocultas e os hiperparâmetros utilizados no primeiro experimento,
modificando-se a quantidade de neurônios da camada de saída.

#### Separação dos dados

| Conjunto | Sessões | Letras conhecidas | Desconhecidos | Total |
|---|---|---:|---:|---:|
| Treinamento | S01 e S02 | 1.000 | 400 | 1.400 |
| Validação | S03 | 500 | 200 | 700 |
| Teste | S04 | 500 | 200 | 700 |
| **Total** | | **2.000** | **800** | **2.800** |

#### Curvas de treinamento e validação

<p align="center">
    <img src="resultados/curva_treinamento_2.png"
         width="750"
         alt="Curvas de treinamento e validação da MLP v2">
</p>

#### Matriz de confusão

<p align="center">
    <img src="resultados/matriz_treinamento_2.png"
         width="650"
         alt="Matriz de confusão da MLP v2">
</p>

#### Considerações sobre os resultados

A inclusão da classe DESCONHECIDO apresentou resultados
qualitativos satisfatórios durante os testes de reconhecimento
em tempo real.

Observou-se uma redução na ocorrência de classificações
indevidas, especialmente diante de configurações das mãos
que não correspondem às cinco letras conhecidas.

Entretanto, a inclusão dessa classe não garante a rejeição
de todos os gestos desconhecidos ou de falsas detecções
produzidas pelo MediaPipe.

Ainda existem limitações relacionadas à orientação espacial
das mãos, à diversidade das amostras e à capacidade de
generalização para novos participantes.

Os pesos da segunda versão da rede neural estão armazenados em:

```text
models/classificador_mlp_v2.pth
```

---

### Comparação entre os experimentos

| Característica | Experimento 01 | Experimento 02 |
|---|---:|---:|
| Versão da MLP | v1 | v2 |
| Amostras totais | 2.000 | 2.800 |
| Classes | 5 | 6 |
| Características de entrada | 63 | 63 |
| Camada oculta 1 | 128 | 128 |
| Camada oculta 2 | 64 | 64 |
| Neurônios na saída | 5 | 6 |
| Parâmetros treináveis | 16.773 | 16.838 |
| Classe DESCONHECIDO | Não | Sim |
| Reconhecimento em tempo real | Sim | Sim |
| Limiar de confiança | 90% | 90% |

### Limitações experimentais

Os resultados apresentados são preliminares e estão restritos
às condições experimentais adotadas.

Entre as principais limitações, destacam-se:

- Dataset constituído por um único participante;
- Utilização exclusiva da mão direita;
- Quantidade limitada de letras;
- Sensibilidade à orientação espacial das mãos;
- Possibilidade de classificações indevidas de gestos desconhecidos;
- Dependência do desempenho do detector MediaPipe;
- Reutilização da sessão S04 em diferentes experimentos;
- Ausência de avaliação independente com novos participantes.

A expansão do dataset e a realização de novos experimentos
são necessárias para avaliar a robustez e a capacidade de
generalização do sistema.

---

## Reconhecimento em tempo real

A rede neural treinada foi integrada ao sistema de aquisição
de imagens pela webcam.

Durante a execução, são realizadas as seguintes etapas:

1. Aquisição do frame pela webcam;
2. Detecção e rastreamento das mãos;
3. Extração dos pontos anatômicos tridimensionais;
4. Centralização e normalização dos landmarks;
5. Conversão das características para um tensor;
6. Propagação direta pela rede neural;
7. Aplicação da função Softmax;
8. Verificação dos critérios de classificação;
9. Exibição do resultado.

### Critérios de classificação

Na versão atual, uma letra é reconhecida somente quando:

- Uma única mão é detectada;
- A lateralidade corresponde à mão direita;
- As características extraídas são válidas;
- A classe predita corresponde a uma letra conhecida;
- O maior escore Softmax é igual ou superior a 90%.

Caso a classe predita corresponda a DESCONHECIDO ou o maior
escore Softmax seja inferior ao limiar estabelecido,
nenhuma letra será reconhecida.

O limiar de confiança é experimental e poderá ser ajustado
durante o desenvolvimento do projeto.

Um valor elevado produzido pela função Softmax não garante,
necessariamente, que a classificação esteja correta.

### Informações exibidas

Durante a execução do programa, são apresentadas as seguintes
informações:

- Quantidade de mãos detectadas;
- Quantidade de pontos anatômicos;
- Esqueleto das mãos;
- Lateralidade;
- Letra reconhecida;
- Confiança associada à classificação.

---

## Estrutura do projeto

```text
Libras/
├── datasets/
│   └── landmarks.csv
│
├── models/
│   ├── hand_landmarker.task
│   ├── classificador_mlp.pth
│   └── classificador_mlp_v2.pth
│
├── resultados/
│   ├── curva_treinamento_1.png
│   ├── matriz_treinamento_1.png
│   ├── curva_treinamento_2.png
│   └── matriz_treinamento_2.png
│
├── src/
│   ├── __init__.py
│   ├── detector_maos.py
│   ├── preprocessamento.py
│   └── classificador.py
│
├── main.py
├── coletar_dataset.py
├── visualizar_landmarks.py
├── analise_dataset.py
├── treinar_mlp.py
├── requirements.txt
├── .gitignore
└── README.md
```

A estrutura apresentada inclui arquivos gerados localmente
durante a execução e o treinamento dos modelos.

O dataset e o ambiente virtual não são disponibilizados
no repositório.

O modelo pré-treinado do MediaPipe é obtido automaticamente
caso não esteja presente durante a inicialização do detector.

### Descrição dos arquivos

| Arquivo | Funcionalidade |
|---|---|
| `main.py` | Programa principal de reconhecimento em tempo real |
| `detector_maos.py` | Detecção, rastreamento e visualização das mãos |
| `preprocessamento.py` | Centralização e normalização dos landmarks |
| `classificador.py` | Arquitetura da rede neural MLP |
| `coletar_dataset.py` | Aquisição e armazenamento das amostras |
| `visualizar_landmarks.py` | Visualização tridimensional dos esqueletos |
| `analise_dataset.py` | Análise estatística e exploratória do dataset |
| `treinar_mlp.py` | Treinamento, validação e avaliação da rede neural |
| `requirements.txt` | Dependências do projeto |
| `resultados/` | Resultados gráficos dos experimentos |
| `models/` | Modelos utilizados pelo sistema |

---

## Instalação

### 1. Clonando o repositório

```bash
git clone https://github.com/VitorTiberio/Libras.git
cd Libras
```

### 2. Criando o ambiente virtual

Recomenda-se utilizar Python 3.11.

```bash
python -m venv .venv
```

### 3. Ativando o ambiente virtual

#### Windows - PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

#### Linux

```bash
source .venv/bin/activate
```

### 4. Instalando as dependências

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Executando o projeto

### Reconhecimento em tempo real

```bash
python main.py
```

O programa realiza a aquisição das imagens pela webcam,
detecta os pontos anatômicos das mãos e realiza a classificação
utilizando os pesos previamente treinados da segunda versão da MLP.

Atualmente, são reconhecidas as seguintes letras:

| Letra | Status |
|---|---|
| A | Implementada |
| B | Implementada |
| C | Implementada |
| D | Implementada |
| E | Implementada |
| Demais letras | Em desenvolvimento |

O sistema também possui uma classe destinada à identificação
de determinadas configurações desconhecidas.

Pressione ESC para encerrar a execução.

### Aquisição do dataset

```bash
python coletar_dataset.py
```

Durante a execução, serão solicitadas as informações
correspondentes à aquisição:

- Classe;
- Identificação do participante;
- Sessão de aquisição.

Pressione ESPAÇO para iniciar ou pausar a aquisição das amostras.

Pressione ESC para encerrar o programa.

As características serão armazenadas em:

```text
datasets/landmarks.csv
```

### Visualização tridimensional

```bash
python visualizar_landmarks.py
```

Permite visualizar interativamente os esqueletos tridimensionais
correspondentes às amostras armazenadas no dataset.

### Análise exploratória

```bash
python analise_dataset.py
```

Realiza a análise estatística das características, a verificação
da normalização e a visualização dos resultados do PCA.

### Treinamento da rede neural

```bash
python treinar_mlp.py
```

Para reproduzir o segundo experimento, é necessário possuir
um dataset contendo as seguintes classes:

- A;
- B;
- C;
- D;
- E;
- DESCONHECIDO.

As amostras devem estar distribuídas nas sessões
S01, S02, S03 e S04.

Após o treinamento, os melhores pesos da rede neural serão
armazenados em:

```text
models/classificador_mlp_v2.pth
```

Também serão exibidas as curvas de treinamento e validação,
a matriz de confusão e as métricas de classificação.

---

## Etapas de desenvolvimento

### Detecção e pré-processamento

- [x] Estruturação do projeto
- [x] Configuração do ambiente virtual
- [x] Aquisição de imagens pela webcam
- [x] Detecção e rastreamento das mãos
- [x] Extração dos pontos anatômicos
- [x] Centralização dos landmarks
- [x] Normalização das características

### Construção e análise do dataset

- [x] Implementação da ferramenta de aquisição
- [x] Construção do dataset experimental inicial
- [x] Visualização tridimensional dos landmarks
- [x] Análise exploratória e PCA
- [x] Aquisição de exemplos de gestos desconhecidos
- [ ] Expansão do dataset para novos participantes
- [ ] Aquisição de amostras utilizando a mão esquerda
- [ ] Implementação de Data Augmentation

### Aprendizado de máquina

- [x] Implementação da rede neural MLP
- [x] Treinamento da primeira versão da MLP
- [x] Avaliação experimental da primeira MLP
- [x] Inclusão da classe DESCONHECIDO
- [x] Treinamento da segunda versão da MLP
- [x] Integração da MLP ao programa principal
- [x] Reconhecimento das letras A até E em tempo real
- [x] Rejeição preliminar de gestos desconhecidos
- [ ] Avaliação quantitativa da rejeição
- [ ] Extração de características angulares
- [ ] Investigação de novas arquiteturas
- [ ] Estabilização temporal das predições
- [ ] Avaliação da capacidade de generalização

### Expansão do sistema

- [ ] Reconhecimento utilizando ambas as lateralidades
- [ ] Reconhecimento das demais letras estáticas
- [ ] Reconhecimento de letras dinâmicas
- [ ] Reconhecimento de sinais envolvendo duas mãos
- [ ] Extração de características corporais
- [ ] Extração de características faciais
- [ ] Reconhecimento de sinais da Libras
- [ ] Desenvolvimento de uma interface gráfica

---

## Trabalhos futuros

### Data Augmentation

Pretende-se investigar técnicas de aumento artificial de dados
diretamente nas coordenadas tridimensionais dos landmarks.

Entre as transformações a serem investigadas, destacam-se:

- Pequenas rotações espaciais;
- Perturbações controladas nas coordenadas;
- Variações geometricamente plausíveis dos pontos anatômicos.

As transformações deverão preservar as características
linguísticas e anatômicas das letras representadas.

O objetivo é aumentar a diversidade das amostras de treinamento
e reduzir a sensibilidade do classificador a pequenas variações
na orientação das mãos.

### Extração de características angulares

Além das coordenadas tridimensionais, pretende-se investigar
a utilização de características relacionadas à configuração
geométrica das mãos.

Entre essas características, destacam-se:

- Ângulos entre as articulações dos dedos;
- Distâncias relativas entre pontos anatômicos;
- Relações geométricas entre os dedos;
- Orientação espacial da palma da mão.

Essas informações poderão complementar o vetor de características
utilizado atualmente pela rede neural.

### Rejeição de gestos desconhecidos

Pretende-se investigar técnicas adicionais de detecção de
amostras fora da distribuição de treinamento, também conhecidas
como Out-of-Distribution Detection (OOD).

O objetivo é reduzir a ocorrência de classificações indevidas
diante de configurações desconhecidas e avaliar quantitativamente
a capacidade de rejeição do sistema.

### Estabilização temporal

Serão investigadas técnicas de processamento temporal das
predições, visando reduzir oscilações nas classificações
durante a execução em tempo real.

### Reconhecimento de sinais dinâmicos

Pretende-se investigar arquiteturas de redes neurais capazes
de processar sequências temporais, como:

- Recurrent Neural Networks (RNN);
- Long Short-Term Memory (LSTM);
- Gated Recurrent Unit (GRU).

Essas arquiteturas poderão possibilitar o reconhecimento
de letras e sinais que envolvem movimentos.

### Expansão do reconhecimento de Libras

Também serão investigadas técnicas de fusão de características
das mãos, da postura corporal e das expressões faciais,
considerando a importância dessas informações para o
reconhecimento da Libras.

---

## Histórico de experimentos

| Experimento | Descrição | Status |
|---|---|---|
| 01 | Classificação das letras A até E utilizando MLP | Concluído |
| 02 | Inclusão da classe DESCONHECIDO | Concluído |
| 03 | Data Augmentation dos landmarks tridimensionais | Planejado |
| 04 | Extração de características angulares | Planejado |
| 05 | Estabilização temporal das classificações | Planejado |

---

## Referências e documentação

- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- [OpenCV](https://opencv.org/)
- [PyTorch](https://pytorch.org/)
- [Scikit-learn](https://scikit-learn.org/)
- [NumPy](https://numpy.org/)
- [Pandas](https://pandas.pydata.org/)
- [Matplotlib](https://matplotlib.org/)

---

## Autor

**Vitor Augusto Tibério**

Estudante de Engenharia Elétrica

Escola de Engenharia de São Carlos - EESC

Universidade de São Paulo - USP

Departamento de Engenharia Elétrica e de Computação - SEL

- E-mail: vitortiberio@usp.br
- GitHub: [VitorTiberio](https://github.com/VitorTiberio)

---

## Status do projeto

Projeto independente em desenvolvimento, com foco no estudo
e na aplicação de técnicas de visão computacional,
processamento de sinais e aprendizado de máquina para
o reconhecimento da Língua Brasileira de Sinais (Libras).

O sistema possui caráter experimental e ainda não constitui
uma ferramenta completa de tradução de Libras.
