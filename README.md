# LiTibraSin Vision

Sistema de reconhecimento de Língua Brasileira de Sinais (Libras)
utilizando técnicas de visão computacional, processamento de imagens
e aprendizado de máquina.

O projeto tem como objetivo desenvolver uma ferramenta capaz de
identificar letras e, futuramente, sinais da Libras em tempo real,
utilizando imagens adquiridas por uma webcam convencional.

---

## Objetivos do projeto

- Detectar e rastrear mãos em tempo real;
- Extrair pontos anatômicos das mãos;
- Desenvolver técnicas de pré-processamento e normalização dos dados;
- Construir um dataset próprio de Libras;
- Desenvolver ferramentas de visualização e análise das características;
- Implementar e treinar redes neurais para classificação dos sinais;
- Realizar o reconhecimento de letras e sinais em tempo real;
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

---

## Metodologia

O sistema foi desenvolvido de maneira modular, permitindo que cada etapa
do processamento seja analisada e aprimorada de forma independente.

O fluxo de processamento proposto é apresentado a seguir:

```mermaid
flowchart TD
    A[Aquisição de imagens pela webcam] --> B[Detecção das mãos]
    B --> C[Extração dos pontos anatômicos]
    C --> D[Centralização dos landmarks]
    D --> E[Normalização das coordenadas]
    E --> F[Extração das características]
    F --> G[Classificação pela rede neural MLP]
    G --> H[Reconhecimento da letra]
```

### 1. Aquisição das imagens

A aquisição das imagens é realizada utilizando uma webcam convencional
e a biblioteca OpenCV.

O sistema possui suporte à execução em ambientes Windows e Linux,
permitindo a configuração da resolução de captura e da quantidade
máxima de mãos detectadas.

### 2. Detecção e rastreamento das mãos

A detecção das mãos é realizada utilizando o MediaPipe Hand Landmarker,
que permite identificar 21 pontos anatômicos para cada mão detectada.

Além das coordenadas dos pontos, o modelo fornece informações
relacionadas à lateralidade da mão.

O sistema permite a detecção de até duas mãos simultaneamente,
totalizando 42 pontos anatômicos.

### 3. Pré-processamento dos landmarks

Para diminuir a influência da posição e do tamanho da mão sobre
as características utilizadas pela rede neural, são realizadas
duas operações de pré-processamento:

- Centralização dos pontos em relação ao punho;
- Normalização das coordenadas pela maior distância euclidiana.

Considerando cada ponto anatômico da mão como:

$$
P_i = (x_i,y_i,z_i)
$$

A centralização dos pontos é realizada por:

$$
P'_i = P_i - P_0
$$

em que $P_0$ representa o ponto anatômico correspondente ao punho.

Em seguida, determina-se a maior distância euclidiana entre
o punho e os demais pontos:

$$
d_{\max} = \max_i \left\| P'_i \right\|_2
$$

A normalização das coordenadas é realizada por:

$$
P''_i = \frac{P'_i}{d_{\max}}
$$

Após o pré-processamento, cada mão é representada por um vetor
de 63 características:

$$
21 \times 3 = 63
$$

A orientação da mão é preservada, uma vez que essa informação
pode ser relevante para a diferenciação dos sinais da Libras.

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
| Letra correspondente | 1 |
| Identificação do participante | 1 |
| Sessão de aquisição | 1 |
| Lateralidade da mão | 1 |
| Coordenadas normalizadas | 63 |
| **Total** | **67** |

### Dataset experimental inicial

Inicialmente, foram utilizadas cinco letras do alfabeto manual
da Libras: A, B, C, D e E.

Foram realizadas quatro sessões de aquisição, com 100 amostras
por letra em cada sessão.

| Sessão | A | B | C | D | E | Total |
|---|---:|---:|---:|---:|---:|---:|
| S01 | 100 | 100 | 100 | 100 | 100 | 500 |
| S02 | 100 | 100 | 100 | 100 | 100 | 500 |
| S03 | 100 | 100 | 100 | 100 | 100 | 500 |
| S04 | 100 | 100 | 100 | 100 | 100 | 500 |
| **Total** | **400** | **400** | **400** | **400** | **400** | **2.000** |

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

- Selecionar diferentes letras;
- Navegar entre as amostras adquiridas;
- Rotacionar os esqueletos tridimensionalmente;
- Visualizar os índices dos pontos anatômicos;
- Identificar possíveis inconsistências nas aquisições.

### Análise exploratória dos dados

A análise exploratória contempla:

- Verificação da integridade do dataset;
- Verificação do balanceamento das classes;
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

```mermaid
flowchart TD
    A[Entrada - 63 características]
    B[Linear - 128 neurônios]
    C[ReLU]
    D[Dropout - 20%]
    E[Linear - 64 neurônios]
    F[ReLU]
    G[Dropout - 20%]
    H[Linear - 5 classes]

    A --> B --> C --> D --> E --> F --> G --> H
```

### Configuração das camadas

| Camada | Dimensão | Ativação |
|---|---:|---|
| Entrada | 63 | - |
| Camada oculta 1 | 128 | ReLU |
| Dropout | 20% | - |
| Camada oculta 2 | 64 | ReLU |
| Dropout | 20% | - |
| Saída | 5 | Linear |

A arquitetura possui 16.773 parâmetros treináveis.

A função Softmax é prevista para a etapa de inferência,
permitindo obter os escores associados às classes.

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

---

## Resultados experimentais

### Experimento 01 - Classificação das letras A até E

O primeiro experimento foi realizado utilizando 2.000 amostras,
distribuídas igualmente entre as cinco classes.

A separação dos conjuntos de treinamento, validação e teste
foi realizada considerando as sessões de aquisição, evitando
a distribuição aleatória de amostras consecutivas entre os conjuntos.

| Conjunto | Sessões | Amostras | Percentual |
|---|---|---:|---:|
| Treinamento | S01 e S02 | 1.000 | 50% |
| Validação | S03 | 500 | 25% |
| Teste | S04 | 500 | 25% |
| **Total** | | **2.000** | **100%** |

### Curvas de treinamento e validação

As curvas de perda apresentam uma redução significativa durante
as primeiras épocas, seguida pela convergência para valores
próximos de zero.

<p align="center">
    <img src="resultados/curva_treinamento_1.png"
         width="750"
         alt="Curvas de treinamento e validação da MLP">
</p>

### Matriz de confusão

O modelo foi avaliado utilizando as 500 amostras correspondentes
à sessão S04.

<p align="center">
    <img src="resultados/matriz_treinamento_1.png"
         width="550"
         alt="Matriz de confusão da MLP">
</p>

### Métricas de classificação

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

### Considerações sobre os resultados

Os resultados obtidos demonstram que a metodologia de extração
e normalização dos landmarks foi capaz de representar características
discriminativas das cinco letras avaliadas.

Entretanto, os resultados são preliminares e estão restritos
às condições experimentais adotadas.

O dataset foi construído utilizando apenas um participante e uma
lateralidade da mão. Além disso, a sessão S04 foi utilizada em
experimentos preliminares com outros classificadores.

Portanto, os resultados não constituem uma avaliação definitiva
da capacidade de generalização do sistema.

A expansão do dataset, a inclusão de novos participantes e a
avaliação em condições independentes são necessárias para verificar
a robustez do modelo.

---

## Estrutura do repositório

```text
Libras/
├── .vscode/
│   └── settings.json
│
├── datasets/
│   └── landmarks.csv
│
├── models/
│   ├── hand_landmarker.task
│   └── classificador_mlp.pth
│
├── resultados/
│   ├── curva_treinamento_1.png
│   └── matriz_treinamento_1.png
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
├── setup.ps1
├── .gitignore
└── README.md
```

A pasta `datasets` é gerada localmente durante a aquisição.

O modelo pré-treinado do MediaPipe é obtido automaticamente
durante a primeira execução do programa.

### Descrição dos arquivos

| Arquivo | Funcionalidade |
|---|---|
| `main.py` | Programa principal de detecção das mãos |
| `detector_maos.py` | Detecção, rastreamento e visualização das mãos |
| `preprocessamento.py` | Centralização e normalização dos landmarks |
| `coletar_dataset.py` | Aquisição e armazenamento das amostras |
| `visualizar_landmarks.py` | Visualização tridimensional dos esqueletos |
| `analise_dataset.py` | Análise estatística e exploratória do dataset |
| `classificador.py` | Arquitetura da rede neural MLP |
| `treinar_mlp.py` | Treinamento, validação e avaliação da rede neural |
| `requirements.txt` | Dependências do projeto |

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

### Detecção das mãos

Para executar o programa principal:

```bash
python main.py
```

O programa realiza a aquisição das imagens pela webcam,
detecta as mãos e desenha seus respectivos pontos anatômicos.

Pressione ESC para encerrar a execução.

A integração do classificador treinado ao reconhecimento em
tempo real será realizada na próxima etapa do desenvolvimento.

### Aquisição do dataset

```bash
python coletar_dataset.py
```

Durante a execução, serão solicitadas as informações
correspondentes à aquisição:

- Letra;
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

Para realizar o treinamento experimental original, é necessário
possuir um dataset com as letras A, B, C, D e E, distribuídas
nas sessões S01, S02, S03 e S04.

Após o treinamento, os melhores pesos da rede neural serão
armazenados em:

```text
models/classificador_mlp.pth
```

Também serão exibidas as curvas de treinamento e validação,
a matriz de confusão e as métricas de classificação.

---

## Etapas de desenvolvimento

- [x] Estruturação do projeto
- [x] Configuração do ambiente virtual
- [x] Aquisição de imagens pela webcam
- [x] Detecção e rastreamento das mãos
- [x] Extração dos pontos anatômicos
- [x] Centralização dos landmarks
- [x] Normalização das características
- [x] Implementação da ferramenta de aquisição
- [x] Construção do dataset experimental inicial
- [x] Visualização tridimensional dos landmarks
- [x] Análise exploratória e PCA
- [x] Implementação da rede neural MLP
- [x] Treinamento e avaliação experimental da MLP
- [ ] Reconhecimento das letras em tempo real
- [ ] Estabilização temporal das predições
- [ ] Rejeição de gestos desconhecidos
- [ ] Classificação utilizando ambas as lateralidades
- [ ] Expansão do dataset para novos participantes
- [ ] Reconhecimento das demais letras estáticas
- [ ] Reconhecimento de letras e sinais dinâmicos
- [ ] Reconhecimento de sinais envolvendo duas mãos
- [ ] Desenvolvimento de uma interface gráfica
- [ ] Avaliação da capacidade de generalização do sistema

---

## Trabalhos futuros

As próximas etapas do projeto incluem a integração do classificador
ao sistema de aquisição de imagens e a expansão do dataset para
as demais letras do alfabeto manual da Libras.

Pretende-se investigar arquiteturas de redes neurais capazes de
processar sequências temporais, como Long Short-Term Memory (LSTM)
e Gated Recurrent Unit (GRU), possibilitando o reconhecimento
de sinais que envolvem movimentos.

Também serão investigadas técnicas de fusão de características
das mãos, da postura corporal e das expressões faciais,
considerando a importância dessas informações para o
reconhecimento da Libras.

---

## Referências e documentação

- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- [OpenCV](https://opencv.org/)
- [PyTorch](https://pytorch.org/)
- [Scikit-learn](https://scikit-learn.org/)
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/)

---

## Autor

**Vitor Augusto Tibério**

Engenharia Elétrica

Escola de Engenharia de São Carlos - EESC

Universidade de São Paulo - USP

Departamento de Engenharia Elétrica e de Computação - SEL

- E-mail: vitortiberio@usp.br
- GitHub: [VitorTiberio](https://github.com/VitorTiberio)

---

## Status do projeto

Projeto em desenvolvimento.