"""
@author: Vitor Augusto Tibério - vitortiberio@usp.br - SEL/EESC/USP

Detecção e visualização de mãos utilizando MediaPipe Tasks.
"""

## Importando as bibliotecas ##
from pathlib import Path
from urllib.request import urlopen
import shutil
import time

import cv2 as cv
import mediapipe as mp


## Definindo a URL do modelo pré-treinado ##

# Modelo oficial do MediaPipe Hand Landmarker
url_modelo = (
    'https://storage.googleapis.com/mediapipe-models/'
    'hand_landmarker/hand_landmarker/float16/1/'
    'hand_landmarker.task'
)


## Definindo as conexões dos pontos anatômicos ##

# O modelo possui 21 pontos anatômicos,
# numerados de 0 a 20
conexoes = (

    # Polegar
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),

    # Indicador
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),

    # Médio
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),

    # Anelar
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),

    # Mindinho
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),

    # Fechamento do contorno da palma
    (17, 0)
)


## Obtendo o modelo pré-treinado ##

def obter_modelo(caminho: Path) -> Path:

    """
    Realiza o download do modelo pré-treinado
    somente quando ele não estiver disponível localmente.
    """

    # Verifica se o modelo já existe
    if caminho.is_file() and caminho.stat().st_size > 0:
        return caminho

    # Cria o diretório destinado aos modelos
    caminho.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Define um arquivo temporário para o download
    temporario = caminho.with_suffix('.part')

    print('Baixando o modelo oficial do MediaPipe...')

    try:

        # Abre a conexão com o servidor
        with urlopen(url_modelo, timeout=60) as resposta:

            # Cria o arquivo temporário
            with temporario.open('wb') as arq:

                # Copia os dados do servidor para o arquivo
                shutil.copyfileobj(resposta, arq)

        # Renomeia o arquivo após concluir o download
        temporario.replace(caminho)

    except Exception as erro:

        # Remove possíveis arquivos incompletos
        temporario.unlink(missing_ok=True)

        raise RuntimeError(
            f'Falha ao baixar o modelo. URL: {url_modelo}'
        ) from erro

    print('Modelo salvo em:', caminho)

    return caminho


## Definindo a classe de detecção das mãos ##

class DetectorMaos:

    """
    Classe responsável pelo carregamento do modelo,
    rastreamento das mãos e extração dos landmarks.
    """

    def __init__(
        self,
        caminho_modelo: Path,
        num_maos=1
    ):

        ## Carregando o modelo ##

        # Verifica se o modelo está disponível
        caminho = obter_modelo(caminho_modelo)

        ## Definindo as configurações do MediaPipe ##

        opcoes = mp.tasks.vision.HandLandmarkerOptions(

            # Carrega o modelo diretamente na memória
            # Evita problemas com caminhos acentuados
            base_options=mp.tasks.BaseOptions(
                model_asset_buffer=caminho.read_bytes()
            ),

            # Utiliza o modo de processamento de vídeo
            # Permite aproveitar o rastreamento temporal
            running_mode=mp.tasks.vision.RunningMode.VIDEO,

            # Quantidade máxima de mãos detectadas
            num_hands=num_maos,

            # Confiança mínima para detectar uma mão
            min_hand_detection_confidence=0.5,

            # Confiança mínima da presença da mão
            min_hand_presence_confidence=0.5,

            # Confiança mínima do rastreamento
            min_tracking_confidence=0.5
        )

        # Inicializa o modelo uma única vez
        self.modelo = (
            mp.tasks.vision.HandLandmarker.create_from_options(
                opcoes
            )
        )

        # Inicializa o timestamp utilizado no modo VIDEO
        self.ultimo_timestamp = -1


    ## Realizando a detecção das mãos ##

    def detectar(self, frame):

        """
        Recebe uma imagem no formato BGR e retorna
        os pontos anatômicos e a lateralidade das mãos.
        """

        # Converte a imagem do espaço de cores BGR para RGB
        # OpenCV utiliza BGR, enquanto MediaPipe utiliza RGB
        rgb = cv.cvtColor(
            frame,
            cv.COLOR_BGR2RGB
        )

        # Converte a imagem para o formato do MediaPipe
        imagem = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        # Calcula o timestamp em milissegundos
        # O modo VIDEO exige timestamps crescentes
        timestamp = max(
            time.monotonic_ns() // 1_000_000,
            self.ultimo_timestamp + 1
        )

        # Atualiza o último timestamp
        self.ultimo_timestamp = timestamp

        # Realiza a inferência e retorna os resultados
        resultado = self.modelo.detect_for_video(
            imagem,
            timestamp
        )

        return resultado


    ## Liberando os recursos do modelo ##

    def fechar(self):

        # Encerra a execução do modelo MediaPipe
        self.modelo.close()


## Desenhando os pontos anatômicos das mãos ##

def desenhar_maos(
    frame,
    resultado,
    numerar=False,
    espelhar=False
):

    """
    Desenha os pontos anatômicos, as conexões entre
    os dedos e a lateralidade das mãos detectadas.

    Caso a imagem de visualização esteja espelhada,
    corrige as coordenadas horizontais dos landmarks.
    """

    # Obtém as dimensões da imagem
    h, w = frame.shape[:2]


    ## Percorrendo as mãos detectadas ##

    for i, mao in enumerate(resultado.hand_landmarks):

        # Lista destinada às coordenadas em pixels
        pontos = []


        ## Convertendo os landmarks em coordenadas de pixels ##

        for p in mao:

            # As coordenadas retornadas pelo MediaPipe
            # são normalizadas em relação à imagem
            x = int(p.x * w)
            y = int(p.y * h)

            # Corrige as coordenadas horizontais quando
            # a imagem de visualização estiver espelhada
            if espelhar:
                x = w - 1 - x

            # Armazena as coordenadas do ponto
            pontos.append((x, y))


        ## Desenhando as conexões entre os pontos ##

        for a, b in conexoes:

            cv.line(
                frame,
                pontos[a],
                pontos[b],
                (255, 180, 0),
                2,
                cv.LINE_AA
            )


        ## Desenhando os pontos anatômicos ##

        for j, ponto in enumerate(pontos):

            # Desenha um círculo verde em cada ponto
            cv.circle(
                frame,
                ponto,
                4,
                (0, 255, 0),
                -1,
                cv.LINE_AA
            )

            # Exibe o índice do ponto, caso habilitado
            if numerar:

                cv.putText(
                    frame,
                    str(j),
                    (
                        ponto[0] + 5,
                        ponto[1] - 5
                    ),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1,
                    cv.LINE_AA
                )


        ## Identificando a lateralidade da mão ##

        if (
            i < len(resultado.handedness)
            and resultado.handedness[i]
        ):

            # Obtém a categoria de maior confiança
            categoria = resultado.handedness[i][0]

            # Traduz a lateralidade para português
            lado = {
                'Left': 'Esquerda',
                'Right': 'Direita'
            }.get(
                categoria.category_name,
                categoria.category_name
            )

            # Define a posição horizontal do texto
            x = max(
                5,
                min(p[0] for p in pontos)
            )

            # Define a posição vertical do texto
            y = max(
                20,
                min(p[1] for p in pontos) - 12
            )

            # Exibe a lateralidade e sua confiança
            cv.putText(
                frame,
                f'{lado} {categoria.score:.2f}',
                (x, y),
                cv.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv.LINE_AA
            )

    # Retorna a imagem com os elementos gráficos
    return frame