"""Detecção e visualização de mãos utilizando MediaPipe Tasks."""

from pathlib import Path
from urllib.request import urlopen
import shutil
import time

import cv2 as cv
import mediapipe as mp

# Modelo oficial pré-treinado, versão 1 (não é um classificador de Libras).
URL_MODELO = (
    'https://storage.googleapis.com/mediapipe-models/'
    'hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
)

# Conexões dos 21 pontos: dedos e contorno da palma.
CONEXOES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (17, 0),
)


def obter_modelo(caminho: Path) -> Path:
    """Baixa o modelo somente se ainda não existir na pasta models."""
    if caminho.is_file() and caminho.stat().st_size > 0:
        return caminho

    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_suffix('.part')
    print('Baixando o modelo oficial do MediaPipe...')
    try:
        # Arquivo temporário evita deixar um modelo incompleto após falha.
        with urlopen(URL_MODELO, timeout=60) as resposta, temporario.open('wb') as arq:
            shutil.copyfileobj(resposta, arq)
        temporario.replace(caminho)
    except Exception as erro:
        temporario.unlink(missing_ok=True)
        raise RuntimeError(f'Falha ao baixar o modelo. URL: {URL_MODELO}') from erro
    print('Modelo salvo em:', caminho)
    return caminho


class DetectorMaos:
    """Encapsula o modelo, o rastreamento e a extração dos landmarks."""

    def __init__(self, caminho_modelo: Path, num_maos=1):
        caminho = obter_modelo(caminho_modelo)
        # Carrega os bytes pelo Python: evita problemas de caminhos Unicode.
        opcoes = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=caminho.read_bytes()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=num_maos,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        # O modelo é criado uma única vez, antes do loop de vídeo.
        self.modelo = mp.tasks.vision.HandLandmarker.create_from_options(opcoes)
        self.ultimo_timestamp = -1

    def detectar(self, frame):
        """Recebe um frame BGR e devolve os landmarks e a lateralidade."""
        # OpenCV trabalha em BGR; MediaPipe espera RGB.
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # Modo VIDEO exige timestamps estritamente crescentes em milissegundos.
        timestamp = max(time.monotonic_ns() // 1_000_000, self.ultimo_timestamp + 1)
        self.ultimo_timestamp = timestamp
        return self.modelo.detect_for_video(imagem, timestamp)

    def fechar(self):
        """Libera os recursos internos da rede neural."""
        self.modelo.close()


def desenhar_maos(frame, resultado, numerar=False):
    """Desenha os landmarks no mesmo frame em que foram detectados."""
    h, w = frame.shape[:2]
    for i, mao in enumerate(resultado.hand_landmarks):
        # Coordenadas normalizadas -> coordenadas em pixels.
        pontos = [(int(p.x * w), int(p.y * h)) for p in mao]
        for a, b in CONEXOES:
            cv.line(frame, pontos[a], pontos[b], (255, 180, 0), 2, cv.LINE_AA)
        for j, ponto in enumerate(pontos):
            cv.circle(frame, ponto, 4, (0, 255, 0), -1, cv.LINE_AA)
            if numerar:
                cv.putText(frame, str(j), (ponto[0] + 5, ponto[1] - 5),
                           cv.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv.LINE_AA)
        # A lateralidade é informada pelo modelo, não pelo classificador de Libras.
        if i < len(resultado.handedness) and resultado.handedness[i]:
            categoria = resultado.handedness[i][0]
            lado = {'Left': 'Esquerda', 'Right': 'Direita'}.get(categoria.category_name, categoria.category_name)
            x = max(5, min(p[0] for p in pontos))
            y = max(20, min(p[1] for p in pontos) - 12)
            cv.putText(frame, f'{lado} {categoria.score:.2f}', (x, y),
                       cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv.LINE_AA)
    return frame
