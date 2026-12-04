"""LibrasVision — Etapa 1: detecção de mãos em tempo real."""

import argparse
from pathlib import Path
import sys
import time

import cv2 as cv
from src.detector_maos import DetectorMaos, desenhar_maos

BASE_DIR = Path(__file__).resolve().parent
MODELO = BASE_DIR / 'models' / 'hand_landmarker.task'
JANELA = 'LibrasVision - Detector de maos'


def abrir_webcam(indice, largura, altura):
    """Tenta DirectShow no Windows e depois o backend padrão."""
    backends = [cv.CAP_DSHOW, cv.CAP_ANY] if sys.platform.startswith('win') else [cv.CAP_ANY]
    for backend in backends:
        camera = cv.VideoCapture(indice, backend)
        if camera.isOpened():
            # A câmera pode negociar valores diferentes dos solicitados.
            camera.set(cv.CAP_PROP_FRAME_WIDTH, largura)
            camera.set(cv.CAP_PROP_FRAME_HEIGHT, altura)
            ret, frame = camera.read()
            if ret and frame is not None:
                return camera
        camera.release()
    raise RuntimeError('Webcam indisponivel. Feche outros aplicativos ou teste --camera 1.')


def main():
    # Argumentos permitem testar configurações sem editar o código.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0, help='Indice da webcam')
    parser.add_argument('--maos', type=int, choices=(1, 2), default=1)
    parser.add_argument('--largura', type=int, default=640)
    parser.add_argument('--altura', type=int, default=480)
    args = parser.parse_args()
    if args.largura <= 0 or args.altura <= 0:
        parser.error('A resolucao deve ser positiva.')

    # Limita apenas as threads internas do OpenCV, não as do MediaPipe.
    cv.setNumThreads(2)
    detector = None
    camera = None
    numerar = False
    espelhar = True
    detectar = True
    fps = 0.0
    falhas = 0
    anterior = time.perf_counter()

    try:
        detector = DetectorMaos(MODELO, args.maos)
        camera = abrir_webcam(args.camera, args.largura, args.altura)
        cv.namedWindow(JANELA, cv.WINDOW_NORMAL)
        print('Q/ESC: sair | N: numerar | M: espelhar | D: ligar/desligar deteccao')

        while True:
            ret, frame = camera.read()
            if not ret or frame is None:
                falhas += 1
                if falhas >= 20:
                    raise RuntimeError('Falha repetida na captura da webcam.')
                if cv.waitKey(1) & 0xFF in (27, ord('q')):
                    break
                time.sleep(0.02)
                continue
            falhas = 0

            # Espelha antes de detectar, mantendo imagem e pontos alinhados.
            if espelhar:
                frame = cv.flip(frame, 1)

            quantidade = 0
            latencia = 0.0
            if detectar:
                inicio = time.perf_counter()
                resultado = detector.detectar(frame)
                latencia = (time.perf_counter() - inicio) * 1000
                quantidade = len(resultado.hand_landmarks)
                desenhar_maos(frame, resultado, numerar)

            # FPS suavizados do pipeline completo (captura + inferência + interface).
            agora = time.perf_counter()
            instantaneo = 1 / max(agora - anterior, 1e-6)
            fps = instantaneo if fps == 0 else 0.9 * fps + 0.1 * instantaneo
            anterior = agora

            # Painel de diagnóstico: não representa probabilidade de uma letra.
            info = [f'FPS: {fps:.1f}',
                    f'Inferencia: {latencia:.1f} ms' if detectar else 'Deteccao desligada',
                    f'Maos: {quantidade} | Pontos: {quantidade * 21}' if detectar else 'Modo teste da webcam']
            for i, texto in enumerate(info):
                pos = (10, 25 + 23 * i)
                cv.putText(frame, texto, pos, cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv.LINE_AA)
                cv.putText(frame, texto, pos, cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv.LINE_AA)
            cv.imshow(JANELA, frame)
            tecla = cv.waitKey(1) & 0xFF
            if tecla in (27, ord('q'), ord('Q')):
                break
            if tecla in (ord('n'), ord('N')):
                numerar = not numerar
            if tecla in (ord('m'), ord('M')):
                espelhar = not espelhar
            if tecla in (ord('d'), ord('D')):
                detectar = not detectar
                fps = 0.0
            if cv.getWindowProperty(JANELA, cv.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        print('Execucao interrompida.')
    finally:
        if camera is not None:
            camera.release()
        if detector is not None:
            detector.fechar()
        cv.destroyAllWindows()


if __name__ == '__main__':
    main()
