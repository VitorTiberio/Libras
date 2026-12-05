"""
@author: Vitor Augusto Tibério - vitortiberio@usp.br - SEL/EESC/USP
"""

## Importando as bibliotecas ##
from pathlib import Path
import sys
import cv2 as cv
from src.detector_maos import DetectorMaos, desenhar_maos
from src.preprocessamento import extrair_caracteristicas


## Definindo as bases dos arquivos ##
base_dir = Path(__file__).resolve().parent
modelo = base_dir / 'models' / 'hand_landmarker.task'
janela = 'LiTibraSin Vision - Detector de maos'


## Definindo os parâmetros da webcam ##
indice_camera = 0
largura_camera = 640
altura_camera = 480
num_maos = 2


## Definindo as dimensões da janela de visualização ##
largura_janela = 960
altura_janela = 720


## Inicializando a webcam ##
def abrir_webcam(indice, largura, altura):
    """
    Inicializa a webcam
    """

    # Seleciona o backend de acordo com o sistema operacional
    backends = ([cv.CAP_DSHOW, cv.CAP_ANY] if sys.platform.startswith('win') else [cv.CAP_ANY]) ## meu pc no lab é linux e o meu lá em casa é windows =(, ai tava dando ruim ficar testando em dois pcs diferentes

    # Percorre os backends disponíveis
    for backend in backends:
        camera = cv.VideoCapture(indice,backend)

        if camera.isOpened():
            camera.set(cv.CAP_PROP_FRAME_WIDTH,largura) ## Define a resolução de captura da webcam
            camera.set(cv.CAP_PROP_FRAME_HEIGHT,altura)

            ret, frame = camera.read() ## Testa a aquisição de um frame

            if ret and frame is not None:
                return camera

        camera.release() # Libera a câmera caso a inicialização falhe

    raise RuntimeError('Deu ruim na webcam, verificar se n tá com o índice errado! =)')


## Função principal ##
def main():

    ## Inicializando as variáveis ##
    cv.setNumThreads(2) ## Limita a quantidade de threads internas do OpenCV

    detector = None
    camera = None

    try:

        ## Inicializando o modelo e a webcam ##
        detector = DetectorMaos(modelo,num_maos) ## Carrega o modelo pré-treinado do MediaPipe
        camera = abrir_webcam(indice_camera,largura_camera,altura_camera)


        ## Criando a janela de visualização ##
        cv.namedWindow(janela,cv.WINDOW_NORMAL)
        cv.resizeWindow(janela,largura_janela,altura_janela)

        print('LiTibraSin Vision iniciado! =)')


        ## Loop principal de processamento ##
        while True:

            ret, frame = camera.read() ## Captura os frames da webcam

            if not ret or frame is None:
                print('Deu ruim na aquisição do frame! =(')
                break


            ## Realizando a detecção das mãos ##
            resultado = detector.detectar(frame)

            quantidade_maos = len(resultado.hand_landmarks)
            quantidade_pontos = sum(len(mao) for mao in resultado.hand_landmarks)

            '''
            Cada mão possui 21 pontos de interesse, numerados de 0 a 20.
            Caso sejam detectadas duas mãos, teremos 42 pontos.
            '''


            ## Extraindo as características das mãos ##
            caracteristicas_maos = extrair_caracteristicas(resultado)

            '''
            Antes de utilizar os pontos de interesse na entrada da rede neural, precisamos diminuir a influência da posição e do tamanho da mão nas coordenadas obtidas pelo MediaPipe.

            Pra isso, estamos centralizando os pontos em relação ao punho e normalizando eles pela maior distância euclidiana.

            Cada mão será representada por um vetor de 63 elementos, correspondente às coordenadas x, y e z dos 21 pontos.
            '''


            ## Espelhando a imagem da webcam ##
            '''
            O espelhamento é feito depois da inferência, pq antes tava dando ruim na identificação da mão direita e esquerda.
            Também é importante fazer isso depois da extração da características pra manter a mesma representação dos pontos.
            '''
            visualizacao = cv.flip(frame,1)


            ## Desenhando os pontos de interesse das mãos ##
            desenhar_maos(visualizacao,resultado,numerar=False,espelhar=True)


            ## Definindo as informações que serão exibidas na tela ##
            info = [
                f'Maos: {quantidade_maos}',
                f'Pontos: {quantidade_pontos}'
            ]

            for i, texto in enumerate(info):
                pos = (10,25 + 25 * i) ## Posição dos textos na imagem

                # Contorno preto para facilitar a leitura em fundos claros
                cv.putText(visualizacao,texto,pos,cv.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),3,cv.LINE_AA)
                cv.putText(visualizacao,texto,pos,cv.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1,cv.LINE_AA)


            ## Exibindo a imagem da webcam ##
            cv.imshow(janela,visualizacao)


            ## Encerrando a execução do código ##
            if cv.waitKey(1) & 0xFF == 27: ## Pressionando ESC
                break

            if cv.getWindowProperty(janela,cv.WND_PROP_VISIBLE) < 1: ## Fechando a janela
                break


    except KeyboardInterrupt:
        print('Execucao interrompida pelo usuario!')


    ## Liberando os recursos utilizados ##
    finally:

        if camera is not None:
            camera.release() ## Libera a webcam

        if detector is not None:
            detector.fechar() ## Libera os recursos utilizados pelo MediaPipe

        cv.destroyAllWindows()

        print('LiTibraSin Vision encerrado! =)')


## Executando o programa ##
if __name__ == '__main__':
    main()