"""
@author: Vitor Augusto Tibério - vitortiberio@usp.br - SEL/EESC/USP
"""

## Importando as bibliotecas ##
from pathlib import Path
import sys
import cv2 as cv
import torch
from src.detector_maos import DetectorMaos, desenhar_maos
from src.preprocessamento import extrair_caracteristicas
from src.classificador import ClassificadorLibras


## Definindo as bases dos arquivos ##
base_dir = Path(__file__).resolve().parent
modelo = base_dir / 'models' / 'hand_landmarker.task'
modelo_mlp = base_dir / 'models' / 'classificador_mlp_v2.pth'
janela = 'LiTibraSin Vision - Reconhecimento de Libras'


## Definindo os parâmetros da webcam ##
indice_camera = 0
largura_camera = 640
altura_camera = 480
num_maos = 2


## Definindo as dimensões da janela de visualização ##
largura_janela = 960
altura_janela = 720


## Definindo os parâmetros de classificação ##
limite_confianca = 0.9


## Inicializando a webcam ##
def abrir_webcam(indice, largura, altura):
    """
    Inicializa a webcam
    """

    # Seleciona o backend de acordo com o sistema operacional
    backends = ([cv.CAP_DSHOW, cv.CAP_ANY] if sys.platform.startswith('win') else [cv.CAP_ANY]) ## meu pc no lab é linux e o meu lá em casa é windows =(, ai tava dando ruim ficar testando em dois pcs diferentes

    for backend in backends:
        camera = cv.VideoCapture(indice,backend)

        if camera.isOpened():
            camera.set(cv.CAP_PROP_FRAME_WIDTH,largura)
            camera.set(cv.CAP_PROP_FRAME_HEIGHT,altura)

            ret, frame = camera.read() ## Testa a aquisição de um frame

            if ret and frame is not None:
                return camera

        camera.release()

    raise RuntimeError('Deu ruim na webcam, verificar se n tá com o índice errado! =)')


## Carregando a rede neural treinada ##
def carregar_classificador():

    if not modelo_mlp.is_file():
        raise FileNotFoundError('Não encontrei os pesos da MLP! =(')

    '''
    No treinamento da rede neural, salvamos os pesos,
    as letras reconhecidas e a melhor época de treinamento.

    Vamos recuperar essas informações pra realizar
    a classificação sem precisar treinar a rede novamente.
    '''

    checkpoint = torch.load(modelo_mlp,map_location='cpu',weights_only=True)

    letras = checkpoint['letras']

    classificador = ClassificadorLibras(len(letras))
    classificador.load_state_dict(checkpoint['pesos'])

    classificador.eval() ## Desativa o Dropout durante a inferência

    print('Rede neural carregada certinho! =)')
    print('Letras reconhecidas:',letras)

    return classificador,letras


## Realizando a classificação das letras ##
## Realizando a classificação das letras ##
def classificar_letra(classificador,caracteristicas,letras):

    ## Convertendo as características para um tensor ##
    entrada = torch.as_tensor(caracteristicas,dtype=torch.float32)
    entrada = entrada.unsqueeze(0)

    ## Realizando a propagação direta pela rede ##
    with torch.inference_mode():

        saida = classificador(entrada)
        probabilidades = torch.softmax(saida,dim=1)

        confianca, indice = torch.max(probabilidades,dim=1)

    confianca = confianca.item()
    indice = indice.item()

    letra = letras[indice]


    ## Verificando a classificação realizada pela rede ##
    '''
    Agora temos uma classe correspondente aos gestos
    desconhecidos.

    Caso a rede identifique essa classe ou a confiança
    seja menor que o limite definido, não vamos
    reconhecer nenhuma letra.
    '''
    if letra == 'DESCONHECIDO' or confianca < limite_confianca:
        return 'Nao reconhecida',confianca

    return letra,confianca


## Função principal ##
def main():

    ## Inicializando as variáveis ##
    cv.setNumThreads(2)
    torch.set_num_threads(2)

    detector = None
    camera = None

    try:

        ## Inicializando os modelos e a webcam ##
        detector = DetectorMaos(modelo,num_maos)

        classificador, letras = carregar_classificador()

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


            ## Extraindo as características das mãos ##
            caracteristicas_maos = extrair_caracteristicas(resultado)


            ## Inicializando as variáveis de classificação ##
            letra = '---'
            confianca = 0.0
            classificado = False


            ## Realizando o reconhecimento das letras ##
            '''
            Por enquanto, nossa rede neural foi treinada
            utilizando somente as letras A até E e com
            amostras da mão direita.

            Vamos realizar a classificação somente quando
            uma mão direita estiver presente na imagem.
            '''

            if quantidade_maos == 1 and len(caracteristicas_maos) == 1:

                if resultado.handedness and resultado.handedness[0]:

                    mao = resultado.handedness[0][0].category_name

                    if mao == 'Right':

                        letra, confianca = classificar_letra(
                            classificador,caracteristicas_maos[0],letras
                        )

                        classificado = True

                    else:
                        letra = 'Utilize a mao direita'


            ## Espelhando a imagem da webcam ##
            visualizacao = cv.flip(frame,1)


            ## Desenhando os pontos de interesse das mãos ##
            desenhar_maos(visualizacao,resultado,numerar=False,espelhar=True)


            ## Definindo as informações que serão exibidas na tela ##
            info = [
                f'Maos: {quantidade_maos}',
                f'Pontos: {quantidade_pontos}',
                f'Letra: {letra}'
            ]

            if classificado:
                info.append(f'Confianca: {confianca:.1%}')


            ## Exibindo as informações na imagem ##
            for i, texto in enumerate(info):

                pos = (10,25 + 30 * i)

                cv.putText(visualizacao,texto,pos,cv.FONT_HERSHEY_SIMPLEX,0.7,(0,0,0),3,cv.LINE_AA)
                cv.putText(visualizacao,texto,pos,cv.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),1,cv.LINE_AA)


            ## Exibindo a imagem da webcam ##
            cv.imshow(janela,visualizacao)


            ## Encerrando a execução do código ##
            if cv.waitKey(1) & 0xFF == 27:
                break

            if cv.getWindowProperty(janela,cv.WND_PROP_VISIBLE) < 1:
                break


    except KeyboardInterrupt:
        print('Execucao interrompida pelo usuario!')


    ## Liberando os recursos utilizados ##
    finally:

        if camera is not None:
            camera.release()

        if detector is not None:
            detector.fechar()

        cv.destroyAllWindows()

        print('LiTibraSin Vision encerrado! =)')


## Executando o programa ##
if __name__ == '__main__':
    main()