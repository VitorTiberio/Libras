"""
@author: Vitor Augusto Tibério - vitortiberio@usp.br - SEL/EESC/USP
"""

## Importando as bibliotecas ##
from pathlib import Path
import csv
import time
import cv2 as cv
from src.detector_maos import DetectorMaos, desenhar_maos
from src.preprocessamento import extrair_caracteristicas
from main import abrir_webcam


## Definindo as bases dos arquivos ##
base_dir = Path(__file__).resolve().parent
modelo = base_dir / 'models' / 'hand_landmarker.task'
pasta_dataset = base_dir / 'datasets'
arquivo_dataset = pasta_dataset / 'landmarks.csv'
janela = 'LiTibraSin Vision - Coleta do dataset'


## Definindo os parâmetros da webcam ##
indice_camera = 0
largura_camera = 640
altura_camera = 480
num_maos = 2


## Definindo as dimensões da janela de visualização ##
largura_janela = 960
altura_janela = 720


## Definindo os parâmetros de aquisição ##
letras = ['A','B','C','D','E', 'DESCONHECIDO']
num_amostras = 200
intervalo = 0.2 ## Intervalo entre duas aquisições consecutivas (em segundos)


## Criando o cabeçalho do arquivo CSV ##
def criar_cabecalho():

    cabecalho = ['letra','participante','sessao','mao']

    '''
    Cada mão possui 21 pontos de interesse e cada ponto
    possui três coordenadas (x,y,z).

    Vamos criar uma coluna pra cada coordenada dos pontos,
    totalizando 63 características.
    '''
    for i in range(21):
        cabecalho.extend([f'x{i}',f'y{i}',f'z{i}'])

    return cabecalho


## Função principal ##
def main():

    ## Definindo as informações da aquisição ##
    print('\nLiTibraSin Vision - Coleta do dataset')
    print('Letras disponíveis:',letras)

    letra = input('Digite a letra que deseja coletar: ').strip().upper()
    participante = input('Identificação do participante (ex: P01): ').strip()
    sessao = input('Identificação da sessão (ex: S01): ').strip()

    if letra not in letras:
        print('Essa letra ainda não está disponível pra aquisição! =(')
        return

    if not participante or not sessao:
        print('Precisamos identificar o participante e a sessão!')
        return


    ## Criando a pasta do dataset ##
    pasta_dataset.mkdir(parents=True,exist_ok=True)


    ## Inicializando as variáveis ##
    cv.setNumThreads(2)

    detector = None
    camera = None

    coletar = False
    amostras = 0
    ultima_aquisicao = 0.0


    try:

        ## Inicializando o modelo e a webcam ##
        detector = DetectorMaos(modelo,num_maos)
        camera = abrir_webcam(indice_camera,largura_camera,altura_camera)

        ## Criando a janela de visualização ##
        cv.namedWindow(janela,cv.WINDOW_NORMAL)
        cv.resizeWindow(janela,largura_janela,altura_janela)


        ## Abrindo o arquivo CSV ##
        '''
        Estamos utilizando o modo a+ pra não perder as amostras
        que já foram adquiridas anteriormente.

        Assim, podemos executar o código várias vezes pra coletar
        diferentes letras sem sobrescrever nosso dataset.
        '''
        with open(arquivo_dataset,'a+',newline='',encoding='utf-8') as arquivo:

            ## Verificando o cabeçalho do dataset ##
            cabecalho = criar_cabecalho()

            arquivo.seek(0)
            leitor = csv.reader(arquivo)
            cabecalho_existente = next(leitor,None)

            if cabecalho_existente is not None and cabecalho_existente != cabecalho:
                raise RuntimeError('O cabeçalho do dataset está diferente do esperado!')

            arquivo.seek(0,2)
            escritor = csv.writer(arquivo)

            # Escreve o cabeçalho somente se o arquivo estiver vazio
            if cabecalho_existente is None:
                escritor.writerow(cabecalho)
                arquivo.flush()


            print('\nTudo certo pra iniciar a aquisição! =)')
            print('Pressione ESPAÇO para iniciar ou pausar.')
            print('Pressione ESC para encerrar.')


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


                ## Realizando a aquisição das características ##
                agora = time.monotonic()

                '''
                Por enquanto, vamos trabalhar somente com letras
                que utilizam uma mão.

                Por isso, caso sejam detectadas duas mãos, não
                vamos salvar nenhuma característica no dataset.
                '''
                if coletar and quantidade_maos == 1 and len(caracteristicas_maos) == 1:

                    # Verifica se já passou o intervalo entre as aquisições
                    if agora - ultima_aquisicao >= intervalo:

                        caracteristicas = caracteristicas_maos[0]

                        ## Verificando a lateralidade da mão ##
                        if resultado.handedness and resultado.handedness[0]:
                            mao = resultado.handedness[0][0].category_name
                        else:
                            mao = 'Desconhecida'


                        ## Armazenando as características no CSV ##
                        linha = [letra,participante,sessao,mao]
                        linha.extend(caracteristicas.tolist())

                        escritor.writerow(linha)
                        arquivo.flush() ## Garante que os dados sejam enviados ao arquivo

                        amostras += 1
                        ultima_aquisicao = agora

                        print(f'Letra {letra}: {amostras}/{num_amostras}')


                        ## Verificando a quantidade de amostras adquiridas ##
                        if amostras >= num_amostras:

                            coletar = False

                            print('\nAquisição finalizada! =)')
                            print(f'Foram adquiridas {amostras} amostras da letra {letra}.')


                ## Espelhando a imagem da webcam ##
                visualizacao = cv.flip(frame,1)


                ## Desenhando os pontos de interesse das mãos ##
                desenhar_maos(visualizacao,resultado,numerar=False,espelhar=True)


                ## Definindo o estado da aquisição ##
                if amostras >= num_amostras:
                    estado = 'Aquisicao finalizada'
                elif coletar and quantidade_maos != 1:
                    estado = 'Posicione apenas uma mao'
                elif coletar and len(caracteristicas_maos) != 1:
                    estado = 'Aguardando pontos validos'
                elif coletar:
                    estado = 'Coletando amostras...'
                else:
                    estado = 'ESPACO para coletar/pausar'


                ## Definindo as informações que serão exibidas na tela ##
                info = [
                    f'Letra: {letra}',
                    f'Amostras: {amostras}/{num_amostras}',
                    f'Maos: {quantidade_maos} | Pontos: {quantidade_pontos}',
                    estado
                ]

                for i, texto in enumerate(info):
                    pos = (10,25 + 25 * i)
                    cv.putText(visualizacao,texto,pos,cv.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),3,cv.LINE_AA)
                    cv.putText(visualizacao,texto,pos,cv.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1,cv.LINE_AA)


                ## Exibindo a imagem da webcam ##
                cv.imshow(janela,visualizacao)
                ## Verificando se alguma tecla foi pressionada ##
                tecla = cv.waitKey(1) & 0xFF
                if tecla == 27: ## Pressionando ESC
                    break

                if tecla == ord(' ') and amostras < num_amostras:
                    coletar = not coletar ## Inicia ou pausa a aquisição das amostras

                if cv.getWindowProperty(janela,cv.WND_PROP_VISIBLE) < 1:
                    break


    except KeyboardInterrupt:
        print('Aquisição interrompida pelo usuário!')

    ## Liberando os recursos utilizados ##
    finally:
        if camera is not None:
            camera.release()

        if detector is not None:
            detector.fechar()
        cv.destroyAllWindows()
        print(f'\nTotal de amostras adquiridas: {amostras}')
        print('Dataset salvo em:',arquivo_dataset)
        print('LiTibraSin Vision encerrado! =)')


## Executando o programa ##
if __name__ == '__main__':
    main()