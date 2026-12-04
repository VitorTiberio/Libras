# LibrasVision — Etapa 1

Protótipo de detecção de mãos com MediaPipe Tasks e OpenCV. Ainda não classifica letras ou sinais de Libras. Não exige ROI manual, GPU, Caffe ou dataset próprio.

## Windows / VSCode

Requer Python 3.11 de 64 bits. Abra esta pasta como workspace no VSCode. No PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python main.py
```

Alternativamente, execute `powershell -ExecutionPolicy Bypass -File .\setup.ps1` para criar e instalar o ambiente sem ativá-lo. Depois, execute `.\.venv\Scripts\python.exe main.py`. O bypass vale apenas para o processo chamado.

Na primeira execução, o modelo oficial é baixado em `models/hand_landmarker.task` (necessita internet). Os frames da webcam são processados localmente. Se a política de rede impedir o download, obtenha o arquivo em https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task e salve-o em `models/`.

## Uso

- Q ou Esc: sair; N: numerar pontos; M: espelhar; D: alternar detecção e testar apenas webcam.
- `python main.py --maos 2`: detectar até duas mãos.
- `python main.py --camera 1`: selecionar outra câmera.
- `python main.py --largura 320 --altura 240`: solicitar resolução menor.

Se o VSCode selecionar outro Python, use Ctrl+Shift+P → Python: Select Interpreter → `.venv/Scripts/python.exe`.

A pasta `.venv` é gerada localmente, não é portátil e não deve ser versionada. O pacote utiliza `opencv-contrib-python` como única distribuição OpenCV para evitar colisão com `opencv-python`. O modo VIDEO utiliza rastreamento e inferência síncrona; os FPS medem o pipeline completo, não são garantidos. A lateralidade deve ser conferida conforme o espelhamento.

Referência: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python
