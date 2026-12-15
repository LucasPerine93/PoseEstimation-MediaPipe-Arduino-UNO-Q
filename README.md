# MediaPipe Pose Estimation (NCNN) na Arduino UNO Q

Implementação do rastreamento de pose corporal completa (**33 pontos / BlazePose**) rodando em CPU na **Arduino UNO Q** (Qualcomm Dragonwing QRB2210 — Quad-core Arm Cortex-A53 @ 2.0 GHz) usando **NCNN** e **OpenCV**, sem dependência do módulo `cv2.dnn`.

## Por que usar NCNN na Arduino UNO Q?

No ambiente do Arduino App Lab (Python 3.13), o pacote `opencv-python-headless` instalado na placa vem compilado **sem o módulo `cv2.dnn`**, o que impede rodar diretamente os scripts originais do OpenCV Zoo em ONNX. A solução foi converter os modelos oficiais do OpenCV Zoo para **NCNN** e adaptar as classes `MPPersonDet` e `MPPose` para executar a inferência nativamente em 4 threads na CPU ARM, com pós-processamento puro em NumPy.

## Arquitetura do Pipeline

O rastreamento funciona em **dois estágios encadeados** a cada frame capturado pela câmera:

| Estágio | Classe / Modelo | Entrada | Saída Principal |
| :--- | :--- | :--- | :--- |
| **1. Detecção de Pessoa** | `MPPersonDet` (`person_detection_mediapipe_2023mar`) | `224×224` RGB (`[-1, 1]`, NCHW) | Caixa delimitadora (`bbox`), 4 pontos de alinhamento (`mid_hip`, `full_body` e 2 de tronco) e `score` |
| **2. Estimativa de Pose** | `MPPose` (`pose_estimation_mediapipe_2023mar`) | `256×256` RGB (`[0, 1]`, NHWC) | 33 pontos corporais (`x, y, z, visibility, presence`), coordenadas 3D (`world`) e confiança (`conf`) |

## Passo a Passo: Como Gerar os Modelos NCNN

Para recriar os arquivos `.ncnn.param` e `.ncnn.bin` a partir do zero:

### 1. Baixar os modelos ONNX originais

Baixe os modelos oficiais do OpenCV Zoo no Hugging Face:

- `person_detection_mediapipe_2023mar.onnx` (Detector de Pessoas)
- `pose_estimation_mediapipe_2023mar.onnx` (Estimador de Pose — BlazePose)

### 2. Converter ONNX para NCNN com PNNX

Em um computador com o `pnnx` instalado, execute a conversão informando o formato exato de entrada de cada rede:

```bash
# Detector de pessoas (formato NCHW)
pnnx person_detection_mediapipe_2023mar.onnx inputshape=[1,3,224,224]

# Estimador de pose (formato NHWC)
pnnx pose_estimation_mediapipe_2023mar.onnx inputshape=[1,256,256,3]
```

Esse comando gera os pares `.ncnn.param` (arquitetura do grafo) e `.ncnn.bin` (pesos) para cada modelo.

### 3. Correções Obrigatórias nos Arquivos `.ncnn.param`

O conversor PNNX deixa algumas camadas incompatíveis com o runtime do NCNN nesses dois modelos. Sem as correções abaixo, o detector gera caixas falsas na imagem ou falha ao carregar.

#### A) `person_detection_mediapipe_2023mar.ncnn.param`

**O problema:** O modelo ONNX usa 3 camadas `DepthToSpace` no modo padrão **DCR** (*Depth-Column-Row*), mas o PNNX só converte automaticamente o modo **CRD**. Além disso, as 3 camadas `Pad` logo após cada `DepthToSpace` ficam sem parâmetros convertidos. Se o padding for configurado errado (por exemplo, apenas embaixo e à direita), a convolução seguinte com `stride=2` fica deslocada em 1 sub-pixel e a rede passa a detectar falsos positivos em paredes e móveis.

**A correção:** Inspecionando o grafo ONNX original (`const_fold_opt__876 = [0, 0, 1, 1, 0, 0, 1, 1]`), confirmamos que cada `Pad` adiciona **1 pixel em todos os 4 lados** (`top=1, bottom=1, left=1, right=1`), e no NCNN o equivalente ao `DepthToSpace` modo DCR é `PixelShuffle` com `0=2` (`upscale_factor=2`) e `1=1` (`mode=DCR`).

Nos 3 blocos (`DepthToSpace_88`/`Pad_89`, `DepthToSpace_113`/`Pad_114` e `DepthToSpace_138`/`Pad_139`), substitua:

```text
# ANTES (gerado pelo PNNX)
DepthToSpace             DepthToSpace_88          1 1 79 81
Pad                      Pad_89                   1 1 81 82

# DEPOIS (corrigido para NCNN)
PixelShuffle             DepthToSpace_88          1 1 79 81 0=2 1=1
Padding                  Pad_89                   1 1 81 82 0=1 1=1 2=1 3=1 4=0 5=0.0
```

Repita exatamente a mesma substituição para `DepthToSpace_113`/`Pad_114` e `DepthToSpace_138`/`Pad_139` (mantendo os números de entrada e saída de cada linha).

#### B) `pose_estimation_mediapipe_2023mar.ncnn.param`

**O problema:** Na entrada do modelo de pose, o PNNX coloca a camada `Pad_0` **antes** do `Permute` (`permute_64`). Como a entrada chega em NHWC e o `Padding` do NCNN opera em CHW, essa ordem quebra o alinhamento da primeira convolução.

**A correção:** Inverta a ordem das duas camadas logo abaixo de `Input in0` e configure o `Padding` com `bottom=1, right=1`:

```text
# ANTES (gerado pelo PNNX)
Input                    in0                      0 1 in0
Pad                      Pad_0                    1 1 in0 1
Permute                  permute_64               1 1 1 2 0=4

# DEPOIS (corrigido para NCNN)
Input                    in0                      0 1 in0
Permute                  permute_64               1 1 in0 1 0=4
Padding                  Pad_0                    1 1 1 2 0=0 1=1 2=0 3=1 4=0 5=0.0
```

## O que Adaptamos na API (`mp_persondet.py` e `mp_pose.py`)

### 1. Troca de `cv2.dnn` por `ncnn.Net`
- Ambas as classes inicializam `ncnn.Net()` com `self.model.opt.num_threads = 4`, aproveitando os 4 núcleos Cortex-A53 da UNO Q.
- O construtor aceita o caminho terminado em `.param`, `.onnx` ou apenas o prefixo, resolvendo automaticamente os pares `.ncnn.param` e `.ncnn.bin`.

### 2. NMS em NumPy e Pós-processamento Seguro (`mp_persondet.py`)
- Substituímos `cv.dnn.NMSBoxes` pelo método `_nms_numpy` em NumPy puro.
- Corrigimos a divisão de IoU usando `np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)` para eliminar `RuntimeWarning: invalid value encountered in divide`.
- Aplicamos `np.clip(score, -100, 100)` antes da função sigmoide para evitar *overflow*.
- Ajustamos a formatação de saída para o formato exato do detector de pessoas: **4 landmarks** (8 valores) + **bbox** (4 valores) + **score** (1 valor) = **13 floats por pessoa**.

### 3. Por que Desabilitamos a Rotação Inversa da Máscara (e Mantivemos a Rotação dos Pontos)
É importante diferenciar os dois usos de rotação dentro do `MPPose`:

- **Rotação do corpo e dos landmarks (MANTIDA ATIVA):** Antes da inferência, o `_preprocess` usa os pontos `mid_hip` e `full_body` para girar o recorte da pessoa até deixá-la na vertical (`cv.warpAffine`). Depois da inferência, o `_postprocess` aplica a rotação inversa apenas nas 39 coordenadas `(x, y)`. Isso é leve e essencial para o BlazePose acertar os pontos mesmo quando a pessoa está inclinada.
- **Máscara de segmentação e sua rotação inversa (`out2` / `invert_rotation_mask`) + Heatmap (`out3`) (DESABILITADAS):** O modelo BlazePose também gera uma máscara de segmentação `256×256` (`out2`) e um heatmap `64×64×39` (`out3`). No código original, a máscara precisava passar por `warpAffine` e `resize` para voltar ao tamanho do frame inteiro — uma operação pesada para a CPU da UNO Q.
- **Ganho de performance no NCNN:** O NCNN utiliza *lazy evaluation* (avaliação preguiçosa). Como no `infer()` chamamos `ex.extract()` apenas para `out0` (landmarks), `out1` (confiança) e `out4` (world landmarks), o motor **nem sequer executa os ramos da rede que calculam `out2` e `out3`**, gerando um ganho direto de FPS sem perder precisão nos 33 pontos.

### 4. Proteção contra Crash nas Bordas da Câmera (`mp_pose.py`)
Quando a pessoa se aproxima muito das extremidades do frame, o cálculo de borda (`person_bbox[0] - full_bbox[0]`) pode produzir valores negativos e derrubar a thread com `cv2.error: (-215:Assertion failed) top >= 0` no `cv.copyMakeBorder`.

Adicionamos duas proteções no `_preprocess`:
1. Descarte seguro caso o recorte fique vazio ou a distância seja inválida (`if image.size == 0 or full_dist < 1: return None`).
2. Garantia de bordas não negativas antes do padding: `top, bottom, left, right = max(0, int(top)), max(0, int(bottom)), max(0, int(left)), max(0, int(right))`.

## Estrutura de Pastas do Projeto

```text
├── app.yaml
├── assets/
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   ├── icones.svg
│   └── libs/
│       ├── arduino.js
│       └── socket.io.min.js
└── python/
    ├── main.py
    ├── requirements.txt
    ├── libs/
    │   ├── mp_persondet.py
    │   └── mp_pose.py
    ├── modelos/
    │   ├── person_detection_mediapipe_2023mar.ncnn.param
    │   ├── person_detection_mediapipe_2023mar.ncnn.bin
    │   ├── pose_estimation_mediapipe_2023mar.ncnn.param
    │   └── pose_estimation_mediapipe_2023mar.ncnn.bin
    ├── sistema/
    │   └── telemetria.py
    ├── visao/
    │   ├── camera.py
    │   └── detector.py
    └── web/
        └── servidor.py
```

## Como Usar a API

### Entendendo o Retorno do `MPPose.infer(frame, person)`

Quando uma pose válida é detectada (`conf >= confThreshold`), `pose_detector.infer(frame, person)` retorna uma lista com **6 elementos**:

```python
bbox, landmarks, landmarks_world, mask, heatmap, conf = pose
```

- **`bbox`**: caixa `[[x1, y1], [x2, y2]]` calculada a partir dos pontos do corpo.
- **`landmarks`**: matriz `(39, 5)`. Os **33 primeiros índices (`landmarks[:33]`)** são os pontos anatômicos do corpo; os 6 últimos (`33:39`) são pontos auxiliares internos usados pelo modelo. Cada linha contém:

| Índice | Campo | Significado |
| :---: | :--- | :--- |
| `0` | `x` | Coordenada horizontal em pixels no frame original |
| `1` | `y` | Coordenada vertical em pixels no frame original |
| `2` | `z` | Profundidade relativa ao centro do quadril |
| `3` | `visibility` | Probabilidade (`0.0` a `1.0`) de o ponto estar visível e sem oclusão |
| `4` | `presence` | Probabilidade (`0.0` a `1.0`) de o ponto existir dentro do quadro |

- **`landmarks_world`**: matriz `(39, 3)` com coordenadas métricas 3D (em metros, centradas no quadril).
- **`mask`** e **`heatmap`**: retornam `None` (desativados para maximizar o FPS).
- **`conf`**: confiança geral da pose (`0.0` a `1.0`).

### Exemplo Completo de Detecção e Desenho do Esqueleto

```python
import os
import cv2
from libs.mp_persondet import MPPersonDet
from libs.mp_pose import MPPose

# Conexões oficiais dos 33 pontos do BlazePose
CONEXOES_CORPO = [
    # Rosto
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # Tronco
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Braço esquerdo
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    # Braço direito
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    # Perna esquerda
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    # Perna direita
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
person_detector = MPPersonDet(
    modelPath=os.path.join(base_dir, "modelos", "person_detection_mediapipe_2023mar.ncnn.param"),
    nmsThreshold=0.3,
    scoreThreshold=0.6,
    topK=500,
)
pose_detector = MPPose(
    modelPath=os.path.join(base_dir, "modelos", "pose_estimation_mediapipe_2023mar.ncnn.param"),
    confThreshold=0.5,
)

# Dentro do loop de captura de frames:
pessoas = person_detector.infer(frame)

if pessoas is not None and len(pessoas) > 0:
    for pessoa in pessoas:
        pose = pose_detector.infer(frame, pessoa)
        if pose is None:
            continue

        bbox, landmarks, _, _, _, conf = pose
        pontos = landmarks[:33]

        # 1. Desenha as linhas do esqueleto (verde) apenas se ambos os pontos estiverem visíveis
        for inicio, fim in CONEXOES_CORPO:
            x1, y1, _, vis1, _ = pontos[inicio]
            x2, y2, _, vis2, _ = pontos[fim]
            if vis1 > 0.5 and vis2 > 0.5:
                cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

        # 2. Desenha os pontos articulares (azul) filtrando por visibilidade
        for x, y, z, vis, _ in pontos:
            if vis > 0.5:
                cv2.circle(frame, (int(x), int(y)), 5, (255, 0, 0), -1)
```

## Referências

- [OpenCV Zoo — Pose Estimation MediaPipe (Hugging Face)](https://huggingface.co/opencv/pose_estimation_mediapipe)
- [OpenCV Zoo — Person Detection MediaPipe (demo.py)](https://huggingface.co/ytfeng/opencv_zoo/blob/main/models/person_detection_mediapipe/demo.py)
- [NCNN & PNNX — Tencent/ncnn (GitHub)](https://github.com/Tencent/ncnn/blob/master/tools/pnnx/README.md)
- [Implementação PixelShuffle (CRD/DCR) no NCNN](https://github.com/Tencent/ncnn/blob/master/src/layer/pixelshuffle.cpp)
