from collections.abc import Callable

from libs.mp_persondet import MPPersonDet
from libs.mp_pose import MPPose

import cv2
import base64
import os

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

class PoseEstimation:
    def __init__(self, camera, enviar_frames: Callable[[str], None]):
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.person_model_path = os.path.join(self.base_dir, 'modelos', 'person_detection_mediapipe_2023mar.ncnn.param')
        self.pose_model_path = os.path.join(self.base_dir, 'modelos', 'pose_estimation_mediapipe_2023mar.ncnn.param')

        self.person_detector = MPPersonDet(
            modelPath=self.person_model_path,
            nmsThreshold=0.3,
            scoreThreshold=0.6,
            topK=500
        )
        self.pose_detector = MPPose(
            modelPath=self.pose_model_path,
            confThreshold=0.5
        )

        self.cam = camera
        self.funcao_enviar_frames = enviar_frames

        self.pacote = {}

    def detectar_corpos(self):
        while True:
            frame = self.cam.capture()
            if frame is None:
                continue

            poses = self.person_detector.infer(frame)

            if poses is not None and len(poses) > 0:
                for person in poses:
                    # Pontos de referência (quadril e corpo) em amarelo
                    hx, hy = int(person[4]), int(person[5])
                    bx, by = int(person[6]), int(person[7])
                    cv2.circle(frame, (hx, hy), 6, (0, 255, 255), -1)
                    cv2.circle(frame, (bx, by), 6, (0, 255, 255), -1)
                
                    pose = self.pose_detector.infer(frame, person)
                    if pose is None:
                        continue

                    bbox, landmarks, _, _, _, conf = pose
                    lm_corpo = landmarks[:33]
                    
                    # Desenha as linhas ligando os pontos do corpo em verde
                    for i, j in CONEXOES_CORPO:
                        x1, y1, _, vis1, _ = lm_corpo[i]
                        x2, y2, _, vis2, _ = lm_corpo[j]

                        if vis1 > 0.5 and vis2 > 0.5:
                            cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                            
                    # Desenha os pontos de cada articulação em azul        
                    for x, y, z, visibility, _ in lm_corpo:
                        if visibility > 0.5:
                            cx, cy = int(x), int(y)
                            cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1)

            _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            img_base64 = base64.b64encode(buffer).decode('utf-8')

            if img_base64:
                self.funcao_enviar_frames(img_base64)