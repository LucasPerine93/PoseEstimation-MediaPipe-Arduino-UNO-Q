from collections.abc import Callable

from arduino.app_bricks.web_ui import WebUI

ui = WebUI()

def enviar_frames(imagem_base64):
    ui.send_message("frame", {"frame": imagem_base64})

def chamar_alternar_estado_camera(handler: Callable[[], None | bool]):
    def alternar_estado_camera(*args):   

        estado = handler()
        ui.send_message("estado_camera_alterado", { "estado": estado })

    ui.on_message("alternar_estado_camera", alternar_estado_camera)

def pegar_telemetria_placa(handler: Callable[[], dict]):
    ui.expose_api("GET", "/telemetria_placa", handler)