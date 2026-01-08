from roboflow import Roboflow

rf = Roboflow(api_key="Fm6TK17SCrBRiiFhACVF")

project = rf.workspace("-jwzpw").project("continuous_fire")
version = project.version(6)

dataset = version.download("yolov8")
