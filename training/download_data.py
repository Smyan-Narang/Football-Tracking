from roboflow import Roboflow
rf = Roboflow(api_key="OKblwPOjhM8anp4VXBf8")
project = rf.workspace("roboflow-jvuqo").project("football-players-detection-3zvbc")
dataset = project.version(11).download("yolov8", location="training/data")