import requests

data = {
    "Type": "M",
    "Air_temperature": 298.6,
    "Process_temperature": 308.6,
    "Rotational_speed": 1551,
    "Torque": 42.8,
    "Tool_wear": 0
}

resp = requests.post("https://semiserious-heartedly-anjanette.ngrok-free.dev/predict", json=data)
print(resp.json())