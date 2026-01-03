import requests

data = {
    "MachineID": "L47194"
}

resp = requests.post("https://semiserious-heartedly-anjanette.ngrok-free.dev/classification", json=data)
print(resp.json())