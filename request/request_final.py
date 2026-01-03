import requests

data = {
}

resp = requests.post("https://semiserious-heartedly-anjanette.ngrok-free.dev/predictive-maintenance/H_002", json=data)
print(resp.json())