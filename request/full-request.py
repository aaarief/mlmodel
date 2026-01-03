import requests

data = {
}

resp = requests.post("https://semiserious-heartedly-anjanette.ngrok-free.dev/full-request", json=data)
print(resp.json())