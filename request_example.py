import requests
import time 

response = requests.post('http://127.0.0.1:5000/upscale/', files={
    'file': open('examples/lama_300px.png', 'rb')
}).json()
file_name = response['file_name']
task_id = response['task_id']
print(file_name, task_id)

time.sleep(1)
resp = requests.get(f'http://127.0.0.1:5000/tasks/{task_id}')
print(resp.json())

time.sleep(3)
resp = requests.get(f'http://127.0.0.1:5000/tasks/{task_id}')
print(resp.content)