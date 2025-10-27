import requests

url = "http://127.0.0.1:5000/predict"
files = {"image": open("test_leaf.jpg", "rb")}  # Replace with your actual image file
response = requests.post(url, files=files)

print("✅ Response from API:")
print(response.json())