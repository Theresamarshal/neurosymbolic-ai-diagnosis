"""
Debug upload issues
"""

import requests
import json

# Test health endpoint
print("Testing health endpoint...")
try:
    response = requests.get("http://localhost:5000/health")
    print(f"Health status: {response.status_code}")
    print(f"Health response: {response.json()}")
except Exception as e:
    print(f"Health error: {e}")

# Test predict endpoint with minimal data
print("\nTesting predict endpoint...")
try:
    # Minimal test payload
    payload = {
        "files": {
            "flair": "data:application/octet-stream;base64,dGVzdA=="  # Simple test string
        }
    }
    
    response = requests.post("http://localhost:5000/predict", 
                           json=payload, 
                           timeout=10)
    
    print(f"Predict status: {response.status_code}")
    print(f"Predict response: {response.text}")
    
except Exception as e:
    print(f"Predict error: {e}")

print("\nDebug complete.")
