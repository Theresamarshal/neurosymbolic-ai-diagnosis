"""
Test the complete integration
"""

import requests
import numpy as np
import base64
import io

def test_integration():
    print("Testing Complete Brain Classification Integration")
    print("=" * 50)
    
    # Test health endpoint
    try:
        response = requests.get("http://localhost:5000/health")
        if response.status_code == 200:
            print("Server is running")
            print(f"  Model loaded: {response.json()['model_loaded']}")
        else:
            print("Server health check failed")
            return
    except:
        print("Cannot connect to server")
        print("  Make sure to run: python app.py")
        return
    
    # Create test medical image
    print("\nCreating test medical image...")
    np.random.seed(42)
    test_image = np.random.rand(96, 192, 192).astype(np.float32)
    print(f"  Image shape: {test_image.shape}")
    print(f"  Image size: {test_image.nbytes / (1024*1024):.2f} MB")
    
    # Convert to base64
    buffer = io.BytesIO()
    np.save(buffer, test_image)
    buffer.seek(0)
    image_bytes = buffer.read()
    image_b64 = base64.b64encode(image_bytes).decode('utf-8')
    data_uri = f"data:application/octet-stream;base64,{image_b64}"
    
    # Test prediction
    print("\nTesting prediction...")
    try:
        response = requests.post("http://localhost:5000/predict", 
                               json={"file": data_uri}, 
                               timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            print("Prediction successful")
            print(f"  Prediction: {result['prediction']}")
            print(f"  Confidence: {result['confidence']:.3f}")
            print("  Probabilities:")
            for cls, prob in result['probabilities'].items():
                print(f"    {cls}: {prob:.3f}")
        else:
            print(f"Prediction failed: {response.status_code}")
            print(f"  Error: {response.text}")
    except Exception as e:
        print(f"Prediction error: {e}")
    
    print("\n" + "=" * 50)
    print("Integration test complete!")
    print("Open http://localhost:8001/index.html to use the interface")

if __name__ == "__main__":
    test_integration()
