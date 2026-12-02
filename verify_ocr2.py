import base64
import time

import requests

def test_ocr2_endpoint():
    url = "http://localhost:8000/ocr/v2"
    image = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGNgYAAAAAMAASsJTYQAAAAASUVORK5CYII="
    )
    files = {"file": ("test_image.png", image, "image/png")}

    print(f"Testing {url} with test_image.png...")
    
    try:
        # Retry while the local server starts.
        for _ in range(5):
            try:
                response = requests.post(url, files=files, timeout=120)
                break
            except requests.exceptions.ConnectionError:
                print("Connection refused, retrying in 2s...")
                time.sleep(2)
        else:
            print("Failed to connect to server after retries.")
            return

        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            print("Response JSON:")
            print(response.json())
        else:
            print(f"Error Response: {response.text}")
            
    except Exception as e:
        print(f"Request failed: {e}")

if __name__ == "__main__":
    test_ocr2_endpoint()
