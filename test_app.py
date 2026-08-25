import urllib.request
import json
import base64

# Minimal valid 1x1 GIF byte sequence
SAMPLE_GIF_BASE64 = "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"

def test_caption_api():
    url = "http://127.0.0.1:5000/api/caption"
    payload = {
        "model_id": "blip-transformer",
        "image_data": SAMPLE_GIF_BASE64
    }
    
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read().decode('utf-8'))
        print("API Response Status:", resp.status)
        print("Generated Caption:", result.get("caption"))
        print("Model Name:", result.get("model_name"))
        print("Inference Latency:", result.get("inference_time_ms"), "ms")
        print("Top Concepts:", [c["tag"] for c in result.get("features", {}).get("top_concepts", [])])
        print("ResNet Vector Dims Sampled:", len(result.get("features", {}).get("resnet_vector_64", [])))
        print("Tokens Count:", len(result.get("tokens", [])))
        assert "caption" in result
        assert "features" in result
        print("SUCCESS: Image Captioning AI endpoint verified cleanly!")

if __name__ == "__main__":
    test_caption_api()
