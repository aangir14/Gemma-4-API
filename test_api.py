import requests
import time

# Hugging Face Spaces URLs follow this pattern: https://username-spacename.hf.space
# Since your username is Aangir and space is Gemma_4_API, this should be the URL.
# If it doesn't work, replace underscores with hyphens (e.g., aangir-gemma-4-api.hf.space)
BASE_URL = "https://aangir-gemma-4-api.hf.space"

def test_health():
    print("Testing health endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            print("✅ API is live and healthy!")
            print(f"Response: {response.json()}\n")
            return True
        else:
            print(f"❌ API health check failed with status {response.status_code}.")
            print(f"Make sure your space has finished building on Hugging Face.")
            return False
    except Exception as e:
        print(f"❌ Could not connect to API: {e}")
        return False

def test_generation():
    print("Testing generation endpoint...")
    payload = {
        "prompt": "Write a haiku about coding:",
        "max_tokens": 50,
        "temperature": 0.8,
        "return_logprobs": True,
        "top_logprobs": 3
    }

    try:
        start_time = time.time()
        response = requests.post(f"{BASE_URL}/generate", json=payload)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Generation successful! (Took {time.time() - start_time:.2f}s)")
            print(f"\nGenerated Text:\n{result.get('generated_text', '')}")
            print(f"\nTokens used: {result.get('total_tokens')}")
            
            if result.get('logprobs'):
                print("\nSample of Logprobs:")
                for item in result['logprobs'][:3]:  # Print first 3 logprobs
                    print(f"Token: '{item['token']}', Logprob: {item['logprob']}")
        else:
            print(f"❌ Generation failed. Status code: {response.status_code}")
            print(f"Error details: {response.text}")
    except Exception as e:
        print(f"❌ Could not connect to generation endpoint: {e}")

if __name__ == "__main__":
    print(f"Attempting to connect to: {BASE_URL}")
    print("Note: If you just pushed your code, it might take 5-10 minutes for the Space to build and start.\n")
    
    if test_health():
        test_generation()
