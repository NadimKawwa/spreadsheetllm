import os
from dotenv import load_dotenv
import requests
import json

def verify_gemini_api_key(api_key):
    """
    Verify if the Gemini API key is valid by making a test request.
    
    Args:
        api_key (str): The Gemini API key to verify
        
    Returns:
        bool: True if the API key is valid
        
    Raises:
        Exception: If the API key is invalid or request fails
    """
    API_VERSION = "v1"
    api_url = f"https://generativelanguage.googleapis.com/{API_VERSION}/models?key={api_key}"
    
    try:
        response = requests.get(
            api_url,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code != 200:
            response_data = response.json()
            if "error" in response_data:
                raise Exception(response_data["error"]["message"])
            else:
                raise Exception(f"Request failed with status code: {response.status_code}")
        
        return True
        
    except requests.exceptions.RequestException as e:
        raise Exception(f"Network error: {str(e)}")
    except json.JSONDecodeError as e:
        raise Exception(f"Failed to parse response: {str(e)}")


def verify_gemini_api_key(api_key):
    API_VERSION = 'v1'
    api_url = f'https://generativelanguage.googleapis.com/{API_VERSION}/models?key={api_key}'
    
    response = requests.get(api_url, headers={'Content-Type': 'application/json'})
    
    # Verifica si hubo un error en la respuesta
    if response.status_code != 200:
        error_message = response.json().get('error', {}).get('message', 'Invalid API key')
        raise Exception(error_message)
    
    print("SUCCESS!!!")
    
    return True

if __name__ == "__main__":
    load_dotenv()
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not found in environment variables")
        exit(1)
    
    try:
        if verify_gemini_api_key(api_key):
            print("✓ Gemini API key is valid")
            verify_gemini_api_key(api_key)
    except Exception as e:
        print(f"✗ Gemini API key verification failed: {e}")
        exit(1)
