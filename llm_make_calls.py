from dotenv import load_dotenv
import json
import base64
import requests
import os
from pydantic import BaseModel
from typing import Union, List, Dict, Any, Optional

load_dotenv()


GEMINI_MODEL_NAME = "gemini-1.5-flash-latest"
GEMINI_MAX_OUTPUT_TOKENS = 8192
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


class GeminiApiException(Exception):
    """Custom exception for Gemini API errors."""
    pass


class TextMessage(BaseModel):
    """Represents a text message to be sent to a Language Model (LLM).

    This class structures the 'role' of the sender (e.g., "user", "model") and the
    actual 'text' content, formatting them into the specific dictionary structure
    required by the Google Gemini LLM API for its 'content' field.
    """
    role: str
    text: str

    def prepare_message(self) -> Dict[str, Any]:
        """Prepares the text message in the format expected by the Gemini LLM API.

        Returns:
            Dict[str, Any]: A dictionary formatted for the Gemini API's 'content' field,
                            including the role and the text content.
        """
        return {
            "role": self.role,
            "content": [ 
                {"type": "text", "text": self.text}
            ]
        }

class ExcelMessage(BaseModel):
    """Represents a spreadsheet message to be sent to a Language Model (LLM).

    This class structures the 'role' of the sender and the 'spreadsheet_data' content,
    formatting them into the specific dictionary structure required by the Google Gemini LLM API.
    The spreadsheet data is expected to be a string representation (e.g., CSV, Markdown table).
    """
    role: str
    spreadsheet_data: str

    def prepare_message(self) -> Dict[str, Any]:
        """Prepares the spreadsheet message in the format expected by the Gemini LLM API.

        Returns:
            Dict[str, Any]: A dictionary formatted for the Gemini API's 'content' field,
                            including the role and the spreadsheet data as text content.
        """
        return {
            "role": self.role,
            "content": [
                {"type": "text", "text": self.spreadsheet_data}
            ]
        }

class MultimodalMessage(BaseModel):
    """Represents a multimodal message containing both text and image data for an LLM.

    This class is designed to send messages that include a textual part and one or more
    images, formatted for the Google Gemini LLM API. Images can be provided as raw bytes,
    base64 encoded strings, or file paths.
    """
    role: str
    text: Optional[str] = None
    images: Optional[List[Union[str, bytes]]] = None
    mime_types: Optional[List[str]] = None  # Optional, defaults to "image/jpeg"

    def _encode_image(self, img: Union[str, bytes]) -> str:
        """Encode image data to base64 string."""
        if isinstance(img, bytes):
            return base64.b64encode(img).decode("utf-8")
        elif isinstance(img, str):
            # Assume it's already base64 encoded
            return img
        else:
            raise ValueError("Image must be bytes or base64 encoded string")

    def prepare_message(self) -> Dict[str, Any]:
        """Prepares the multimodal message in the format expected by the Gemini LLM API.

        Returns:
            Dict[str, Any]: A dictionary formatted for the Gemini API's 'content' field,
                            including the role, text content (optional), and image parts (optional).
        """
        content_parts = []
        if self.text:
            content_parts.append({"type": "text", "text": self.text})
        
        if self.images:
            for i, img in enumerate(self.images):
                # Use provided mime_type or default to "image/jpeg"
                mime_type = (
                    self.mime_types[i] if self.mime_types and i < len(self.mime_types)
                    else "image/jpeg"
                )
                
                content_parts.append({
                    "type": "image_data",
                    "image_data": {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": self._encode_image(img)
                        }
                    }
                })

        if not content_parts:
            raise ValueError("MultimodalMessage must contain at least text or image(s).")

        return {
            "role": self.role,
            "content": content_parts
        }


def call_gemini(
    messages: List[Union[TextMessage, ExcelMessage, MultimodalMessage]],
    model_name: str = GEMINI_MODEL_NAME,
    max_output_tokens: int = GEMINI_MAX_OUTPUT_TOKENS,
) -> str:
    """
    Calls the Google Gemini API deterministically and returns the response text.

    This function constructs a request to the Gemini API with the provided messages,
    sends it, and processes the response to extract the generated text content.
    It's configured for deterministic outputs (temperature=0) and does not
    enforce any safety settings. It handles API key retrieval from environment
    variables and robust error handling by raising exceptions.

    Args:
        messages: A list of message objects, which can be TextMessage,
                  ExcelMessage, or MultimodalMessage instances.
        model_name: The specific Gemini model to be queried.
        max_output_tokens: The maximum number of tokens to generate in the response.

    Returns:
        The text content from the first candidate in the Gemini API response.

    Raises:
        ValueError: If the GEMINI_API_KEY environment variable is not set.
        GeminiApiException: For API-specific errors like blocked prompts,
                            invalid responses, or other issues.
        requests.exceptions.RequestException: For network-related errors.
    """
    api_key = GEMINI_API_KEY
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not set.")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}

    prepared_messages = [msg.prepare_message() for msg in messages]

    payload = {
        "contents": prepared_messages,
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": max_output_tokens,
            "response_mime_type": "application/json",
        },
    }

    try:
        response = requests.post(url, headers=headers, data=json.dumps(payload))
        response.raise_for_status()
        response_json = response.json()

        if "promptFeedback" in response_json and "blockReason" in response_json["promptFeedback"]:
            block_reason = response_json["promptFeedback"]["blockReason"]
            raise GeminiApiException(f"API call blocked due to: {block_reason}")

        if "candidates" in response_json and response_json["candidates"]:
            candidate = response_json["candidates"][0]
            if "content" in candidate and "parts" in candidate["content"] and candidate["content"]["parts"]:
                return candidate["content"]["parts"][0]["text"]

        raise GeminiApiException(f"Unexpected response structure: {json.dumps(response_json, indent=2)}")

    except requests.exceptions.HTTPError as http_err:
        # Attempt to parse the error message from the API response
        try:
            error_details = http_err.response.json()
            error_message = error_details.get("error", {}).get("message", http_err.response.text)
        except json.JSONDecodeError:
            error_message = http_err.response.text
        raise GeminiApiException(f"HTTP Error {http_err.response.status_code}: {error_message}") from http_err
    except requests.exceptions.RequestException as e:
        raise GeminiApiException(f"Error calling Gemini API: {e}") from e
    except (KeyError, IndexError) as e:
        full_response_text = json.dumps(response_json, indent=2) if 'response_json' in locals() else "N/A"
        raise GeminiApiException(f"Failed to parse response: {e}. Full response: {full_response_text}") from e
