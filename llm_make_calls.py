from dotenv import load_dotenv 
import json 
import base64
from pydantic import BaseModel, Field 
from typing import Union, List, Dict, Any, Optional, Type, Tuple, Callable
from dotenv import load_dotenv

load_dotenv()


GEMINI_MODEL_NAME = "gemini-2.5-flash"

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
    
    