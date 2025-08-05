import random 
import os 
import openpyxl 
from typing import Dict, List, Tuple, Optional, Any 
import json 

RANDOM_SEED = 42 
random.seed(RANDOM_SEED)



# Example usage and testing
def main():
    """Example usage of the SpreadsheetLLM system"""
    
    # Mock LLM interface (replace with actual LLM)
    class MockLLM:
        def generate(self, prompt: str) -> str:
            print("--- LLM received text prompt ---")
            print(f"{prompt[:200]}...")
            print("------------------------------")
            return f"Generated response for: {prompt[:100]}..."

        def generate_multimodal(self, text_parts: List[str], image_parts: List[bytes]) -> str:
            # Mock response for table identification
            print("\n--- LLM received multimodal input for table identification ---")
            for i, text in enumerate(text_parts):
                print(f"Text {i+1}: {text[:100].strip()}...")
                # To see the image, you could save it to a file here
                # with open(f"debug_image_{i+1}.png", "wb") as f:
                #     f.write(image_parts[i])
            print("----------------------------------------------------------\n")
            
            # Return a mock JSON for table boundaries based on the example image
            mock_boundaries = {
                "tables": [
                    {"start_row": 0, "start_col": 0, "end_row": 12, "end_col": 1},
                    {"start_row": 0, "start_col": 6, "end_row": 6, "end_col": 7}
                ]
            }
            return json.dumps(mock_boundaries)
    
    # Initialize system
    llm = MockLLM()
    spreadsheet_llm = SpreadsheetLLM(llm)
    
    # Load and process spreadsheet
    # spreadsheet_data = spreadsheet_llm.load_spreadsheet("example.xlsx")
    
    # Create sample data for demonstration to mimic the user's image
    sample_data = pd.DataFrame(
        [['Example Title', 'Example Title', '', '', '', '', 'Another Title', 'Another Title']] +
        [['Value', 'Value', '', '', '', '', 'Value', 'Value']] * 6 +
        [['Value', 'Value', '', '', '', '', '', '']] * 6
    )
    sample_data.columns = [f'Col{i}' for i in range(sample_data.shape[1])]
    
    # Compress and encode
    encoded_data = spreadsheet_llm.compress_and_encode(sample_data)
    print("Encoded representation:")
    print(encoded_data)
    
    # Query the spreadsheet
    query = "What is the average salary in the IT department?"
    response = spreadsheet_llm.query_spreadsheet(sample_data, query)
    print(f"\nQuery: {query}")
    print(f"Response: {response}")

if __name__ == "__main__":
    main()
