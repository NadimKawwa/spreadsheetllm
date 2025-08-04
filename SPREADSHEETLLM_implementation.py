from typing import Dict, List, Tuple, Optional, Any 
import pandas as pd
import numpy as np 
from dataclasses import dataclass
from enum import Enum
import json 

@dataclass
class CellInfo:
    """Represents info about a spreadhseet cell"""
    value: Any 
    data_type: str 
    format_string: Optional[str]
    position: Tuple[int, int] #row, col
    is_anchor: bool = False 

@dataclass 
class SpreadsheetMetadata:
    """Metadata about the spreadsheet structure """
    num_rows: int 
    num_cols: int 
    anchor_rows: List[int]
    anchor_cols: List[int]
    table_boundaries: List[Tuple[int, int, int, int]] #(start_row, end_row, start_col, encd_col)


class DataType(Enum):
    """Predefined data types for format-aware aggreagation"""
    YEAR = "year"
    INTEGER = "integer"
    FLOATING_POINT = "float"
    PERCENTAGE = "percentage"
    SCIENTIFIC = "scientific"
    DATE = "date"
    TIME = "time"
    CURRENCY = "currency"
    EMAIL = "email"
    TEXT = "text"
    OTHER = "other"


class DataTypeRecognizer:
    """
    Recognizes data types as described in the paper:
    "a rule-based recognizer to map a cell value to a specific predefined data type"
    """
    
    def recognize_type(self, value: str) -> DataType:
        """Recognize the data type of a cell value"""
        if self._is_year(value):
            return DataType.YEAR
        elif self._is_percentage(value):
            return DataType.PERCENTAGE
        elif self._is_currency(value):
            return DataType.CURRENCY
        elif self._is_scientific(value):
            return DataType.SCIENTIFIC
        elif self._is_integer(value):
            return DataType.INTEGER
        elif self._is_float(value):
            return DataType.FLOATING_POINT
        elif self._is_date(value):
            return DataType.DATE
        elif self._is_time(value):
            return DataType.TIME
        elif self._is_email(value):
            return DataType.EMAIL
        else:
            return DataType.TEXT

    def _is_year(self, value: str) -> bool:
        return isinstance(value, str) and len(value) == 4 and value.isdigit()

    def _is_integer(self, value: str) -> bool:
        try:
            int(value)
            return True
        except (ValueError, TypeError):
            return False

    def _is_float(self, value: str) -> bool:
        try:
            float(value)
            return '.' in value and 'e' not in value.lower()
        except (ValueError, TypeError):
            return False

    def _is_percentage(self, value: str) -> bool:
        return isinstance(value, str) and value.endswith('%') and self._is_float(value[:-1])

    def _is_scientific(self, value: str) -> bool:
        return 'e' in str(value).lower() and self._is_float(str(value).replace('e', ''))

    def _is_date(self, value: str) -> bool:
        try:
            pd.to_datetime(value)
            # Avoid matching simple integers as dates
            return not self._is_integer(value)
        except (ValueError, TypeError):
            return False

    def _is_time(self, value: str) -> bool:
        # Simple check, might need to be more robust
        return (isinstance(value, str) and ':' in value and 
                any(c.isdigit() for c in value))

    def _is_currency(self, value: str) -> bool:
        if not isinstance(value, str):
            return False
        return (value.startswith('$') or value.startswith('€') or value.startswith('£')) and self._is_float(value[1:])

    def _is_email(self, value: str) -> bool:
        if not isinstance(value, str):
            return False
        return '@' in value and '.' in value.split('@')[-1]

class SheetCompressor:
    """ Main compression framework implementing the three modules from the papper
    1. Structural anchor based extraction
    2. inverted inde translation
    3. data format aware aggregation
    
    """

    def __init__(self, anchor_threshold: int = 3):
        """initialize the compressor 
        
        Args:
            anchor_threshold: Distance threshold for structural anchors (k parameter from paper). parameter k serves
as a threshold to control the scope of neighborhood
retention, effectively eliminating areas predomi-
nantly filled with homogeneous data that do not
contribute to an understanding of the spreadsheet’s
layout and structure

        """

        self.anchor_threshold = anchor_threshold
        self.data_type_recognizer = DataTypeRecognizer() 

    def compress_spreadsheet(self, spreadsheet_data: pd.DataFrame) -> Dict[str, Any]:
        """Main compression algo to three stage apprach 
        
        As paper states: "Using these anchor points, our method discards rows and 
        columns that are located more than k units away from any anchor point, because 
        they rarely serve as table boundaries"
        """

        #step 1: strucgtural anchor based logic
        metadata, filtered_data = self._extract_structural_anchors(spreadsheet_data)

        #step 2: inverted index translation 
        inverted_index_data = self._inverted_index_translation(filtered_data)

        #step 3: data format aware aggregation
        final_compressed = self._data_format_aware_aggregation(inverted_index_data)

        return {
            'metadata': metadata,
            'compressed_data': final_compressed, 
            'compression_stats': self._calculate_compression_stats(spreadsheet_data),
        }
    

    def _extract_structural_anchors(self, data: pd.DataFrame) -> Tuple[SpreadsheetMetadata, pd.DataFrame]:
        """step 1:
        indentify and extract structural anchors 
        The paper explains: "We identify structural anchors — heterogeneous rows and 
        columns at possible table boundaries that offer substantial layout insights"
      
        """
        anchor_rows = self._identify_anchor_rows(data)
        anchor_cols = self._identify_anchor_cols(data)

        #filter data based on anchor proximity 
        filtered_rows = self._filter_by_anchor_proximity(list(range(len(data))), 
                                                         anchor_rows, 
                                                         self.anchor_threshold)
        
        filtered_cols = self._filter_by_anchor_proximity(list(range(len(data.columns))), 
                                                         anchor_cols, 
                                                         self.anchor_threshold)
        
        filtered_data = data.iloc[filtered_rows, filtered_cols]
        metadata = SpreadsheetMetadata(
            num_rows=len(data),
            num_cols = len(data.columns),
            anchor_rows=anchor_rows,
            anchor_cols=anchor_cols,
            table_boundaries=self._detect_table_boundaries(data, anchor_rows, anchor_cols)
        )

        return metadata, filtered_data 
    
    def _identify_anchor_rows(self, data: pd.DataFrame) -> List[int]:
        """Identify rows that are structurally different from their neighbors"""
        anchor_rows = []
        for i in range(len(data)):
            current_row_types = [self.data_type_recognizer.recognize_type(str(v)) for v in data.iloc[i].values]
            # Check previous row
            if i > 0:
                prev_row_types = [self.data_type_recognizer.recognize_type(str(v)) for v in data.iloc[i-1].values]
                if current_row_types != prev_row_types:
                    anchor_rows.append(i)
            # Check next row
            if i < len(data) - 1:
                next_row_types = [self.data_type_recognizer.recognize_type(str(v)) for v in data.iloc[i+1].values]
                if current_row_types != next_row_types and i not in anchor_rows:
                    anchor_rows.append(i)
        return anchor_rows

    def _identify_anchor_cols(self, data: pd.DataFrame) -> List[int]:
        """Identify columns that are structurally different from their neighbors"""
        anchor_cols = []
        for i in range(len(data.columns)):
            current_col_types = [self.data_type_recognizer.recognize_type(str(v)) for v in data.iloc[:, i].values]
            # Check previous col
            if i > 0:
                prev_col_types = [self.data_type_recognizer.recognize_type(str(v)) for v in data.iloc[:, i-1].values]
                if current_col_types != prev_col_types:
                    anchor_cols.append(i)
            # Check next col
            if i < len(data.columns) - 1:
                next_col_types = [self.data_type_recognizer.recognize_type(str(v)) for v in data.iloc[:, i+1].values]
                if current_col_types != next_col_types and i not in anchor_cols:
                    anchor_cols.append(i)
        return anchor_cols
    
    def _filter_by_anchor_proximity(self, indices: List[int], anchors: List[int], threshold: int) -> List[int]:
        """Filter indices to keep only those within the threshold distance of an anchor"""
        if not anchors:
            return indices
        
        filtered_indices = set()
        for anchor in anchors:
            for i in range(max(0, anchor - threshold), min(len(indices), anchor + threshold + 1)):
                filtered_indices.add(i)
        return sorted(list(filtered_indices))

    def _detect_table_boundaries(self, data: pd.DataFrame, anchor_rows: List[int], anchor_cols: List[int]) -> List[Tuple[int, int, int, int]]:
        # This is a placeholder for a more sophisticated table detection algorithm.
        # For now, it returns the boundaries of the entire filtered sheet.
        if not anchor_rows or not anchor_cols:
            return []
        
        # A simple heuristic: assume one main table bounded by the anchors
        min_row, max_row = min(anchor_rows), max(anchor_rows)
        min_col, max_col = min(anchor_cols), max(anchor_cols)
        
        return [(min_row, max_row, min_col, max_col)]
    
    def _inverted_index_translation(self, data: pd.DataFrame) -> Dict[str, Any]: 
        """
        Stage 2: Convert to inverted index format.
        
        As described: "The first stage involves converting the traditional matrix-style 
        encoding into a dictionary format, where cell values serve as keys indexing the 
        addresses. In the second stage, cells sharing the same value are merged, with 
        empty cells excluded and cell addresses noted as ranges"
        """
        inverted_index = {} 

        for row_idx in range(len(data)):
            for col_idx in range(len(data.columns)):
                value = data.iloc[row_idx, col_idx]

                #skip empty 
                if pd.isna(value) or value =="":
                    continue 
                value_key = str(value)
                if value_key not in inverted_index:
                    inverted_index[value_key] = [] 

                inverted_index[value_key].append((row_idx, col_idx))

        #merge adjacent cells 
        compressed_index = self._merge_cell_ranges(inverted_index)

        return compressed_index
    
    def _merge_cell_ranges(self, inverted_index: Dict[str, List[Tuple[int, int]]]) -> Dict[str, Any]:
        """Merge adjacent cell coordinates into ranges"""
        compressed_index = {}
        for value, positions in inverted_index.items():
            if not positions:
                continue
            
            # This is a simplified merging logic. A full implementation would handle complex shapes.
            # For now, we'll just store the list of positions. A more advanced version would create range objects.
            compressed_index[value] = positions
        
        return compressed_index
    
    def _data_format_aware_aggregation(self, inverted_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Stage 3: Apply data-format-aware aggregation.
        
        The paper notes: "adjacent cells typically share the same data format" and 
        "the concrete numerical values are not essential for understanding the 
        structure and semantics of the spreadsheet"
        """

        aggregated_data = {}
        for value, positions in inverted_data.items():
            data_type = self.data_type_recognizer.recognize_type(value)

            type_key = data_type.value 
            if type_key not in aggregated_data:
                aggregated_data[type_key] = {} 


            #group by data type and create reresentative values 
            if data_type in [DataType.INTEGER, DataType.FLOATING_POINT, DataType.CURRENCY]:
                # For numerical data, use type information instead of concrete values
                range_key = f"{type_key}_range"
                if range_key not in aggregated_data[type_key]:
                    aggregated_data[type_key][range_key] = []
                aggregated_data[type_key][range_key].extend(positions)
            else:
                # Keep original values for non-numerical data
                aggregated_data[type_key][value] = positions
        
        return aggregated_data
    def _calculate_compression_stats(self, original_data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate compression statistics"""
        original_cells = original_data.size
        
        # This is a simplified calculation. A more accurate measure would involve token counts.
        compressed_size = 0
        final_compressed = self._data_format_aware_aggregation(self._inverted_index_translation(original_data))
        for _, values in final_compressed.items():
            compressed_size += len(values)
            
        return {
            'original_cell_count': original_cells,
            'compressed_representation_size': compressed_size,
            'compression_ratio': original_cells / compressed_size if compressed_size > 0 else float('inf')
        }
    
class ChainOfSpreadsheet:
    """
    Implementation of the Chain of Spreadsheet (CoS) method for downstream tasks.
    
    The paper describes this as having "two stages": table identification and response generation.
    """
    def __init__(self, llm_interface):
        self.llm = llm_interface 
        self.sheet_compressor = SheetCompressor() 

    def process_query(self, spreadsheet_data: pd.DataFrame, query: str) -> str:
        """
        Process a query using the CoS method.
        
        Stage 1: "Table Identification and Boundary Detection - When the compressed 
        version of the spreadsheet, along with an input query, is given to an LLM, 
        it locates the table/section of the spreadsheet most relevant to the query."
        
        Stage 2: "Response Generation - The query, along with the relevant section 
        of the spreadsheet, is then input back to the LLM, which generates an 
        accurate context-aware response to it."
        """
        #compress sheet 
        compressed_data = self.sheet_compressor.compress_spreadsheet(spreadsheet_data=spreadsheet_data)

        #get relevant sections 
        relevant_sections = self._identify_relevant_sections(compressed_data, query)

        #generate response 
        response = self.generate_response(relevant_sections, query)

        return response 
    
    def _identify_relevant_sections(self, compressed_data: Dict[str, Any], query: str) -> Dict[str, Any]:
        """Identify table sections most relevant to the query"""
        prompt = f"""
        Given the following compressed spreadsheet data and query, identify the most relevant 
        table sections and their precise boundaries (rows and columns):
        
        Compressed Data: {json.dumps(compressed_data['compressed_data'], indent=2)}
        Metadata: {compressed_data['metadata']}
        Query: {query}
        
        Return the relevant sections with their boundaries.
        """
        
        # This would interface with your LLM
        relevant_sections = self.llm.generate(prompt)
        return relevant_sections
    
    def _generate_response(self, relevant_sections: Dict[str, Any], query: str) -> str:
        """Generate final response using relevant sections"""
        prompt = f"""
        Based on the following relevant spreadsheet sections, answer the query:
        
        Relevant Sections: {json.dumps(relevant_sections, indent=2)}
        Query: {query}
        
        Provide a comprehensive answer based on the spreadsheet data.
        """
        
        response = self.llm.generate(prompt)
        return response
    
class SpreadsheetLLM:
    """
    Main interface for the SpreadsheetLLM system.
    Integrates compression and query processing capabilities.
    """
    
    def __init__(self, llm_interface):
        self.compressor = SheetCompressor()
        self.chain_of_spreadsheet = ChainOfSpreadsheet(llm_interface)
    
    def load_spreadsheet(self, file_path: str) -> pd.DataFrame:
        """Load spreadsheet from various formats"""
        if file_path.endswith('.xlsx') or file_path.endswith('.xls'):
            return pd.read_excel(file_path)
        elif file_path.endswith('.csv'):
            return pd.read_csv(file_path)
        else:
            raise ValueError("Unsupported file format")
    
    def compress_and_encode(self, spreadsheet_data: pd.DataFrame) -> str:
        """
        Compress spreadsheet and convert to LLM-friendly encoding.
        
        The paper reports: "The compression ratio at this state reaches 24.79" and 
        "converts a spreadsheet consisting of 576 rows and 23 columns with a vanilla 
        encoding of 61,240 tokens to a compact representation with only 708 tokens."
        """
        compressed_data = self.compressor.compress_spreadsheet(spreadsheet_data)
        
        # Convert to text representation suitable for LLMs
        encoding = self._create_llm_encoding(compressed_data)
        
        return encoding
    
    def query_spreadsheet(self, spreadsheet_data: pd.DataFrame, query: str) -> str:
        """Process natural language queries against spreadsheet data"""
        return self.chain_of_spreadsheet.process_query(spreadsheet_data, query)
    
    def _create_llm_encoding(self, compressed_data: Dict[str, Any]) -> str:
        """Convert compressed data to LLM-friendly text format"""
        # This would implement the specific text encoding format
        # Using JSON-like structure as mentioned in the paper
        encoding_parts = []
        
        # Add metadata
        encoding_parts.append(f"METADATA: {json.dumps(compressed_data['metadata'].__dict__)}")
        
        # Add compressed data in structured format
        encoding_parts.append("COMPRESSED_DATA:")
        for data_type, values in compressed_data['compressed_data'].items():
            encoding_parts.append(f"  {data_type}: {json.dumps(values)}")
        
        # Add compression statistics
        stats = compressed_data['compression_stats']
        encoding_parts.append(f"COMPRESSION_RATIO: {stats['compression_ratio']:.2f}")
        
        return "\n".join(encoding_parts)

# Example usage and testing
def main():
    """Example usage of the SpreadsheetLLM system"""
    
    # Mock LLM interface (replace with actual LLM)
    class MockLLM:
        def generate(self, prompt: str) -> str:
            return f"Generated response for: {prompt[:100]}..."
    
    # Initialize system
    llm = MockLLM()
    spreadsheet_llm = SpreadsheetLLM(llm)
    
    # Load and process spreadsheet
    # spreadsheet_data = spreadsheet_llm.load_spreadsheet("example.xlsx")
    
    # Create sample data for demonstration
    sample_data = pd.DataFrame({
        'Name': ['Alice', 'Bob', 'Charlie', 'David'],
        'Age': [25, 30, 35, 28],
        'Salary': [50000, 60000, 70000, 55000],
        'Department': ['IT', 'HR', 'IT', 'Finance']
    })
    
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
