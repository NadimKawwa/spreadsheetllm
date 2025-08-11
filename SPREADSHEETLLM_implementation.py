from typing import Dict, List, Tuple, Optional, Any, Union 
import pandas as pd
import numpy as np 
from dataclasses import dataclass
from enum import Enum
import json 
from io import BytesIO
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

@dataclass
class CellInfo:
    """Represents information about a spreadsheet cell.
    
    Attributes:
        value: The cell's value (can be any type)
        data_type: String representation of the cell's data type
        format_string: Optional formatting information for the cell
        position: Tuple containing (row, column) coordinates
        is_anchor: Whether this cell is identified as a structural anchor
    """
    value: Any 
    data_type: str 
    format_string: Optional[str]
    position: Tuple[int, int]  # (row, col)
    is_anchor: bool = False 

@dataclass 
class SpreadsheetMetadata:
    """Metadata about the spreadsheet structure.
    
    Attributes:
        num_rows: Total number of rows in the original spreadsheet
        num_cols: Total number of columns in the original spreadsheet
        anchor_rows: List of row indices identified as structural anchors
        anchor_cols: List of column indices identified as structural anchors
        table_boundaries: List of tuples defining table boundaries as (start_row, end_row, start_col, end_col)
    """
    num_rows: int 
    num_cols: int 
    anchor_rows: List[int]
    anchor_cols: List[int]
    table_boundaries: List[Tuple[int, int, int, int]]  # (start_row, end_row, start_col, end_col)


class SpreadsheetVisualizer:
    """Handles the conversion of a spreadsheet DataFrame to an image."""
    
    def to_image(
        self,
        data: pd.DataFrame,
        anchor_rows: Optional[List[int]] = None,
        anchor_cols: Optional[List[int]] = None,
        proximity_rows: Optional[List[int]] = None,
        proximity_cols: Optional[List[int]] = None,
    ) -> bytes:
        """Converts a DataFrame to a styled image using matplotlib, highlighting anchor and proximity cells.
        
        Args:
            data: The DataFrame to visualize
            anchor_rows: List of row indices to highlight as anchors (yellow)
            anchor_cols: List of column indices to highlight as anchors (yellow)
            proximity_rows: List of row indices to highlight as proximity cells (light yellow)
            proximity_cols: List of column indices to highlight as proximity cells (light yellow)
            
        Returns:
            Image data as bytes in PNG format
        """
        anchor_rows = anchor_rows or []
        anchor_cols = anchor_cols or []
        proximity_rows = proximity_rows or []
        proximity_cols = proximity_cols or []

        fig, ax = plt.subplots(figsize=(data.shape[1] * 1.5, data.shape[0] * 0.5))
        ax.axis('off')
        
        table = ax.table(
            cellText=data.values,
            colLabels=data.columns,
            rowLabels=data.index,
            cellLoc='center',
            loc='center',
            colWidths=[0.1] * len(data.columns)
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.2)

        for r in range(len(data)):
            for c in range(len(data.columns)):
                cell = table[r + 1, c]
                is_prox_row = r in proximity_rows
                is_prox_col = c in proximity_cols
                is_anchor_row = r in anchor_rows
                is_anchor_col = c in anchor_cols
                
                if is_anchor_row or is_anchor_col:
                    cell.set_facecolor("#FFFF00")  # Yellow for anchors
                elif is_prox_row or is_prox_col:
                    cell.set_facecolor("#FFFF99")  # Light yellow for proximity

        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)
        buf.seek(0)
        return buf.read()
    
    def visualize_inverted_index(self, original_data: pd.DataFrame, inverted_index_data: Dict[str, Any]) -> bytes:
        """Create visualization for Stage 2: Inverted Index Translation.
        
        Shows value distribution and frequency analysis to help understand
        the compression effectiveness of the inverted index approach.
        
        Args:
            original_data: The original DataFrame before compression
            inverted_index_data: Dictionary mapping values to their cell positions
            
        Returns:
            Image data as bytes in PNG format showing analysis charts
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Stage 2: Inverted Index Translation Analysis', fontsize=16, fontweight='bold')
        
        # 1. Value frequency distribution
        value_counts = {k: len(v) for k, v in inverted_index_data.items()}
        sorted_values = sorted(value_counts.items(), key=lambda x: x[1], reverse=True)[:15]
        
        if sorted_values:
            values, counts = zip(*sorted_values)
            ax1.bar(range(len(values)), counts, color='skyblue', alpha=0.7)
            ax1.set_title('Top 15 Most Frequent Values', fontweight='bold')
            ax1.set_xlabel('Values')
            ax1.set_ylabel('Cell Count')
            ax1.set_xticks(range(len(values)))
            ax1.set_xticklabels([str(v)[:10] + '...' if len(str(v)) > 10 else str(v) 
                                for v in values], rotation=45, ha='right')
        
        # 2. Unique values vs original data size
        unique_values = len(inverted_index_data)
        original_cells = original_data.shape[0] * original_data.shape[1]
        non_empty_original = original_data.notna().sum().sum()
        
        ax2.pie([unique_values, non_empty_original - unique_values], 
                labels=[f'Unique Values\n({unique_values})', f'Repeated Values\n({non_empty_original - unique_values})'],
                autopct='%1.1f%%', startangle=90, colors=['lightcoral', 'lightblue'])
        ax2.set_title('Value Uniqueness Distribution', fontweight='bold')
        
        # 3. Position heat map for top values
        if sorted_values:
            heat_data = np.zeros(original_data.shape)
            for i, (value, _) in enumerate(sorted_values[:5]):  # Top 5 values
                positions = inverted_index_data.get(str(value), [])
                for row, col in positions:
                    if row < heat_data.shape[0] and col < heat_data.shape[1]:
                        heat_data[row, col] = i + 1
            
            im3 = ax3.imshow(heat_data, cmap='viridis', aspect='auto')
            ax3.set_title('Position Heatmap (Top 5 Values)', fontweight='bold')
            ax3.set_xlabel('Columns')
            ax3.set_ylabel('Rows')
            plt.colorbar(im3, ax=ax3, label='Value Rank')
        
        # 4. Data reduction statistics
        reduction_data = {
            'Original Cells': original_cells,
            'Non-Empty Cells': non_empty_original,
            'Unique Values': unique_values,
            'Compression Ratio': round(original_cells / unique_values, 2) if unique_values > 0 else 0
        }
        
        bars = ax4.bar(reduction_data.keys(), reduction_data.values(), 
                      color=['red', 'orange', 'green', 'blue'], alpha=0.7)
        ax4.set_title('Data Reduction Statistics', fontweight='bold')
        ax4.set_ylabel('Count')
        
        # Add value labels on bars
        for bar, value in zip(bars, reduction_data.values()):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.1, dpi=150)
        plt.close(fig)
        buf.seek(0)
        return buf.read()
    
    def visualize_data_aggregation(self, aggregated_data: Dict[str, Any]) -> bytes:
        """Create visualization for Stage 3: Data Format-Aware Aggregation.
        
        Shows data type distribution and aggregation patterns to demonstrate
        how different data types are identified and grouped together.
        
        Args:
            aggregated_data: Dictionary mapping data types to their aggregated values
            
        Returns:
            Image data as bytes in PNG format showing aggregation analysis
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Stage 3: Data Format-Aware Aggregation Analysis', fontsize=16, fontweight='bold')
        
        # 1. Data type distribution
        type_counts = {}
        type_cell_counts = {}
        
        for data_type, values in aggregated_data.items():
            type_counts[data_type] = len(values)
            type_cell_counts[data_type] = sum(len(positions) for positions in values.values())
        
        if type_counts:
            ax1.pie(type_counts.values(), labels=type_counts.keys(), autopct='%1.1f%%', 
                   startangle=90, colors=plt.cm.Set3.colors)
            ax1.set_title('Data Type Distribution (by unique values)', fontweight='bold')
        
        # 2. Cell count by data type
        if type_cell_counts:
            bars = ax2.bar(type_cell_counts.keys(), type_cell_counts.values(), 
                          color=plt.cm.Set2.colors, alpha=0.8)
            ax2.set_title('Cell Count by Data Type', fontweight='bold')
            ax2.set_xlabel('Data Types')
            ax2.set_ylabel('Number of Cells')
            ax2.tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, value in zip(bars, type_cell_counts.values()):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value}', ha='center', va='bottom', fontweight='bold')
        
        # 3. Aggregation efficiency (values per type)
        if type_counts and type_cell_counts:
            efficiency = {}
            for data_type in type_counts.keys():
                if type_counts[data_type] > 0:
                    efficiency[data_type] = type_cell_counts[data_type] / type_counts[data_type]
            
            if efficiency:
                bars = ax3.bar(efficiency.keys(), efficiency.values(), 
                              color=plt.cm.Pastel1.colors, alpha=0.8)
                ax3.set_title('Aggregation Efficiency (Cells per Unique Value)', fontweight='bold')
                ax3.set_xlabel('Data Types')
                ax3.set_ylabel('Average Cells per Value')
                ax3.tick_params(axis='x', rotation=45)
                
                # Add value labels on bars
                for bar, value in zip(bars, efficiency.values()):
                    height = bar.get_height()
                    ax3.text(bar.get_x() + bar.get_width()/2., height,
                            f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
        
        # 4. Summary statistics table
        ax4.axis('tight')
        ax4.axis('off')
        
        summary_data = []
        for data_type, values in aggregated_data.items():
            summary_data.append([
                data_type,
                len(values),  # Unique values
                sum(len(positions) for positions in values.values()),  # Total cells
                f"{sum(len(positions) for positions in values.values()) / len(values):.1f}"  # Avg cells per value
            ])
        
        if summary_data:
            table = ax4.table(cellText=summary_data,
                             colLabels=['Data Type', 'Unique Values', 'Total Cells', 'Avg Cells/Value'],
                             cellLoc='center', loc='center',
                             colWidths=[0.3, 0.2, 0.2, 0.25])
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.2, 2)
            ax4.set_title('Aggregation Summary', fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.1, dpi=150)
        plt.close(fig)
        buf.seek(0)
        return buf.read()
    
    def create_pipeline_summary(
        self, 
        original_data: pd.DataFrame, 
        metadata: SpreadsheetMetadata, 
        inverted_data: Dict[str, Any], 
        aggregated_data: Dict[str, Any],
        compression_stats: Dict[str, Any]
    ) -> bytes:
        """Create overall pipeline visualization showing all three stages.
        
        Provides a comprehensive view of the entire SpreadsheetLLM compression pipeline,
        showing data reduction, compression ratios, and final statistics.
        
        Args:
            original_data: The original DataFrame before any processing
            metadata: Spreadsheet metadata including anchor information
            inverted_data: Result from Stage 2 (inverted index translation)
            aggregated_data: Result from Stage 3 (data format-aware aggregation)
            compression_stats: Dictionary containing compression statistics
            
        Returns:
            Image data as bytes in PNG format showing pipeline summary
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('SpreadsheetLLM Pipeline Summary: Three-Stage Compression', fontsize=16, fontweight='bold')
        
        # 1. Data reduction through stages
        stage_data = {
            'Original': original_data.shape[0] * original_data.shape[1],
            'After Anchoring': sum(len(positions) for positions in inverted_data.values()),
            'After Inversion': len(inverted_data),
            'After Aggregation': sum(len(values) for values in aggregated_data.values())
        }
        
        stages = list(stage_data.keys())
        values = list(stage_data.values())
        colors = ['red', 'orange', 'yellow', 'green']
        
        bars = ax1.bar(stages, values, color=colors, alpha=0.7)
        ax1.set_title('Data Reduction Through Pipeline', fontweight='bold')
        ax1.set_ylabel('Count')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels and reduction percentages
        for i, (bar, value) in enumerate(zip(bars, values)):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value}', ha='center', va='bottom', fontweight='bold')
            if i > 0:
                reduction = ((values[0] - value) / values[0]) * 100
                ax1.text(bar.get_x() + bar.get_width()/2., height/2,
                        f'-{reduction:.1f}%', ha='center', va='center', 
                        color='white', fontweight='bold')
        
        # 2. Compression ratio progression
        ratios = []
        for i, value in enumerate(values):
            ratio = values[0] / value if value > 0 else 0
            ratios.append(ratio)
        
        ax2.plot(stages, ratios, marker='o', linewidth=2, markersize=8, color='green')
        ax2.set_title('Compression Ratio Progression', fontweight='bold')
        ax2.set_ylabel('Compression Ratio')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        
        # Add ratio labels
        for i, (stage, ratio) in enumerate(zip(stages, ratios)):
            ax2.annotate(f'{ratio:.1f}x', (i, ratio), textcoords="offset points", 
                        xytext=(0,10), ha='center', fontweight='bold')
        
        # 3. Data type evolution
        # Show how data types are identified in stage 3
        if aggregated_data:
            type_counts = {dtype: sum(len(positions) for positions in values.values()) 
                          for dtype, values in aggregated_data.items()}
            
            wedges, texts, autotexts = ax3.pie(type_counts.values(), labels=type_counts.keys(), 
                                              autopct='%1.1f%%', startangle=90, 
                                              colors=plt.cm.Set3.colors)
            ax3.set_title('Final Data Type Distribution', fontweight='bold')
        
        # 4. Key statistics summary
        ax4.axis('tight')
        ax4.axis('off')
        
        stats_data = [
            ['Original Dimensions', f"{original_data.shape[0]} × {original_data.shape[1]}"],
            ['Anchor Points', f"{len(metadata.anchor_rows)} rows, {len(metadata.anchor_cols)} cols"],
            ['Unique Values (Stage 2)', f"{len(inverted_data)}"],
            ['Data Types (Stage 3)', f"{len(aggregated_data)}"],
            ['Final Compression Ratio', f"{compression_stats.get('compression_ratio', 0):.2f}x"],
            ['Storage Reduction', f"{((1 - 1/compression_stats.get('compression_ratio', 1)) * 100):.1f}%"]
        ]
        
        table = ax4.table(cellText=stats_data,
                         colLabels=['Metric', 'Value'],
                         cellLoc='left', loc='center',
                         colWidths=[0.6, 0.4])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.2, 2)
        ax4.set_title('Pipeline Statistics', fontweight='bold', pad=20)
        
        # Style the table
        table[(0, 0)].set_facecolor('#4CAF50')
        table[(0, 1)].set_facecolor('#4CAF50')
        for i in range(len(stats_data)):
            table[(i + 1, 0)].set_facecolor('#E8F5E8' if i % 2 == 0 else '#F1F8E9')
            table[(i + 1, 1)].set_facecolor('#E8F5E8' if i % 2 == 0 else '#F1F8E9')
        
        plt.tight_layout()
        
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0.1, dpi=150)
        plt.close(fig)
        buf.seek(0)
        return buf.read()

class DataType(Enum):
    """Predefined data types for format-aware aggregation.
    
    These data types are used by the DataTypeRecognizer to classify cell values
    according to their semantic meaning and format patterns.
    """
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
    """Recognizes data types as described in the paper.
    
    Implements a rule-based recognizer to map a cell value to a specific predefined data type.
    This is crucial for the data format-aware aggregation stage of the SpreadsheetLLM pipeline.
    """
    
    def recognize_type(self, value: str) -> DataType:
        """Recognize the data type of a cell value.
        
        Args:
            value: The cell value as a string to be classified
            
        Returns:
            The identified DataType enum value
        """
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
        """Check if value represents a year (4-digit number)."""
        return isinstance(value, str) and len(value) == 4 and value.isdigit()

    def _is_integer(self, value: str) -> bool:
        """Check if value represents an integer."""
        try:
            int(value)
            return True
        except (ValueError, TypeError):
            return False

    def _is_float(self, value: str) -> bool:
        """Check if value represents a floating-point number."""
        try:
            float(value)
            return '.' in value and 'e' not in value.lower()
        except (ValueError, TypeError):
            return False

    def _is_percentage(self, value: str) -> bool:
        """Check if value represents a percentage (ends with % and has numeric part)."""
        return isinstance(value, str) and value.endswith('%') and self._is_float(value[:-1])

    def _is_scientific(self, value: str) -> bool:
        """Check if value represents a number in scientific notation."""
        return 'e' in str(value).lower() and self._is_float(str(value).replace('e', ''))

    def _is_date(self, value: str) -> bool:
        """Check if value represents a date."""
        try:
            pd.to_datetime(value)
            # Avoid matching simple integers as dates
            return not self._is_integer(value)
        except (ValueError, TypeError):
            return False

    def _is_time(self, value: str) -> bool:
        """Check if value represents a time (simple heuristic)."""
        # Simple check, might need to be more robust
        return (isinstance(value, str) and ':' in value and 
                any(c.isdigit() for c in value))

    def _is_currency(self, value: str) -> bool:
        """Check if value represents a currency amount."""
        if not isinstance(value, str):
            return False
        return (value.startswith('$') or value.startswith('€') or value.startswith('£')) and self._is_float(value[1:])

    def _is_email(self, value: str) -> bool:
        """Check if value represents an email address."""
        if not isinstance(value, str):
            return False
        return '@' in value and '.' in value.split('@')[-1]

class SheetCompressor:
    """Main compression framework implementing the three modules from the paper.
    
    Implements the SpreadsheetLLM compression pipeline with three stages:
    1. Structural anchor-based extraction
    2. Inverted index translation
    3. Data format-aware aggregation
    
    This class provides the core functionality for compressing spreadsheet data
    while preserving structural and semantic information.
    """

    def __init__(self, anchor_threshold: int = 3) -> None:
        """Initialize the compressor.
        
        Args:
            anchor_threshold: Distance threshold for structural anchors (k parameter from paper).
                The parameter k serves as a threshold to control the scope of neighborhood
                retention, effectively eliminating areas predominantly filled with homogeneous
                data that do not contribute to an understanding of the spreadsheet's layout
                and structure.
        """

        self.anchor_threshold = anchor_threshold
        self.data_type_recognizer = DataTypeRecognizer() 

    def compress_spreadsheet(self, spreadsheet_data: pd.DataFrame) -> Dict[str, Any]:
        """Main compression algorithm using three-stage approach.
        
        As the paper states: "Using these anchor points, our method discards rows and 
        columns that are located more than k units away from any anchor point, because 
        they rarely serve as table boundaries."
        
        Args:
            spreadsheet_data: Input DataFrame to be compressed
            
        Returns:
            Dictionary containing metadata, compressed data, and compression statistics
        """

        # Step 1: Structural anchor-based extraction
        metadata, filtered_data = self._extract_structural_anchors(spreadsheet_data)

        # Step 2: Inverted index translation 
        inverted_index_data = self._inverted_index_translation(filtered_data)

        # Step 3: Data format-aware aggregation
        final_compressed = self._data_format_aware_aggregation(inverted_index_data)

        return {
            'metadata': metadata,
            'compressed_data': final_compressed, 
            'compression_stats': self._calculate_compression_stats(spreadsheet_data),
        }
    

    def _extract_structural_anchors(self, data: pd.DataFrame) -> Tuple[SpreadsheetMetadata, pd.DataFrame]:
        """Step 1: Identify and extract structural anchors.
        
        The paper explains: "We identify structural anchors — heterogeneous rows and 
        columns at possible table boundaries that offer substantial layout insights."
        
        Args:
            data: Input DataFrame to analyze
            
        Returns:
            Tuple containing spreadsheet metadata and filtered DataFrame
        """
        anchor_rows = self._identify_anchor_rows(data)
        anchor_cols = self._identify_anchor_cols(data)

        # Filter data based on anchor proximity 
        filtered_rows = self._filter_by_anchor_proximity(
            list(range(len(data))), 
            anchor_rows, 
            self.anchor_threshold
        )
        
        filtered_cols = self._filter_by_anchor_proximity(
            list(range(len(data.columns))), 
            anchor_cols, 
            self.anchor_threshold
        )
        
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
        """Identify rows that are structurally different from their neighbors.
        
        Args:
            data: DataFrame to analyze for row anchors
            
        Returns:
            List of row indices that serve as structural anchors
        """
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
        """Identify columns that are structurally different from their neighbors.
        
        Args:
            data: DataFrame to analyze for column anchors
            
        Returns:
            List of column indices that serve as structural anchors
        """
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
        """Filter indices to keep only those within the threshold distance of an anchor.
        
        Args:
            indices: List of all possible indices
            anchors: List of anchor indices
            threshold: Maximum distance from an anchor to retain
            
        Returns:
            Filtered list of indices within threshold distance of any anchor
        """
        if not anchors:
            return indices
        
        filtered_indices = set()
        for anchor in anchors:
            for i in range(max(0, anchor - threshold), min(len(indices), anchor + threshold + 1)):
                filtered_indices.add(i)
        return sorted(list(filtered_indices))

    def _detect_table_boundaries(self, data: pd.DataFrame, anchor_rows: List[int], anchor_cols: List[int]) -> List[Tuple[int, int, int, int]]:
        """Detect table boundaries based on anchor points.
        
        Args:
            data: Original DataFrame
            anchor_rows: List of anchor row indices
            anchor_cols: List of anchor column indices
            
        Returns:
            List of tuples defining table boundaries as (start_row, end_row, start_col, end_col)
        """
        # This is a placeholder for a more sophisticated table detection algorithm.
        # For now, it returns the boundaries of the entire filtered sheet.
        if not anchor_rows or not anchor_cols:
            return []
        
        # A simple heuristic: assume one main table bounded by the anchors
        min_row, max_row = min(anchor_rows), max(anchor_rows)
        min_col, max_col = min(anchor_cols), max(anchor_cols)
        
        return [(min_row, max_row, min_col, max_col)]
    
    def _inverted_index_translation(self, data: pd.DataFrame) -> Dict[str, Any]: 
        """Stage 2: Convert to inverted index format.
        
        As described in the paper: "The first stage involves converting the traditional matrix-style 
        encoding into a dictionary format, where cell values serve as keys indexing the 
        addresses. In the second stage, cells sharing the same value are merged, with 
        empty cells excluded and cell addresses noted as ranges."
        
        Args:
            data: Filtered DataFrame from Stage 1
            
        Returns:
            Dictionary mapping cell values to lists of their positions
        """
        inverted_index = {} 

        for row_idx in range(len(data)):
            for col_idx in range(len(data.columns)):
                value = data.iloc[row_idx, col_idx]

                # Skip empty cells
                if pd.isna(value) or value == "":
                    continue 
                value_key = str(value)
                if value_key not in inverted_index:
                    inverted_index[value_key] = [] 

                inverted_index[value_key].append((row_idx, col_idx))

        # Merge adjacent cells 
        compressed_index = self._merge_cell_ranges(inverted_index)

        return compressed_index
    
    def _merge_cell_ranges(self, inverted_index: Dict[str, List[Tuple[int, int]]]) -> Dict[str, Any]:
        """Merge adjacent cell coordinates into ranges.
        
        Args:
            inverted_index: Dictionary mapping values to lists of cell positions
            
        Returns:
            Compressed index with merged ranges (simplified implementation)
        """
        compressed_index = {}
        for value, positions in inverted_index.items():
            if not positions:
                continue
            
            # This is a simplified merging logic. A full implementation would handle complex shapes.
            # For now, we'll just store the list of positions. A more advanced version would create range objects.
            compressed_index[value] = positions
        
        return compressed_index
    
    def _data_format_aware_aggregation(self, inverted_data: Dict[str, Any]) -> Dict[str, Any]:
        """Stage 3: Apply data-format-aware aggregation.
        
        The paper notes: "adjacent cells typically share the same data format" and 
        "the concrete numerical values are not essential for understanding the 
        structure and semantics of the spreadsheet."
        
        Args:
            inverted_data: Result from Stage 2 (inverted index translation)
            
        Returns:
            Aggregated data grouped by data types
        """

        aggregated_data = {}
        for value, positions in inverted_data.items():
            data_type = self.data_type_recognizer.recognize_type(value)

            type_key = data_type.value 
            if type_key not in aggregated_data:
                aggregated_data[type_key] = {} 


            # Group by data type and create representative values 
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
        """Calculate compression statistics.
        
        Args:
            original_data: The original DataFrame before compression
            
        Returns:
            Dictionary containing compression statistics and ratios
        """
        original_cells = original_data.size
        
        # This is a simplified calculation. A more accurate measure would involve token counts.
        compressed_size = 0
        final_compressed = self._data_format_aware_aggregation(
            self._inverted_index_translation(original_data)
        )
        for _, values in final_compressed.items():
            compressed_size += len(values)
            
        return {
            'original_cell_count': original_cells,
            'compressed_representation_size': compressed_size,
            'compression_ratio': original_cells / compressed_size if compressed_size > 0 else float('inf')
        }
    
class ChainOfSpreadsheet:
    """Implementation of the Chain of Spreadsheet (CoS) method for downstream tasks.
    
    The paper describes this as having "two stages": table identification and response generation.
    This class handles multimodal query processing using both visual and textual representations
    of spreadsheet data.
    """
    def __init__(self, llm_interface) -> None:
        """Initialize the Chain of Spreadsheet processor.
        
        Args:
            llm_interface: Interface to the language model for query processing
        """
        self.llm = llm_interface 
        self.sheet_compressor = SheetCompressor()
        self.visualizer = SpreadsheetVisualizer()

    def process_query(self, spreadsheet_data: pd.DataFrame, query: str) -> str:
        """Process a query using the CoS method with multimodal input.
        
        Args:
            spreadsheet_data: The input DataFrame to query
            query: Natural language query to process
            
        Returns:
            Generated response to the query
        """
        # Step 1: Get structural anchor information
        metadata, _ = self.sheet_compressor._extract_structural_anchors(spreadsheet_data)

        # Step 2: Generate images
        full_image_bytes = self.visualizer.to_image(spreadsheet_data)
        
        proximity_rows = self.sheet_compressor._filter_by_anchor_proximity(
            list(range(len(spreadsheet_data))),
            metadata.anchor_rows,
            self.sheet_compressor.anchor_threshold
        )
        proximity_cols = self.sheet_compressor._filter_by_anchor_proximity(
            list(range(len(spreadsheet_data.columns))),
            metadata.anchor_cols,
            self.sheet_compressor.anchor_threshold
        )
        
        highlighted_image_bytes = self.visualizer.to_image(
            spreadsheet_data,
            anchor_rows=metadata.anchor_rows,
            anchor_cols=metadata.anchor_cols,
            proximity_rows=proximity_rows,
            proximity_cols=proximity_cols
        )

        # Step 3: Identify relevant sections using the multimodal LLM
        relevant_sections = self._identify_relevant_sections(
            query, full_image_bytes, highlighted_image_bytes
        )

        # Step 4: Generate a final response based on identified tables
        response = self._generate_response(spreadsheet_data, relevant_sections, query)

        return response
    
    def _identify_relevant_sections(self, query: str, full_image: bytes, highlighted_image: bytes) -> Dict[str, Any]:
        """Identify table sections most relevant to the query using multimodal input.
        
        Args:
            query: The user's natural language query
            full_image: Image bytes of the complete spreadsheet
            highlighted_image: Image bytes with anchor points highlighted
            
        Returns:
            Dictionary containing identified table boundaries or error information
        """
        prompt_text_1 = """
You are an expert spreadsheet analyst. Based on the two images provided, identify the precise boundaries (top-left row/col and bottom-right row/col) of all distinct tables.
The first image is the full spreadsheet."""
        
        prompt_text_2 = f"""
The second image highlights structurally important 'anchor' regions (yellow) that suggest table boundaries. Use this as a guide to find the exact table boundaries in the first image.
The user's query is: "{query}"
Please return a JSON object with a list of tables, where each table has 'start_row', 'start_col', 'end_row', and 'end_col' keys."""

        # The LLM interface now needs to support multimodal generation
        response_json_str = self.llm.generate_multimodal(
            text_parts=[prompt_text_1, prompt_text_2],
            image_parts=[full_image, highlighted_image]
        )
        
        try:
            return json.loads(response_json_str)
        except (json.JSONDecodeError, TypeError):
            # Handle cases where LLM does not return valid JSON
            return {"error": "Failed to parse LLM response for table boundaries", "response": response_json_str}
    
    def _generate_response(self, spreadsheet_data: pd.DataFrame, relevant_sections: Dict[str, Any], query: str) -> str:
        """Generate final response using the extracted table data.
        
        Args:
            spreadsheet_data: The original DataFrame
            relevant_sections: Dictionary containing identified table boundaries
            query: The user's original query
            
        Returns:
            Final generated response to the query
        """
        
        if "error" in relevant_sections or "tables" not in relevant_sections:
            return f"Could not identify tables to answer the query. LLM response: {relevant_sections.get('response')}"

        # Extract the data from the identified tables
        tables_data_str = ""
        for i, table_bounds in enumerate(relevant_sections["tables"]):
            try:
                sub_df = spreadsheet_data.iloc[
                    table_bounds['start_row']:table_bounds['end_row']+1,
                    table_bounds['start_col']:table_bounds['end_col']+1
                ]
                tables_data_str += f"\n--- Table {i+1} ---\n"
                tables_data_str += sub_df.to_string()
            except (IndexError, KeyError):
                tables_data_str += f"\n--- Invalid boundaries for Table {i+1}: {table_bounds} ---\n"
        
        prompt = f"""
Based on the following extracted spreadsheet data, answer the query:

{tables_data_str}

Query: {query}

Provide a comprehensive answer based on the provided table data.
"""
        
        # Use a standard text-based generation for the final answer
        response = self.llm.generate(prompt)
        return response
    
class SpreadsheetLLM:
    """Main interface for the SpreadsheetLLM system.
    
    Integrates compression and query processing capabilities, providing a unified
    interface for loading, compressing, and querying spreadsheet data.
    """
    
    def __init__(self, llm_interface) -> None:
        """Initialize the SpreadsheetLLM system.
        
        Args:
            llm_interface: Interface to the language model for query processing
        """
        self.compressor = SheetCompressor()
        self.chain_of_spreadsheet = ChainOfSpreadsheet(llm_interface)
    
    def load_spreadsheet(self, file_path: str) -> pd.DataFrame:
        """Load spreadsheet from various formats.
        
        Args:
            file_path: Path to the spreadsheet file (.xlsx, .xls, or .csv)
            
        Returns:
            DataFrame containing the loaded spreadsheet data
            
        Raises:
            ValueError: If the file format is not supported
        """
        if file_path.endswith('.xlsx') or file_path.endswith('.xls'):
            return pd.read_excel(file_path)
        elif file_path.endswith('.csv'):
            return pd.read_csv(file_path)
        else:
            raise ValueError("Unsupported file format")
    
    def compress_and_encode(self, spreadsheet_data: pd.DataFrame) -> str:
        """Compress spreadsheet and convert to LLM-friendly encoding.
        
        The paper reports: "The compression ratio at this state reaches 24.79" and 
        "converts a spreadsheet consisting of 576 rows and 23 columns with a vanilla 
        encoding of 61,240 tokens to a compact representation with only 708 tokens."
        
        Args:
            spreadsheet_data: DataFrame to compress and encode
            
        Returns:
            String representation suitable for LLM input
        """
        compressed_data = self.compressor.compress_spreadsheet(spreadsheet_data)
        
        # Convert to text representation suitable for LLMs
        encoding = self._create_llm_encoding(compressed_data)
        
        return encoding
    
    def query_spreadsheet(self, spreadsheet_data: pd.DataFrame, query: str) -> str:
        """Process natural language queries against spreadsheet data.
        
        Args:
            spreadsheet_data: DataFrame to query
            query: Natural language query
            
        Returns:
            Generated response to the query
        """
        return self.chain_of_spreadsheet.process_query(spreadsheet_data, query)
    
    def _create_llm_encoding(self, compressed_data: Dict[str, Any]) -> str:
        """Convert compressed data to LLM-friendly text format.
        
        Args:
            compressed_data: Dictionary containing compressed spreadsheet data
            
        Returns:
            String representation of the compressed data suitable for LLM input
        """
        # This implements the specific text encoding format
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

