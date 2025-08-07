import random 
import os 
import glob
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any 
import json 
from datetime import datetime
import logging
from SPREADSHEETLLM_implementation import SpreadsheetLLM, SheetCompressor, SpreadsheetVisualizer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

RANDOM_SEED = 42 
random.seed(RANDOM_SEED)

# Constants
EXCEL_FILES_PATH = "dataset/tablesense/data/"
PROCESSED_OUTPUT_PATH = "dataset/tablesense/processed/"
NUM_FILES_TO_PROCESS = 10

class ProcessingPipeline:
    """Main processing pipeline for SpreadsheetLLM three-stage compression"""
    
    def __init__(self):
        self.compressor = SheetCompressor()
        self.visualizer = SpreadsheetVisualizer()
        
    def get_random_excel_files(self, num_files: int = NUM_FILES_TO_PROCESS) -> List[str]:
        """Get random Excel files from the dataset"""
        excel_pattern = os.path.join(EXCEL_FILES_PATH, "*.xlsx")
        all_excel_files = glob.glob(excel_pattern)
        
        if len(all_excel_files) < num_files:
            logger.warning(f"Only found {len(all_excel_files)} Excel files, using all available files")
            return all_excel_files
        
        selected_files = random.sample(all_excel_files, num_files)
        logger.info(f"Selected {len(selected_files)} Excel files for processing")
        return selected_files
    
    def safe_load_excel(self, file_path: str) -> Optional[pd.DataFrame]:
        """Safely load Excel file with error handling"""
        try:
            # Try to load the Excel file
            df = pd.read_excel(file_path)
            logger.info(f"Successfully loaded {os.path.basename(file_path)} - Shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Failed to load {os.path.basename(file_path)}: {str(e)}")
            return None
    
    def save_intermediate_output(self, data: Any, stage_name: str, file_name: str, file_format: str = "json"):
        """Save intermediate processing output"""
        # Create subdirectory for this processing run
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(PROCESSED_OUTPUT_PATH, timestamp)
        os.makedirs(output_dir, exist_ok=True)
        
        # Create file-specific subdirectory
        file_base = os.path.splitext(os.path.basename(file_name))[0]
        file_dir = os.path.join(output_dir, file_base)
        os.makedirs(file_dir, exist_ok=True)
        
        # Save the output
        output_path = os.path.join(file_dir, f"{stage_name}.{file_format}")
        
        try:
            if file_format == "json":
                with open(output_path, 'w') as f:
                    if hasattr(data, '__dict__'):
                        # Handle dataclass objects
                        json.dump(data.__dict__, f, indent=2, default=str)
                    else:
                        json.dump(data, f, indent=2, default=str)
            elif file_format == "csv":
                if isinstance(data, pd.DataFrame):
                    data.to_csv(output_path, index=True)
                else:
                    logger.warning(f"Cannot save non-DataFrame as CSV for {stage_name}")
            elif file_format == "png":
                if isinstance(data, bytes):
                    with open(output_path, 'wb') as f:
                        f.write(data)
                else:
                    logger.warning(f"Cannot save non-bytes data as PNG for {stage_name}")
            
            logger.info(f"Saved {stage_name} output to {output_path}")
            return output_path
        except Exception as e:
            logger.error(f"Failed to save {stage_name} output: {str(e)}")
            return None
    
    def process_single_file(self, file_path: str) -> Dict[str, Any]:
        """Process a single Excel file through the three-stage pipeline"""
        file_name = os.path.basename(file_path)
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing file: {file_name}")
        logger.info(f"{'='*60}")
        
        results = {
            'file_name': file_name,
            'file_path': file_path,
            'processing_success': False,
            'stages_completed': [],
            'error_message': None
        }
        
        # Load the Excel file
        df = self.safe_load_excel(file_path)
        if df is None:
            results['error_message'] = "Failed to load Excel file"
            return results
        
        # Save original data
        self.save_intermediate_output(df, "00_original_data", file_name, "csv")
        results['stages_completed'].append("00_original_data")
        
        try:
            # STAGE 1: Structural Anchor-Based Extraction
            logger.info("Stage 1: Structural Anchor-Based Extraction")
            metadata, filtered_data = self.compressor._extract_structural_anchors(df)
            
            # Save Stage 1 outputs
            self.save_intermediate_output(metadata, "01_metadata", file_name, "json")
            self.save_intermediate_output(filtered_data, "01_filtered_data", file_name, "csv")
            
            # Create visualization of anchors
            try:
                anchor_image = self.visualizer.to_image(
                    df,
                    anchor_rows=metadata.anchor_rows,
                    anchor_cols=metadata.anchor_cols
                )
                self.save_intermediate_output(anchor_image, "01_anchor_visualization", file_name, "png")
            except Exception as e:
                logger.warning(f"Failed to create anchor visualization: {str(e)}")
            
            results['stages_completed'].append("01_structural_anchors")
            logger.info(f"Stage 1 completed - Anchors: {len(metadata.anchor_rows)} rows, {len(metadata.anchor_cols)} cols")
            
            # STAGE 2: Inverted Index Translation
            logger.info("Stage 2: Inverted Index Translation")
            inverted_index_data = self.compressor._inverted_index_translation(filtered_data)
            
            # Save Stage 2 outputs
            self.save_intermediate_output(inverted_index_data, "02_inverted_index", file_name, "json")
            
            # Create Stage 2 visualization
            try:
                inverted_viz = self.visualizer.visualize_inverted_index(filtered_data, inverted_index_data)
                self.save_intermediate_output(inverted_viz, "02_inverted_index_visualization", file_name, "png")
            except Exception as e:
                logger.warning(f"Failed to create inverted index visualization: {str(e)}")
            
            results['stages_completed'].append("02_inverted_index")
            logger.info(f"Stage 2 completed - Unique values: {len(inverted_index_data)}")
            
            # STAGE 3: Data Format-Aware Aggregation
            logger.info("Stage 3: Data Format-Aware Aggregation")
            final_compressed = self.compressor._data_format_aware_aggregation(inverted_index_data)
            
            # Save Stage 3 outputs
            self.save_intermediate_output(final_compressed, "03_format_aware_aggregation", file_name, "json")
            
            # Create Stage 3 visualization
            try:
                aggregation_viz = self.visualizer.visualize_data_aggregation(final_compressed)
                self.save_intermediate_output(aggregation_viz, "03_data_aggregation_visualization", file_name, "png")
            except Exception as e:
                logger.warning(f"Failed to create data aggregation visualization: {str(e)}")
            
            results['stages_completed'].append("03_format_aware_aggregation")
            
            # Calculate and save compression statistics
            compression_stats = self.compressor._calculate_compression_stats(df)
            self.save_intermediate_output(compression_stats, "04_compression_stats", file_name, "json")
            results['stages_completed'].append("04_compression_stats")
            
            # Create final summary
            summary = {
                'original_shape': df.shape,
                'filtered_shape': filtered_data.shape,
                'anchor_rows': len(metadata.anchor_rows),
                'anchor_cols': len(metadata.anchor_cols),
                'unique_values_after_inversion': len(inverted_index_data),
                'data_types_in_final': len(final_compressed),
                'compression_ratio': compression_stats['compression_ratio'],
                'processing_timestamp': datetime.now().isoformat()
            }
            self.save_intermediate_output(summary, "05_processing_summary", file_name, "json")
            
            # Create overall pipeline summary visualization
            try:
                pipeline_viz = self.visualizer.create_pipeline_summary(
                    df, metadata, inverted_index_data, final_compressed, compression_stats
                )
                self.save_intermediate_output(pipeline_viz, "06_pipeline_summary_visualization", file_name, "png")
                logger.info("Pipeline summary visualization created")
            except Exception as e:
                logger.warning(f"Failed to create pipeline summary visualization: {str(e)}")
            
            results['stages_completed'].append("05_processing_summary")
            
            logger.info(f"✓ Successfully processed {file_name}")
            logger.info(f"  - Original shape: {df.shape}")
            logger.info(f"  - Filtered shape: {filtered_data.shape}")
            logger.info(f"  - Compression ratio: {compression_stats['compression_ratio']:.2f}")
            
            results['processing_success'] = True
            results['summary'] = summary
            
        except Exception as e:
            error_msg = f"Error processing {file_name}: {str(e)}"
            logger.error(error_msg)
            results['error_message'] = error_msg
        
        return results

def main():
    """Main function to process 10 random Excel files through the SpreadsheetLLM pipeline"""
    logger.info("Starting SpreadsheetLLM Processing Pipeline")
    logger.info(f"Random seed: {RANDOM_SEED}")
    
    # Initialize the processing pipeline
    pipeline = ProcessingPipeline()
    
    # Get random Excel files
    excel_files = pipeline.get_random_excel_files(NUM_FILES_TO_PROCESS)
    
    if not excel_files:
        logger.error("No Excel files found to process")
        return
    
    # Process each file
    processing_results = []
    successful_files = 0
    failed_files = 0
    
    for i, file_path in enumerate(excel_files, 1):
        logger.info(f"\n[{i}/{len(excel_files)}] Starting processing...")
        
        result = pipeline.process_single_file(file_path)
        processing_results.append(result)
        
        if result['processing_success']:
            successful_files += 1
        else:
            failed_files += 1
    
    # Create overall summary
    overall_summary = {
        'total_files_processed': len(excel_files),
        'successful_files': successful_files,
        'failed_files': failed_files,
        'processing_timestamp': datetime.now().isoformat(),
        'processed_files': [r['file_name'] for r in processing_results if r['processing_success']],
        'failed_files': [{'file': r['file_name'], 'error': r['error_message']} 
                        for r in processing_results if not r['processing_success']]
    }
    
    # Save overall summary
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = os.path.join(PROCESSED_OUTPUT_PATH, f"overall_summary_{timestamp}.json")
    try:
        with open(summary_path, 'w') as f:
            json.dump(overall_summary, f, indent=2)
        logger.info(f"Overall summary saved to {summary_path}")
    except Exception as e:
        logger.error(f"Failed to save overall summary: {str(e)}")
    
    # Final report
    logger.info(f"\n{'='*60}")
    logger.info("PROCESSING COMPLETE")
    logger.info(f"{'='*60}")
    logger.info(f"Total files: {len(excel_files)}")
    logger.info(f"Successful: {successful_files}")
    logger.info(f"Failed: {failed_files}")
    logger.info(f"Success rate: {(successful_files/len(excel_files)*100):.1f}%")
    
    if successful_files > 0:
        logger.info(f"\nProcessed files and their outputs can be found in:")
        logger.info(f"  {os.path.abspath(PROCESSED_OUTPUT_PATH)}")
    
    return overall_summary

if __name__ == "__main__":
    main()
