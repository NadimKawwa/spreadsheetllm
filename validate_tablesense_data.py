"""ORIGINAL LINK
https://huggingface.co/datasets/kl3269/tablesense/tree/main

github: https://github.com/microsoft/TableSense?tab=readme-ov-file 

Validation script to check that for each label in annotations.jsonl,
the corresponding file exists in the data directory.
"""

import json
import os
from pathlib import Path


def validate_tablesense_data():
    """
    Validate that all files referenced in annotations.jsonl exist in the data directory.
    """
    # Define paths
    base_dir = Path(__file__).parent
    annotations_file = base_dir / "dataset" / "tablesense" / "annotations.jsonl"
    data_dir = base_dir / "dataset" / "tablesense" / "data"
    
    # Check if required directories exist
    if not annotations_file.exists():
        print(f"❌ Annotations file not found: {annotations_file}")
        return False
    
    if not data_dir.exists():
        print(f"❌ Data directory not found: {data_dir}")
        return False
    
    print(f"📁 Annotations file: {annotations_file}")
    print(f"📁 Data directory: {data_dir}")
    print()
    
    # Get list of all files in data directory
    existing_files = set()
    for file_path in data_dir.glob("*.xlsx"):
        existing_files.add(file_path.name)
    
    print(f"📊 Found {len(existing_files)} Excel files in data directory")
    
    # Read annotations and check files
    missing_files = []
    total_annotations = 0
    unique_files = set()
    
    with open(annotations_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                annotation = json.loads(line.strip())
                total_annotations += 1
                
                clean_file = annotation.get('clean_file')
                if not clean_file:
                    print(f"⚠️  Line {line_num}: Missing 'clean_file' field")
                    continue
                
                unique_files.add(clean_file)
                
                if clean_file not in existing_files:
                    missing_files.append({
                        'line_num': line_num,
                        'clean_file': clean_file,
                        'original_file': annotation.get('original_file', 'N/A'),
                        'original_path': annotation.get('original_path', 'N/A')
                    })
                    
            except json.JSONDecodeError as e:
                print(f"⚠️  Line {line_num}: Invalid JSON - {e}")
                continue
    
    print(f"📝 Processed {total_annotations} annotations")
    print(f"🔍 Found {len(unique_files)} unique files referenced in annotations")
    print()
    
    # Report results
    if missing_files:
        print(f"❌ Found {len(missing_files)} missing files:")
        print("-" * 80)
        for missing in missing_files:
            print(f"Line {missing['line_num']:4d}: {missing['clean_file']}")
            print(f"           Original: {missing['original_file']}")
            print(f"           Path: {missing['original_path']}")
            print()
        return False
    else:
        print("✅ All files referenced in annotations exist in the data directory!")
        
        # Additional check: files in data directory not referenced in annotations
        unreferenced_files = existing_files - unique_files
        if unreferenced_files:
            print(f"📋 Found {len(unreferenced_files)} files in data directory not referenced in annotations:")
            for file in sorted(unreferenced_files):
                print(f"   - {file}")
        else:
            print("✅ All files in data directory are referenced in annotations!")
        
        return True


if __name__ == "__main__":
    success = validate_tablesense_data()
    exit(0 if success else 1)