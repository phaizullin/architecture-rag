#!/usr/bin/env python3

import json
import os
import re
from pathlib import Path

def load_terms_mapping(mapping_file="../terms_map.json"):
    with open(mapping_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def replace_terms_in_text(text, terms_mapping):
    modified_text = text
    replacements_made = []
    
    sorted_terms = sorted(terms_mapping.items(), key=lambda x: len(x[0]), reverse=True)
    
    for original_term, replacement_term in sorted_terms:
        pattern_exact = r'\b' + re.escape(original_term) + r'\b'
        if re.search(pattern_exact, modified_text, re.IGNORECASE):
            count = len(re.findall(pattern_exact, modified_text, re.IGNORECASE))
            modified_text = re.sub(pattern_exact, replacement_term, modified_text, flags=re.IGNORECASE)
            replacements_made.append((original_term, replacement_term, count))

        pattern_possessive = r'\b' + re.escape(original_term) + r"'s\b"
        if re.search(pattern_possessive, modified_text, re.IGNORECASE):
            count = len(re.findall(pattern_possessive, modified_text, re.IGNORECASE))
            modified_text = re.sub(pattern_possessive, replacement_term + "'s", modified_text, flags=re.IGNORECASE)
            if not any(rep[0] == original_term for rep in replacements_made):
                replacements_made.append((original_term + "'s", replacement_term + "'s", count))
    
    return modified_text, replacements_made

def process_documents(input_dir="../raw_data", output_dir="../knowledge_base", terms_mapping=None):
    if terms_mapping is None:
        terms_mapping = load_terms_mapping()
    
    os.makedirs(output_dir, exist_ok=True)
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    processed_files = []
    total_replacements = {}
    
    print(f"Processing documents from {input_dir} to {output_dir}...")
    print("-" * 60)
    
    for input_file in input_path.glob("*.txt"):
        print(f"Processing: {input_file.name}")
        
        with open(input_file, 'r', encoding='utf-8') as f:
            original_content = f.read()
        
        modified_content, replacements_made = replace_terms_in_text(original_content, terms_mapping)
        
        original_name = input_file.stem
        new_filename = original_name
        for old_term, new_term in terms_mapping.items():
            if old_term.replace(" ", "_") in new_filename:
                new_filename = new_filename.replace(old_term.replace(" ", "_"), new_term.replace(" ", "_"))
        
        output_file = output_path / f"{new_filename}.txt"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(modified_content)
        
        processed_files.append({
            'original': input_file.name,
            'new': output_file.name,
            'replacements': len(replacements_made),
            'details': replacements_made
        })
        
        for original, replacement, count in replacements_made:
            if original not in total_replacements:
                total_replacements[original] = 0
            total_replacements[original] += count
        
        print(f"  -> {output_file.name} ({len(replacements_made)} unique terms replaced)")
    
    return processed_files, total_replacements

if __name__ == "__main__":
    terms_mapping = load_terms_mapping()
    print(f"Loaded {len(terms_mapping)} term mappings")
    
    processed_files, total_replacements = process_documents(terms_mapping=terms_mapping)

    print(f"Terms mapping: terms_map.json")

