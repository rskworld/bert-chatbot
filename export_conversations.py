"""
Export Conversations to Various Formats
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module exports conversations to various formats (CSV, TXT, etc.).
"""

import json
import csv
from pathlib import Path
from typing import List, Dict
import config
from utils import load_conversations


class ConversationExporter:
    """
    Export conversations to various formats.
    """
    
    def __init__(self, conversations_file: Path = None):
        """
        Initialize the exporter.
        
        Args:
            conversations_file: Path to conversations JSON file
        """
        self.conversations_file = conversations_file or config.CONVERSATIONS_FILE
        self.conversations = load_conversations(self.conversations_file)
    
    def export_to_csv(self, output_file: Path):
        """
        Export conversations to CSV format.
        
        Args:
            output_file: Path to output CSV file
        """
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Conversation ID', 'Message Index', 'Role', 'Content'])
            
            for conv in self.conversations:
                conv_id = conv.get('id', '')
                messages = conv.get('messages', [])
                
                for idx, msg in enumerate(messages):
                    writer.writerow([
                        conv_id,
                        idx,
                        msg.get('role', ''),
                        msg.get('content', '')
                    ])
        
        print(f"Exported {len(self.conversations)} conversations to {output_file}")
    
    def export_to_txt(self, output_file: Path):
        """
        Export conversations to plain text format.
        
        Args:
            output_file: Path to output TXT file
        """
        with open(output_file, 'w', encoding='utf-8') as f:
            for conv in self.conversations:
                conv_id = conv.get('id', '')
                f.write(f"\n{'='*60}\n")
                f.write(f"Conversation ID: {conv_id}\n")
                f.write(f"{'='*60}\n\n")
                
                messages = conv.get('messages', [])
                for msg in messages:
                    role = msg.get('role', '').upper()
                    content = msg.get('content', '')
                    f.write(f"{role}: {content}\n\n")
        
        print(f"Exported {len(self.conversations)} conversations to {output_file}")
    
    def export_to_training_format(self, output_file: Path):
        """
        Export to training format (input-output pairs).
        
        Args:
            output_file: Path to output file
        """
        training_pairs = []
        
        for conv in self.conversations:
            messages = conv.get('messages', [])
            for i in range(len(messages) - 1):
                if messages[i]['role'] == 'user' and messages[i + 1]['role'] == 'bot':
                    training_pairs.append({
                        'input': messages[i]['content'],
                        'output': messages[i + 1]['content']
                    })
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(training_pairs, f, indent=2, ensure_ascii=False)
        
        print(f"Exported {len(training_pairs)} training pairs to {output_file}")
    
    def export_all_formats(self, output_dir: Path = None):
        """
        Export to all available formats.
        
        Args:
            output_dir: Output directory (defaults to data directory)
        """
        if output_dir is None:
            output_dir = config.DATA_DIR
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self.export_to_csv(output_dir / "conversations.csv")
        self.export_to_txt(output_dir / "conversations.txt")
        self.export_to_training_format(output_dir / "training_pairs.json")
        
        print(f"\nAll exports completed to {output_dir}")


def main():
    """Main function."""
    exporter = ConversationExporter()
    exporter.export_all_formats()


if __name__ == "__main__":
    main()

