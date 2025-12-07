"""
Data Augmentation Utilities for BERT Chatbot
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module provides data augmentation techniques for training data.
"""

import random
import json
from typing import List, Dict
from pathlib import Path
import config
from utils import load_conversations, save_conversations


class DataAugmenter:
    """
    Data augmentation for conversation datasets.
    """
    
    def __init__(self):
        """Initialize data augmenter."""
        # Synonym replacements (simplified - in production use WordNet or embeddings)
        self.synonyms = {
            'hello': ['hi', 'hey', 'greetings', 'good morning', 'good afternoon'],
            'goodbye': ['bye', 'see you', 'farewell', 'later', 'take care'],
            'thank you': ['thanks', 'thank you very much', 'appreciate it'],
            'please': ['kindly', 'if you could', 'would you'],
            'help': ['assist', 'aid', 'support'],
            'explain': ['describe', 'clarify', 'elaborate', 'tell me about'],
            'what': ['can you tell me', 'i want to know', 'inform me about'],
            'how': ['in what way', 'by what means', 'what is the process']
        }
    
    def synonym_replacement(self, text: str, num_replacements: int = 1) -> str:
        """
        Replace words with synonyms.
        
        Args:
            text: Input text
            num_replacements: Number of replacements
            
        Returns:
            Augmented text
        """
        words = text.split()
        augmented = words.copy()
        
        for _ in range(num_replacements):
            for i, word in enumerate(augmented):
                word_lower = word.lower().rstrip('.,!?;:')
                if word_lower in self.synonyms:
                    synonym = random.choice(self.synonyms[word_lower])
                    # Preserve punctuation
                    if word[-1] in '.,!?;:':
                        augmented[i] = synonym + word[-1]
                    else:
                        augmented[i] = synonym
                    break
        
        return ' '.join(augmented)
    
    def back_translation_style(self, text: str) -> str:
        """
        Simulate back-translation by paraphrasing (simplified).
        
        Args:
            text: Input text
            
        Returns:
            Paraphrased text
        """
        # Simple paraphrasing rules
        paraphrases = {
            'what is': 'can you explain what',
            'tell me': 'i would like to know',
            'how does': 'what is the mechanism of',
            'why': 'what is the reason for'
        }
        
        result = text.lower()
        for original, paraphrase in paraphrases.items():
            if original in result:
                result = result.replace(original, paraphrase)
                break
        
        return result.capitalize()
    
    def add_noise(self, text: str, noise_prob: float = 0.1) -> str:
        """
        Add random noise to text (typos, etc.).
        
        Args:
            text: Input text
            noise_prob: Probability of adding noise to each character
            
        Returns:
            Text with noise
        """
        chars = list(text)
        for i in range(len(chars)):
            if random.random() < noise_prob and chars[i].isalpha():
                # Random character replacement (simplified)
                if random.random() < 0.5:
                    chars[i] = chars[i].swapcase()
        
        return ''.join(chars)
    
    def augment_conversation(self, conversation: Dict, methods: List[str] = None) -> List[Dict]:
        """
        Augment a conversation using various methods.
        
        Args:
            conversation: Original conversation dictionary
            methods: List of augmentation methods to use
            
        Returns:
            List of augmented conversations
        """
        if methods is None:
            methods = ['synonym', 'paraphrase']
        
        augmented = []
        
        for method in methods:
            new_conv = {
                'id': conversation['id'] * 1000 + len(augmented),  # Unique ID
                'messages': []
            }
            
            for msg in conversation['messages']:
                new_msg = msg.copy()
                if msg['role'] == 'user':
                    if 'synonym' in method:
                        new_msg['content'] = self.synonym_replacement(msg['content'])
                    elif 'paraphrase' in method:
                        new_msg['content'] = self.back_translation_style(msg['content'])
                    elif 'noise' in method:
                        new_msg['content'] = self.add_noise(msg['content'])
                
                new_conv['messages'].append(new_msg)
            
            augmented.append(new_conv)
        
        return augmented
    
    def augment_dataset(self, input_file: Path, output_file: Path, 
                       augmentation_factor: int = 2):
        """
        Augment an entire dataset.
        
        Args:
            input_file: Path to input conversations file
            output_file: Path to output augmented file
            augmentation_factor: Number of augmented versions per conversation
        """
        conversations = load_conversations(input_file)
        augmented_conversations = []
        
        # Add original conversations
        augmented_conversations.extend(conversations)
        
        # Add augmented versions
        for conv in conversations:
            methods = random.sample(['synonym', 'paraphrase'], 
                                  min(augmentation_factor, 2))
            augmented = self.augment_conversation(conv, methods)
            augmented_conversations.extend(augmented)
        
        save_conversations(augmented_conversations, output_file)
        print(f"Augmented dataset: {len(conversations)} -> {len(augmented_conversations)} conversations")
        return augmented_conversations


def main():
    """Main function for data augmentation."""
    augmenter = DataAugmenter()
    
    input_file = config.CONVERSATIONS_FILE
    output_file = config.DATA_DIR / "conversations_augmented.json"
    
    print("Starting data augmentation...")
    augmenter.augment_dataset(input_file, output_file, augmentation_factor=2)
    print(f"Augmented data saved to {output_file}")


if __name__ == "__main__":
    main()

