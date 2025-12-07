"""
Utility Functions for BERT Chatbot
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module contains utility functions for data processing, evaluation, and helpers.
"""

import json
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
import re
import config

# Download NLTK data if not already downloaded
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


def load_conversations(file_path: Path) -> List[Dict]:
    """
    Load conversations from JSON file.
    
    Args:
        file_path: Path to the conversations JSON file
        
    Returns:
        List of conversation dictionaries
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def save_conversations(data: List[Dict], file_path: Path):
    """
    Save conversations to JSON file.
    
    Args:
        data: List of conversation dictionaries
        file_path: Path to save the file
    """
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def split_data(data: List[Dict], train_split: float = 0.8, val_split: float = 0.1) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Split data into train, validation, and test sets.
    
    Args:
        data: List of conversation dictionaries
        train_split: Proportion of data for training
        val_split: Proportion of data for validation
        
    Returns:
        Tuple of (train_data, val_data, test_data)
    """
    np.random.seed(42)
    np.random.shuffle(data)
    
    n = len(data)
    train_end = int(n * train_split)
    val_end = train_end + int(n * val_split)
    
    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]
    
    return train_data, val_data, test_data


def preprocess_text(text: str, lower: bool = True, remove_stopwords: bool = False) -> str:
    """
    Preprocess text for NLP tasks.
    
    Args:
        text: Input text
        lower: Whether to convert to lowercase
        remove_stopwords: Whether to remove stopwords
        
    Returns:
        Preprocessed text
    """
    if lower:
        text = text.lower()
    
    # Remove special characters but keep spaces
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    if remove_stopwords:
        stop_words = set(stopwords.words('english'))
        tokens = word_tokenize(text)
        text = ' '.join([token for token in tokens if token not in stop_words])
    
    return text


def calculate_bleu_score(reference: str, candidate: str) -> float:
    """
    Calculate BLEU score for response evaluation.
    
    Args:
        reference: Reference response
        candidate: Candidate response
        
    Returns:
        BLEU score
    """
    from nltk.translate.bleu_score import sentence_bleu
    
    reference_tokens = word_tokenize(reference.lower())
    candidate_tokens = word_tokenize(candidate.lower())
    
    # Simple BLEU score calculation
    score = sentence_bleu([reference_tokens], candidate_tokens)
    return score


def format_conversation_for_training(conversation: Dict) -> List[Dict]:
    """
    Format conversation data for training.
    
    Args:
        conversation: Conversation dictionary
        
    Returns:
        List of training examples
    """
    examples = []
    messages = conversation.get('messages', [])
    
    for i in range(len(messages) - 1):
        if messages[i]['role'] == 'user' and messages[i + 1]['role'] == 'bot':
            examples.append({
                'input': messages[i]['content'],
                'output': messages[i + 1]['content'],
                'context': [msg['content'] for msg in messages[max(0, i - config.CONTEXT_WINDOW):i]]
            })
    
    return examples


def create_example_conversations() -> List[Dict]:
    """
    Create example conversation data for demonstration.
    
    Returns:
        List of example conversations
    """
    return [
        {
            "id": 1,
            "messages": [
                {"role": "user", "content": "Hello, how are you?"},
                {"role": "bot", "content": "Hello! I'm doing well, thank you for asking. How can I help you today?"},
                {"role": "user", "content": "What is machine learning?"},
                {"role": "bot", "content": "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed."},
                {"role": "user", "content": "Can you explain deep learning?"},
                {"role": "bot", "content": "Deep learning is a subset of machine learning that uses neural networks with multiple layers (hence 'deep') to learn complex patterns in data."}
            ]
        },
        {
            "id": 2,
            "messages": [
                {"role": "user", "content": "What is Python?"},
                {"role": "bot", "content": "Python is a high-level, interpreted programming language known for its simplicity and readability. It's widely used in data science, web development, and AI."},
                {"role": "user", "content": "What are its main features?"},
                {"role": "bot", "content": "Python's main features include easy-to-read syntax, dynamic typing, extensive standard library, and strong community support. It's also cross-platform and open-source."}
            ]
        },
        {
            "id": 3,
            "messages": [
                {"role": "user", "content": "Tell me about BERT"},
                {"role": "bot", "content": "BERT (Bidirectional Encoder Representations from Transformers) is a transformer-based model developed by Google. It reads text bidirectionally, making it excellent for understanding context."},
                {"role": "user", "content": "How does it work?"},
                {"role": "bot", "content": "BERT uses a transformer architecture with attention mechanisms. It's pre-trained on large text corpora using masked language modeling and next sentence prediction tasks, then fine-tuned for specific applications."}
            ]
        }
    ]


def save_example_data():
    """Save example conversation data to file."""
    examples = create_example_conversations()
    save_conversations(examples, config.CONVERSATIONS_FILE)
    print(f"Example data saved to {config.CONVERSATIONS_FILE}")


def load_training_data() -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Load and split training data.
    
    Returns:
        Tuple of (train_data, val_data, test_data)
    """
    if not config.CONVERSATIONS_FILE.exists():
        print("Creating example data...")
        save_example_data()
    
    data = load_conversations(config.CONVERSATIONS_FILE)
    train_data, val_data, test_data = split_data(data)
    
    return train_data, val_data, test_data

