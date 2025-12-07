"""
Conversation Statistics and Analytics
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module provides statistics and analytics for conversation datasets.
"""

import json
from pathlib import Path
from typing import Dict, List
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import config
from utils import load_conversations


class ConversationAnalyzer:
    """
    Analyzer for conversation datasets.
    """
    
    def __init__(self, conversations_file: Path = None):
        """
        Initialize the analyzer.
        
        Args:
            conversations_file: Path to conversations JSON file
        """
        self.conversations_file = conversations_file or config.CONVERSATIONS_FILE
        self.conversations = load_conversations(self.conversations_file)
    
    def get_basic_stats(self) -> Dict:
        """
        Get basic statistics about the dataset.
        
        Returns:
            Dictionary with statistics
        """
        total_conversations = len(self.conversations)
        total_messages = 0
        user_messages = 0
        bot_messages = 0
        total_words = 0
        conversation_lengths = []
        
        for conv in self.conversations:
            messages = conv.get('messages', [])
            total_messages += len(messages)
            conversation_lengths.append(len(messages))
            
            for msg in messages:
                content = msg.get('content', '')
                words = len(content.split())
                total_words += words
                
                if msg.get('role') == 'user':
                    user_messages += 1
                elif msg.get('role') == 'bot':
                    bot_messages += 1
        
        avg_conversation_length = sum(conversation_lengths) / len(conversation_lengths) if conversation_lengths else 0
        avg_message_length = total_words / total_messages if total_messages > 0 else 0
        
        return {
            'total_conversations': total_conversations,
            'total_messages': total_messages,
            'user_messages': user_messages,
            'bot_messages': bot_messages,
            'total_words': total_words,
            'avg_conversation_length': round(avg_conversation_length, 2),
            'avg_message_length': round(avg_message_length, 2),
            'min_conversation_length': min(conversation_lengths) if conversation_lengths else 0,
            'max_conversation_length': max(conversation_lengths) if conversation_lengths else 0
        }
    
    def get_word_frequency(self, top_n: int = 20) -> List[tuple]:
        """
        Get most frequent words in conversations.
        
        Args:
            top_n: Number of top words to return
            
        Returns:
            List of (word, frequency) tuples
        """
        all_words = []
        
        for conv in self.conversations:
            for msg in conv.get('messages', []):
                content = msg.get('content', '').lower()
                words = content.split()
                all_words.extend(words)
        
        word_freq = Counter(all_words)
        return word_freq.most_common(top_n)
    
    def get_topic_distribution(self) -> Dict[str, int]:
        """
        Analyze topic distribution based on keywords.
        
        Returns:
            Dictionary with topic counts
        """
        topics = {
            'machine_learning': 0,
            'deep_learning': 0,
            'nlp': 0,
            'bert': 0,
            'python': 0,
            'pytorch': 0,
            'transformer': 0,
            'general': 0
        }
        
        keywords = {
            'machine_learning': ['machine learning', 'ml', 'ai', 'artificial intelligence'],
            'deep_learning': ['deep learning', 'neural network', 'neural'],
            'nlp': ['nlp', 'natural language', 'language processing'],
            'bert': ['bert', 'bidirectional'],
            'python': ['python', 'programming'],
            'pytorch': ['pytorch', 'torch'],
            'transformer': ['transformer', 'attention', 'encoder']
        }
        
        for conv in self.conversations:
            found_topic = False
            all_text = ' '.join([msg.get('content', '').lower() for msg in conv.get('messages', [])])
            
            for topic, topic_keywords in keywords.items():
                if any(keyword in all_text for keyword in topic_keywords):
                    topics[topic] += 1
                    found_topic = True
                    break
            
            if not found_topic:
                topics['general'] += 1
        
        return topics
    
    def print_statistics(self):
        """Print formatted statistics."""
        stats = self.get_basic_stats()
        
        print("=" * 60)
        print("CONVERSATION DATASET STATISTICS")
        print("=" * 60)
        print(f"Total Conversations: {stats['total_conversations']}")
        print(f"Total Messages: {stats['total_messages']}")
        print(f"  - User Messages: {stats['user_messages']}")
        print(f"  - Bot Messages: {stats['bot_messages']}")
        print(f"Total Words: {stats['total_words']:,}")
        print(f"Average Conversation Length: {stats['avg_conversation_length']} messages")
        print(f"Average Message Length: {stats['avg_message_length']} words")
        print(f"Conversation Length Range: {stats['min_conversation_length']} - {stats['max_conversation_length']} messages")
        print("=" * 60)
        
        print("\nTOP 20 MOST FREQUENT WORDS:")
        print("-" * 60)
        word_freq = self.get_word_frequency(20)
        for word, freq in word_freq:
            print(f"{word:20s} : {freq:4d}")
        
        print("\nTOPIC DISTRIBUTION:")
        print("-" * 60)
        topics = self.get_topic_distribution()
        for topic, count in topics.items():
            if count > 0:
                print(f"{topic.replace('_', ' ').title():20s} : {count:3d} conversations")
        print("=" * 60)
    
    def export_statistics(self, output_file: Path):
        """
        Export statistics to JSON file.
        
        Args:
            output_file: Path to output file
        """
        stats = self.get_basic_stats()
        stats['word_frequency'] = dict(self.get_word_frequency(50))
        stats['topic_distribution'] = self.get_topic_distribution()
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        print(f"Statistics exported to {output_file}")


def main():
    """Main function."""
    analyzer = ConversationAnalyzer()
    analyzer.print_statistics()
    
    # Export statistics
    output_file = config.DATA_DIR / "conversation_stats.json"
    analyzer.export_statistics(output_file)


if __name__ == "__main__":
    main()

