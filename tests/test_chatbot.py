"""
Test Suite for BERT Chatbot
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

Unit tests for the BERT chatbot system.
"""

import unittest
import torch
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from model import BERTChatbot, BERTTokenizerWrapper
from context_manager import ContextManager, SessionManager
from utils import preprocess_text, format_conversation_for_training


class TestBERTChatbot(unittest.TestCase):
    """Test cases for BERT Chatbot model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.tokenizer = BERTTokenizerWrapper()
        self.device = torch.device("cpu")
        self.model = BERTChatbot().to(self.device)
    
    def test_model_initialization(self):
        """Test model initialization."""
        self.assertIsNotNone(self.model)
        self.assertIsNotNone(self.model.bert)
        self.assertIsNotNone(self.model.classifier)
    
    def test_tokenizer_encoding(self):
        """Test tokenizer encoding."""
        text = "Hello, how are you?"
        encoded = self.tokenizer.encode(text)
        
        self.assertIn('input_ids', encoded)
        self.assertIn('attention_mask', encoded)
        self.assertIsInstance(encoded['input_ids'], torch.Tensor)
    
    def test_model_forward(self):
        """Test model forward pass."""
        text = "Hello, how are you?"
        encoded = self.tokenizer.encode(text)
        
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        with torch.no_grad():
            logits, pooled_output = self.model(input_ids, attention_mask)
        
        self.assertIsNotNone(logits)
        self.assertIsNotNone(pooled_output)
        self.assertEqual(logits.shape[0], 1)


class TestContextManager(unittest.TestCase):
    """Test cases for Context Manager."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.context_mgr = ContextManager(context_window=3)
    
    def test_add_message(self):
        """Test adding messages."""
        self.context_mgr.add_message('user', 'Hello')
        self.assertEqual(len(self.context_mgr.conversation_history), 1)
    
    def test_get_context(self):
        """Test getting context."""
        self.context_mgr.add_message('user', 'Hello')
        self.context_mgr.add_message('bot', 'Hi there!')
        
        context = self.context_mgr.get_context()
        self.assertIn('Hello', context)
        self.assertIn('Hi there!', context)
    
    def test_context_window(self):
        """Test context window limitation."""
        for i in range(5):
            self.context_mgr.add_message('user', f'Message {i}')
        
        # Should only keep last 3 messages
        self.assertEqual(len(self.context_mgr.conversation_history), 3)
    
    def test_clear_context(self):
        """Test clearing context."""
        self.context_mgr.add_message('user', 'Hello')
        self.context_mgr.clear_context()
        self.assertEqual(len(self.context_mgr.conversation_history), 0)


class TestUtils(unittest.TestCase):
    """Test cases for utility functions."""
    
    def test_preprocess_text(self):
        """Test text preprocessing."""
        text = "Hello, World!  This is a TEST."
        processed = preprocess_text(text, lower=True)
        
        self.assertEqual(processed, "hello world this is a test")
        self.assertNotIn(',', processed)
        self.assertNotIn('!', processed)
    
    def test_format_conversation_for_training(self):
        """Test conversation formatting for training."""
        conversation = {
            'messages': [
                {'role': 'user', 'content': 'Hello'},
                {'role': 'bot', 'content': 'Hi there!'},
                {'role': 'user', 'content': 'How are you?'},
                {'role': 'bot', 'content': 'I am fine'}
            ]
        }
        
        examples = format_conversation_for_training(conversation)
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0]['input'], 'Hello')
        self.assertEqual(examples[0]['output'], 'Hi there!')


class TestSessionManager(unittest.TestCase):
    """Test cases for Session Manager."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.session_mgr = SessionManager()
    
    def test_get_session(self):
        """Test getting or creating a session."""
        session = self.session_mgr.get_session('test_session')
        self.assertIsNotNone(session)
        self.assertIsInstance(session, ContextManager)
    
    def test_multiple_sessions(self):
        """Test multiple independent sessions."""
        session1 = self.session_mgr.get_session('session1')
        session2 = self.session_mgr.get_session('session2')
        
        session1.add_message('user', 'Hello from session 1')
        session2.add_message('user', 'Hello from session 2')
        
        self.assertEqual(len(session1.conversation_history), 1)
        self.assertEqual(len(session2.conversation_history), 1)
        self.assertNotEqual(session1, session2)


if __name__ == '__main__':
    unittest.main()

