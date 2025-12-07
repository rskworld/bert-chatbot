"""
BERT Chatbot Inference Script
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This script provides an interactive chatbot interface using the fine-tuned BERT model.
"""

import torch
import argparse
from pathlib import Path
import config
from model import BERTChatbot, BERTTokenizerWrapper
from context_manager import ContextManager, SessionManager
from utils import preprocess_text, load_conversations
from advanced_features import SemanticSimilaritySearch, IntentClassifier, SentimentAnalyzer, ResponseRanker
from logger_config import chatbot_logger
import random


class BERTChatbotInterface:
    """
    Interactive chatbot interface using BERT model.
    """
    
    def __init__(self, model_path: str = None, device: str = None):
        """
        Initialize the chatbot interface.
        
        Args:
            model_path: Path to the trained model checkpoint
            device: Device to run inference on
        """
        self.device = torch.device(device or config.DEVICE if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Initialize tokenizer
        self.tokenizer = BERTTokenizerWrapper()
        
        # Initialize model
        self.model = BERTChatbot().to(self.device)
        
        # Load model if path provided
        if model_path and Path(model_path).exists():
            print(f"Loading model from {model_path}...")
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print("Model loaded successfully!")
        else:
            print("Using pre-trained BERT model (not fine-tuned)")
        
        self.model.eval()
        
        # Initialize context manager
        self.context_manager = ContextManager()
        self.session_manager = SessionManager()
        
        # Initialize advanced features
        self.similarity_search = SemanticSimilaritySearch(self.model, self.tokenizer, self.device)
        self.intent_classifier = IntentClassifier(self.model, self.tokenizer, self.device)
        self.sentiment_analyzer = SentimentAnalyzer(self.model, self.tokenizer, self.device)
        self.response_ranker = ResponseRanker(
            self.similarity_search, 
            self.intent_classifier, 
            self.sentiment_analyzer
        )
        
        # Load response database for similarity search
        try:
            conversations = load_conversations(config.CONVERSATIONS_FILE)
            responses = []
            for conv in conversations:
                for msg in conv.get('messages', []):
                    if msg['role'] == 'bot':
                        responses.append(msg['content'])
            self.similarity_search.add_responses(responses)
            chatbot_logger.info(f"Loaded {len(responses)} responses for similarity search")
        except Exception as e:
            chatbot_logger.warning(f"Could not load responses: {e}")
        
        # Default responses (fallback)
        self.default_responses = [
            "I understand. Can you tell me more?",
            "That's interesting. How can I help you further?",
            "I see. What would you like to know?",
            "Thank you for sharing that. Is there anything else?",
            "I'm here to help. What else can I assist you with?"
        ]
    
    def generate_response(self, user_input: str, session_id: str = "default") -> str:
        """
        Generate a response to user input.
        
        Args:
            user_input: User's input message
            session_id: Session identifier
            
        Returns:
            Generated response
        """
        # Get session context
        context_mgr = self.session_manager.get_session(session_id)
        
        # Preprocess input
        processed_input = preprocess_text(user_input, lower=True, remove_stopwords=False)
        
        # Get context for BERT
        context_text = context_mgr.get_context_for_bert(processed_input)
        
        # Tokenize input
        encoded = self.tokenizer.encode(
            context_text,
            max_length=config.MAX_LENGTH,
            padding='max_length',
            truncation=True
        )
        
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Generate response
        with torch.no_grad():
            logits, embeddings = self.model(input_ids, attention_mask)
            
            # For now, use a simple response selection based on embeddings
            # In a full implementation, you'd use response generation with beam search
            response = self._select_response(embeddings, processed_input)
        
        # Add to context
        context_mgr.add_message('user', user_input, session_id)
        context_mgr.add_message('bot', response, session_id)
        
        return response
    
    def _select_response(self, embeddings: torch.Tensor, user_input: str) -> str:
        """
        Select or generate a response using advanced features.
        
        Uses semantic similarity search, intent classification, and sentiment analysis
        to select the most appropriate response.
        
        Args:
            embeddings: Encoded input embeddings
            user_input: User's input text
            
        Returns:
            Selected response
        """
        # Try semantic similarity search first
        similar_responses = self.similarity_search.find_similar(user_input, top_k=5)
        
        if similar_responses and similar_responses[0][1] > 0.5:  # Good similarity threshold
            # Get candidate responses
            candidates = [resp for resp, _ in similar_responses]
            
            # Rank responses using advanced features
            ranked = self.response_ranker.rank_responses(user_input, candidates, top_k=1)
            
            if ranked:
                return ranked[0][0]
        
        # Fallback to keyword-based selection
        user_lower = user_input.lower()
        
        # Greeting responses
        if any(word in user_lower for word in ['hello', 'hi', 'hey', 'greetings']):
            return "Hello! How can I assist you today?"
        
        # Question about AI/ML
        if any(word in user_lower for word in ['machine learning', 'ml', 'ai', 'artificial intelligence']):
            return "Machine learning is a subset of artificial intelligence that enables systems to learn from data without explicit programming. How can I help you learn more about it?"
        
        # Question about BERT
        if 'bert' in user_lower:
            return "BERT (Bidirectional Encoder Representations from Transformers) is a transformer-based model that reads text bidirectionally, making it excellent for understanding context in conversations."
        
        # Question about Python
        if 'python' in user_lower:
            return "Python is a high-level programming language known for its simplicity and readability. It's widely used in data science, web development, and AI applications."
        
        # Question about deep learning
        if any(word in user_lower for word in ['deep learning', 'neural network', 'neural']):
            return "Deep learning uses neural networks with multiple layers to learn complex patterns in data. It's particularly powerful for tasks like image recognition and natural language processing."
        
        # Default response
        return random.choice(self.default_responses)
    
    def get_intent(self, user_input: str) -> tuple:
        """
        Get intent classification for user input.
        
        Args:
            user_input: User's input text
            
        Returns:
            Tuple of (intent, confidence)
        """
        return self.intent_classifier.classify_with_keywords(user_input)
    
    def get_sentiment(self, user_input: str) -> dict:
        """
        Get sentiment analysis for user input.
        
        Args:
            user_input: User's input text
            
        Returns:
            Dictionary with sentiment scores
        """
        return self.sentiment_analyzer.analyze(user_input)
    
    def chat(self, session_id: str = "default"):
        """
        Start an interactive chat session.
        
        Args:
            session_id: Session identifier
        """
        print("\n" + "="*60)
        print("BERT Chatbot - Interactive Mode")
        print("Type 'quit', 'exit', or 'bye' to end the conversation")
        print("Type 'clear' to clear conversation context")
        print("Type 'intent' to see intent classification")
        print("Type 'sentiment' to see sentiment analysis")
        print("="*60 + "\n")
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                # Check for exit commands
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("Bot: Goodbye! Have a great day!")
                    break
                
                # Check for clear command
                if user_input.lower() == 'clear':
                    self.session_manager.clear_session(session_id)
                    print("Bot: Conversation context cleared.")
                    continue
                
                # Get session context
                context_mgr = self.session_manager.get_session(session_id)
                
                # Check for intent command
                if user_input.lower() == 'intent':
                    if context_mgr.has_context():
                        last_user_msg = context_mgr.get_recent_messages(1)
                        if last_user_msg and last_user_msg[0]['role'] == 'user':
                            intent, confidence = self.get_intent(last_user_msg[0]['message'])
                            print(f"Bot: Intent: {intent} (confidence: {confidence:.2f})\n")
                        else:
                            print("Bot: No previous user message to analyze.\n")
                    else:
                        print("Bot: No conversation context available.\n")
                    continue
                
                # Check for sentiment command
                if user_input.lower() == 'sentiment':
                    if context_mgr.has_context():
                        last_user_msg = context_mgr.get_recent_messages(1)
                        if last_user_msg and last_user_msg[0]['role'] == 'user':
                            sentiment = self.get_sentiment(last_user_msg[0]['message'])
                            print(f"Bot: Sentiment - Positive: {sentiment['positive']:.2f}, "
                                  f"Negative: {sentiment['negative']:.2f}, "
                                  f"Neutral: {sentiment['neutral']:.2f}\n")
                        else:
                            print("Bot: No previous user message to analyze.\n")
                    else:
                        print("Bot: No conversation context available.\n")
                    continue
                
                # Generate and display response
                response = self.generate_response(user_input, session_id)
                print(f"Bot: {response}\n")
                
            except KeyboardInterrupt:
                print("\n\nBot: Goodbye! Have a great day!")
                break
            except Exception as e:
                print(f"Error: {e}")
                print("Please try again.\n")


def main():
    """Main function for chatbot interface."""
    parser = argparse.ArgumentParser(description="BERT Chatbot Interface")
    parser.add_argument("--model_path", type=str, default=None,
                       help="Path to trained model checkpoint")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to run inference on (cuda/cpu)")
    parser.add_argument("--session_id", type=str, default="default",
                       help="Session identifier")
    
    args = parser.parse_args()
    
    # Initialize chatbot
    chatbot = BERTChatbotInterface(model_path=args.model_path, device=args.device)
    
    # Start chat
    chatbot.chat(session_id=args.session_id)


if __name__ == "__main__":
    main()

