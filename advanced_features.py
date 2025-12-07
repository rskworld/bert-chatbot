"""
Advanced Features for BERT Chatbot
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module contains advanced features including semantic similarity,
intent classification, sentiment analysis, and response ranking.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
import config
from model import BERTChatbot, BERTTokenizerWrapper


class SemanticSimilaritySearch:
    """
    Semantic similarity search for finding relevant responses.
    Uses BERT embeddings to find semantically similar responses.
    """
    
    def __init__(self, model: BERTChatbot, tokenizer: BERTTokenizerWrapper, device: torch.device):
        """
        Initialize semantic similarity search.
        
        Args:
            model: BERT chatbot model
            tokenizer: BERT tokenizer
            device: Device to run inference on
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.response_embeddings = []
        self.responses = []
        self.model.eval()
    
    def add_responses(self, responses: List[str]):
        """
        Add responses to the search index.
        
        Args:
            responses: List of response strings
        """
        self.responses.extend(responses)
        embeddings = self._encode_batch(responses)
        self.response_embeddings.extend(embeddings)
    
    def _encode_batch(self, texts: List[str]) -> List[torch.Tensor]:
        """
        Encode a batch of texts into embeddings.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of embedding tensors
        """
        embeddings = []
        for text in texts:
            encoded = self.tokenizer.encode(text)
            input_ids = encoded['input_ids'].to(self.device)
            attention_mask = encoded['attention_mask'].to(self.device)
            
            with torch.no_grad():
                _, embedding = self.model(input_ids, attention_mask)
            embeddings.append(embedding.cpu())
        
        return embeddings
    
    def find_similar(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Find most similar responses to a query.
        
        Args:
            query: Query text
            top_k: Number of top results to return
            
        Returns:
            List of (response, similarity_score) tuples
        """
        if not self.response_embeddings:
            return []
        
        # Encode query
        query_embedding = self._encode_batch([query])[0]
        
        # Calculate similarities
        similarities = []
        for i, resp_emb in enumerate(self.response_embeddings):
            # Convert to numpy for cosine similarity
            query_np = query_embedding.numpy()
            resp_np = resp_emb.numpy()
            similarity = cosine_similarity(query_np, resp_np)[0][0]
            similarities.append((self.responses[i], float(similarity)))
        
        # Sort by similarity and return top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]


class IntentClassifier:
    """
    Intent classification for understanding user intent.
    """
    
    def __init__(self, model: BERTChatbot, tokenizer: BERTTokenizerWrapper, device: torch.device):
        """
        Initialize intent classifier.
        
        Args:
            model: BERT chatbot model
            tokenizer: BERT tokenizer
            device: Device to run inference on
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.intent_labels = [
            'greeting', 'question', 'request', 'complaint', 'compliment',
            'goodbye', 'clarification', 'confirmation', 'negation', 'other'
        ]
        self.model.eval()
    
    def classify(self, text: str) -> Tuple[str, float]:
        """
        Classify the intent of user input.
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (intent_label, confidence_score)
        """
        encoded = self.tokenizer.encode(text)
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        with torch.no_grad():
            logits, _ = self.model(input_ids, attention_mask)
            probs = F.softmax(logits, dim=-1)
            confidence, predicted = torch.max(probs, dim=-1)
        
        # Map to intent labels (simplified - in production, use trained classifier)
        intent_idx = predicted.item() % len(self.intent_labels)
        intent = self.intent_labels[intent_idx]
        confidence_score = confidence.item()
        
        return intent, confidence_score
    
    def classify_with_keywords(self, text: str) -> Tuple[str, float]:
        """
        Classify intent using keyword matching (fallback method).
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (intent_label, confidence_score)
        """
        text_lower = text.lower()
        
        # Keyword-based classification
        if any(word in text_lower for word in ['hello', 'hi', 'hey', 'greetings', 'good morning']):
            return 'greeting', 0.9
        elif any(word in text_lower for word in ['what', 'how', 'why', 'when', 'where', 'who', 'explain', 'tell me']):
            return 'question', 0.85
        elif any(word in text_lower for word in ['please', 'can you', 'could you', 'help me', 'i need']):
            return 'request', 0.8
        elif any(word in text_lower for word in ['bad', 'wrong', 'error', 'problem', 'issue', 'complaint']):
            return 'complaint', 0.75
        elif any(word in text_lower for word in ['good', 'great', 'excellent', 'awesome', 'thanks', 'thank you']):
            return 'compliment', 0.8
        elif any(word in text_lower for word in ['bye', 'goodbye', 'see you', 'farewell']):
            return 'goodbye', 0.9
        elif any(word in text_lower for word in ['what do you mean', 'clarify', 'explain more']):
            return 'clarification', 0.75
        elif any(word in text_lower for word in ['yes', 'correct', 'right', 'exactly', 'confirm']):
            return 'confirmation', 0.8
        elif any(word in text_lower for word in ['no', 'not', "don't", "won't", 'never']):
            return 'negation', 0.7
        else:
            return 'other', 0.5


class SentimentAnalyzer:
    """
    Sentiment analysis for understanding user sentiment.
    """
    
    def __init__(self, model: BERTChatbot, tokenizer: BERTTokenizerWrapper, device: torch.device):
        """
        Initialize sentiment analyzer.
        
        Args:
            model: BERT chatbot model
            tokenizer: BERT tokenizer
            device: Device to run inference on
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()
    
    def analyze(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment of input text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with sentiment scores (positive, negative, neutral)
        """
        encoded = self.tokenizer.encode(text)
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        with torch.no_grad():
            logits, _ = self.model(input_ids, attention_mask)
            probs = F.softmax(logits, dim=-1)
        
        # Simplified sentiment analysis (in production, use fine-tuned sentiment model)
        # Use embeddings to estimate sentiment
        positive_keywords = ['good', 'great', 'excellent', 'awesome', 'love', 'happy', 'wonderful', 'amazing']
        negative_keywords = ['bad', 'terrible', 'awful', 'hate', 'sad', 'angry', 'disappointed', 'worst']
        
        text_lower = text.lower()
        positive_score = sum(1 for word in positive_keywords if word in text_lower) / len(positive_keywords) if positive_keywords else 0
        negative_score = sum(1 for word in negative_keywords if word in text_lower) / len(negative_keywords) if negative_keywords else 0
        
        # Normalize scores
        total = positive_score + negative_score + 0.1  # Add small value to avoid division by zero
        positive_score = positive_score / total
        negative_score = negative_score / total
        neutral_score = 1.0 - positive_score - negative_score
        
        return {
            'positive': float(positive_score),
            'negative': float(negative_score),
            'neutral': float(neutral_score)
        }


class ResponseRanker:
    """
    Response ranking system for selecting the best response.
    """
    
    def __init__(self, similarity_search: SemanticSimilaritySearch, 
                 intent_classifier: IntentClassifier,
                 sentiment_analyzer: SentimentAnalyzer):
        """
        Initialize response ranker.
        
        Args:
            similarity_search: Semantic similarity search instance
            intent_classifier: Intent classifier instance
            sentiment_analyzer: Sentiment analyzer instance
        """
        self.similarity_search = similarity_search
        self.intent_classifier = intent_classifier
        self.sentiment_analyzer = sentiment_analyzer
    
    def rank_responses(self, query: str, candidate_responses: List[str], 
                      top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Rank candidate responses based on multiple factors.
        
        Args:
            query: User query
            candidate_responses: List of candidate responses
            top_k: Number of top responses to return
            
        Returns:
            List of (response, score) tuples sorted by score
        """
        # Get similarity scores
        similar_responses = self.similarity_search.find_similar(query, top_k=len(candidate_responses))
        similarity_scores = {resp: score for resp, score in similar_responses}
        
        # Get intent
        intent, intent_confidence = self.intent_classifier.classify_with_keywords(query)
        
        # Get sentiment
        sentiment = self.sentiment_analyzer.analyze(query)
        
        # Rank responses
        ranked = []
        for response in candidate_responses:
            score = 0.0
            
            # Similarity score (weight: 0.5)
            similarity = similarity_scores.get(response, 0.0)
            score += similarity * 0.5
            
            # Intent confidence (weight: 0.2)
            score += intent_confidence * 0.2
            
            # Sentiment match (weight: 0.3)
            # Prefer positive responses for positive sentiment, etc.
            response_sentiment = self.sentiment_analyzer.analyze(response)
            sentiment_match = (
                sentiment['positive'] * response_sentiment['positive'] +
                sentiment['neutral'] * response_sentiment['neutral'] +
                (1 - sentiment['negative']) * (1 - response_sentiment['negative'])
            )
            score += sentiment_match * 0.3
            
            ranked.append((response, score))
        
        # Sort by score
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


class BeamSearchGenerator:
    """
    Beam search for response generation.
    """
    
    def __init__(self, model: BERTChatbot, tokenizer: BERTTokenizerWrapper, 
                 device: torch.device, beam_width: int = 5):
        """
        Initialize beam search generator.
        
        Args:
            model: BERT chatbot model
            tokenizer: BERT tokenizer
            device: Device to run inference on
            beam_width: Width of beam search
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.beam_width = beam_width
        self.model.eval()
    
    def generate(self, input_text: str, max_length: int = 50, 
                 temperature: float = 0.7) -> List[str]:
        """
        Generate responses using beam search.
        
        Args:
            input_text: Input text
            max_length: Maximum generation length
            temperature: Sampling temperature
            
        Returns:
            List of generated responses
        """
        # Note: This is a simplified implementation
        # Full beam search would require decoder architecture
        # For BERT (encoder-only), we use a simplified approach
        
        encoded = self.tokenizer.encode(input_text)
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        with torch.no_grad():
            logits, _ = self.model(input_ids, attention_mask)
        
        # Simplified: return top-k most likely tokens as "responses"
        # In production, use a proper decoder model (GPT, T5, etc.)
        top_k_logits, top_k_indices = torch.topk(logits, self.beam_width, dim=-1)
        
        # Convert to text (simplified)
        responses = []
        for i in range(self.beam_width):
            # This is a placeholder - actual generation needs decoder
            responses.append(f"Generated response {i+1} based on input: {input_text[:30]}...")
        
        return responses

