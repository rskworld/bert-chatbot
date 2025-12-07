"""
REST API Server for BERT Chatbot
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module provides a REST API endpoint for the chatbot.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from typing import Dict, Optional
import logging
from datetime import datetime
import config
from chatbot import BERTChatbotInterface
from advanced_features import SemanticSimilaritySearch, IntentClassifier, SentimentAnalyzer, ResponseRanker
from evaluation import ChatbotEvaluator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOG_DIR / 'api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Initialize chatbot and advanced features
device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
chatbot = BERTChatbotInterface(device=device)
similarity_search = SemanticSimilaritySearch(chatbot.model, chatbot.tokenizer, device)
intent_classifier = IntentClassifier(chatbot.model, chatbot.tokenizer, device)
sentiment_analyzer = SentimentAnalyzer(chatbot.model, chatbot.tokenizer, device)
response_ranker = ResponseRanker(similarity_search, intent_classifier, sentiment_analyzer)
evaluator = ChatbotEvaluator()

# Load response database for similarity search
try:
    from utils import load_conversations
    conversations = load_conversations(config.CONVERSATIONS_FILE)
    responses = []
    for conv in conversations:
        for msg in conv.get('messages', []):
            if msg['role'] == 'bot':
                responses.append(msg['content'])
    similarity_search.add_responses(responses)
    logger.info(f"Loaded {len(responses)} responses for similarity search")
except Exception as e:
    logger.warning(f"Could not load responses: {e}")


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'service': 'BERT Chatbot API',
        'timestamp': datetime.now().isoformat()
    })


@app.route('/chat', methods=['POST'])
def chat():
    """
    Main chat endpoint.
    
    Request body:
    {
        "message": "user message",
        "session_id": "optional session id"
    }
    
    Response:
    {
        "response": "bot response",
        "session_id": "session id",
        "intent": "detected intent",
        "sentiment": {"positive": 0.5, "negative": 0.2, "neutral": 0.3}
    }
    """
    try:
        data = request.get_json()
        message = data.get('message', '')
        session_id = data.get('session_id', 'default')
        
        if not message:
            return jsonify({'error': 'Message is required'}), 400
        
        # Generate response
        response = chatbot.generate_response(message, session_id)
        
        # Get intent and sentiment
        intent, intent_confidence = intent_classifier.classify_with_keywords(message)
        sentiment = sentiment_analyzer.analyze(message)
        
        logger.info(f"Chat request - Session: {session_id}, Message: {message[:50]}")
        
        return jsonify({
            'response': response,
            'session_id': session_id,
            'intent': intent,
            'intent_confidence': intent_confidence,
            'sentiment': sentiment,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/intent', methods=['POST'])
def classify_intent():
    """
    Intent classification endpoint.
    
    Request body:
    {
        "message": "user message"
    }
    """
    try:
        data = request.get_json()
        message = data.get('message', '')
        
        if not message:
            return jsonify({'error': 'Message is required'}), 400
        
        intent, confidence = intent_classifier.classify_with_keywords(message)
        
        return jsonify({
            'intent': intent,
            'confidence': confidence,
            'message': message
        })
    
    except Exception as e:
        logger.error(f"Error in intent endpoint: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/sentiment', methods=['POST'])
def analyze_sentiment():
    """
    Sentiment analysis endpoint.
    
    Request body:
    {
        "message": "user message"
    }
    """
    try:
        data = request.get_json()
        message = data.get('message', '')
        
        if not message:
            return jsonify({'error': 'Message is required'}), 400
        
        sentiment = sentiment_analyzer.analyze(message)
        
        return jsonify({
            'sentiment': sentiment,
            'message': message
        })
    
    except Exception as e:
        logger.error(f"Error in sentiment endpoint: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/similar', methods=['POST'])
def find_similar():
    """
    Find similar responses endpoint.
    
    Request body:
    {
        "query": "search query",
        "top_k": 5
    }
    """
    try:
        data = request.get_json()
        query = data.get('query', '')
        top_k = data.get('top_k', 5)
        
        if not query:
            return jsonify({'error': 'Query is required'}), 400
        
        similar = similarity_search.find_similar(query, top_k=top_k)
        
        return jsonify({
            'query': query,
            'results': [{'response': resp, 'score': score} for resp, score in similar]
        })
    
    except Exception as e:
        logger.error(f"Error in similar endpoint: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/evaluate', methods=['POST'])
def evaluate():
    """
    Evaluate response quality endpoint.
    
    Request body:
    {
        "reference": "reference response",
        "candidate": "candidate response"
    }
    """
    try:
        data = request.get_json()
        reference = data.get('reference', '')
        candidate = data.get('candidate', '')
        
        if not reference or not candidate:
            return jsonify({'error': 'Both reference and candidate are required'}), 400
        
        scores = evaluator.evaluate_response(reference, candidate)
        
        return jsonify({
            'scores': scores,
            'reference': reference,
            'candidate': candidate
        })
    
    except Exception as e:
        logger.error(f"Error in evaluate endpoint: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/context/<session_id>', methods=['GET'])
def get_context(session_id: str):
    """
    Get conversation context for a session.
    
    Args:
        session_id: Session identifier
    """
    try:
        context_mgr = chatbot.session_manager.get_session(session_id)
        context = context_mgr.get_context(format_type='list')
        
        return jsonify({
            'session_id': session_id,
            'context': context,
            'context_length': len(context)
        })
    
    except Exception as e:
        logger.error(f"Error in context endpoint: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/context/<session_id>', methods=['DELETE'])
def clear_context(session_id: str):
    """
    Clear conversation context for a session.
    
    Args:
        session_id: Session identifier
    """
    try:
        chatbot.session_manager.clear_session(session_id)
        
        return jsonify({
            'message': f'Context cleared for session {session_id}',
            'session_id': session_id
        })
    
    except Exception as e:
        logger.error(f"Error clearing context: {e}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    logger.info("Starting BERT Chatbot API server...")
    logger.info(f"Device: {device}")
    app.run(host='0.0.0.0', port=5000, debug=True)

