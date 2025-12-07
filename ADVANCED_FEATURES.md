# Advanced Features Documentation

<!--
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277
-->

This document describes the advanced features available in the BERT Chatbot project.

## Table of Contents

1. [Semantic Similarity Search](#semantic-similarity-search)
2. [Intent Classification](#intent-classification)
3. [Sentiment Analysis](#sentiment-analysis)
4. [Response Ranking](#response-ranking)
5. [Beam Search Generation](#beam-search-generation)
6. [Evaluation Metrics](#evaluation-metrics)
7. [Data Augmentation](#data-augmentation)
8. [REST API](#rest-api)
9. [Logging System](#logging-system)

## Semantic Similarity Search

Uses BERT embeddings to find semantically similar responses from a database.

**Usage:**
```python
from advanced_features import SemanticSimilaritySearch
from model import BERTChatbot, BERTTokenizerWrapper

similarity_search = SemanticSimilaritySearch(model, tokenizer, device)
similarity_search.add_responses(response_list)
similar_responses = similarity_search.find_similar(query, top_k=5)
```

## Intent Classification

Automatically classifies user intent into categories:
- greeting
- question
- request
- complaint
- compliment
- goodbye
- clarification
- confirmation
- negation
- other

**Usage:**
```python
from advanced_features import IntentClassifier

intent_classifier = IntentClassifier(model, tokenizer, device)
intent, confidence = intent_classifier.classify_with_keywords(user_input)
```

## Sentiment Analysis

Analyzes user sentiment and returns scores for positive, negative, and neutral.

**Usage:**
```python
from advanced_features import SentimentAnalyzer

sentiment_analyzer = SentimentAnalyzer(model, tokenizer, device)
sentiment = sentiment_analyzer.analyze(user_input)
# Returns: {'positive': 0.5, 'negative': 0.2, 'neutral': 0.3}
```

## Response Ranking

Ranks candidate responses using multiple factors:
- Semantic similarity (50% weight)
- Intent confidence (20% weight)
- Sentiment match (30% weight)

**Usage:**
```python
from advanced_features import ResponseRanker

response_ranker = ResponseRanker(similarity_search, intent_classifier, sentiment_analyzer)
ranked = response_ranker.rank_responses(query, candidates, top_k=3)
```

## Beam Search Generation

Advanced response generation using beam search (framework for future decoder models).

**Usage:**
```python
from advanced_features import BeamSearchGenerator

generator = BeamSearchGenerator(model, tokenizer, device, beam_width=5)
responses = generator.generate(input_text, max_length=50)
```

## Evaluation Metrics

Comprehensive evaluation using multiple metrics:
- BLEU (1-4 grams)
- METEOR
- ROUGE-L
- Perplexity

**Usage:**
```python
from evaluation import ChatbotEvaluator

evaluator = ChatbotEvaluator()
scores = evaluator.evaluate_response(reference, candidate)
# Returns: {'bleu_1': 0.5, 'bleu_2': 0.4, ..., 'meteor': 0.6, 'rouge_l': 0.55}
```

## Data Augmentation

Augment training data using various techniques:
- Synonym replacement
- Paraphrasing
- Noise injection

**Usage:**
```python
from data_augmentation import DataAugmenter

augmenter = DataAugmenter()
augmented = augmenter.augment_conversation(conversation, methods=['synonym', 'paraphrase'])
```

## REST API

Full REST API for web integration with endpoints for:
- Chat interaction
- Intent classification
- Sentiment analysis
- Similarity search
- Response evaluation
- Context management

**Start Server:**
```bash
python api_server.py
```

**Example Request:**
```bash
curl -X POST http://localhost:5000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello, how are you?", "session_id": "user123"}'
```

## Logging System

Centralized logging for all components:
- Training logs
- Chatbot interaction logs
- API request logs
- Evaluation logs

**Usage:**
```python
from logger_config import train_logger, chatbot_logger, api_logger

train_logger.info("Training started")
chatbot_logger.info("User message received")
api_logger.error("API error occurred")
```

---

**Author:** RSK World  
**Website:** https://rskworld.in  
**Email:** help@rskworld.in  
**Phone:** +91 93305 39277

