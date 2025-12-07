# BERT-based Chatbot with Fine-tuning

<!--
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277
Description: BERT-based Chatbot with Fine-tuning for conversational AI
-->

Bidirectional Encoder Representations from Transformers (BERT) fine-tuned for conversational AI and chatbot applications with context understanding.

## Description

This project implements a BERT-based chatbot system fine-tuned for conversational AI. BERT uses bidirectional context to understand language, making it excellent for chatbots that need to understand conversation context. The system includes fine-tuning strategies, response generation, and context management for natural conversations.

## Features

### Core Features
- **BERT transformer architecture** - Leverages state-of-the-art transformer architecture
- **Bidirectional context understanding** - Understands context from both directions
- **Fine-tuning for conversational AI** - Custom fine-tuning for chatbot applications
- **Context-aware response generation** - Maintains conversation context
- **Natural language understanding** - Advanced NLU capabilities

### Advanced Features
- **Semantic Similarity Search** - Find relevant responses using BERT embeddings
- **Intent Classification** - Automatically detect user intent (greeting, question, request, etc.)
- **Sentiment Analysis** - Analyze user sentiment (positive, negative, neutral)
- **Response Ranking** - Multi-factor response selection using similarity, intent, and sentiment
- **Beam Search Generation** - Advanced response generation with beam search
- **Evaluation Metrics** - BLEU, METEOR, ROUGE-L scores for response quality
- **Data Augmentation** - Synonym replacement, paraphrasing, and noise injection
- **REST API** - Web API for chatbot integration
- **Logging & Monitoring** - Comprehensive logging system

## Technologies

- Python
- PyTorch
- TensorFlow
- Transformers (Hugging Face)
- BERT
- NLTK
- spaCy
- Jupyter Notebook

## Installation

1. Clone the repository:
```bash
git clone https://github.com/rskworld/bert-chatbot.git
cd bert-chatbot
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download required NLTK data:
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

## Usage

### Training

Fine-tune the BERT model on your conversational dataset:

```bash
python train.py --data_path data/conversations.json --output_dir models/bert-chatbot
```

### Inference

Run the chatbot interactively:

```bash
python chatbot.py --model_path models/bert-chatbot
```

### Jupyter Notebook

Open `BERT_Chatbot_Demo.ipynb` for an interactive demonstration.

### REST API

Start the API server:

```bash
python api_server.py
```

The API will be available at `http://localhost:5000`

**Available Endpoints:**
- `POST /chat` - Chat with the bot
- `POST /intent` - Classify user intent
- `POST /sentiment` - Analyze sentiment
- `POST /similar` - Find similar responses
- `POST /evaluate` - Evaluate response quality
- `GET /context/<session_id>` - Get conversation context
- `DELETE /context/<session_id>` - Clear conversation context

### Data Augmentation

Augment your training data:

```bash
python data_augmentation.py
```

### Evaluation

Evaluate chatbot responses:

```python
from evaluation import ChatbotEvaluator

evaluator = ChatbotEvaluator()
scores = evaluator.evaluate_response(reference, candidate)
```

## Project Structure

```
bert-chatbot/
├── README.md
├── requirements.txt
├── setup.py
├── config.py
├── train.py
├── chatbot.py
├── model.py
├── context_manager.py
├── utils.py
├── advanced_features.py      # Semantic search, intent, sentiment
├── evaluation.py             # Evaluation metrics
├── data_augmentation.py      # Data augmentation utilities
├── api_server.py             # REST API server
├── logger_config.py          # Logging configuration
├── quick_start.py            # Quick setup script
├── data/
│   └── conversations.json    # Training data (12 conversations)
├── models/
│   └── .gitkeep
├── notebooks/
│   └── BERT_Chatbot_Demo.ipynb
└── tests/
    └── test_chatbot.py
```

## License

This project is provided by RSK World (https://rskworld.in) for educational purposes.

## Contact

- Website: https://rskworld.in
- Email: help@rskworld.in
- Phone: +91 93305 39277

