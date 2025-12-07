"""
BERT-based Chatbot Configuration
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

# Model configuration
MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 512
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
WARMUP_STEPS = 100

# Training configuration
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1

# Chatbot configuration
CONTEXT_WINDOW = 5  # Number of previous messages to keep in context
MAX_RESPONSE_LENGTH = 100
TEMPERATURE = 0.7
TOP_P = 0.9
TOP_K = 50

# Data paths
CONVERSATIONS_FILE = DATA_DIR / "conversations.json"
TRAIN_FILE = DATA_DIR / "train.json"
VAL_FILE = DATA_DIR / "val.json"
TEST_FILE = DATA_DIR / "test.json"

# Model output paths
OUTPUT_DIR = MODELS_DIR / "bert-chatbot"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
LOG_DIR = OUTPUT_DIR / "logs"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, NOTEBOOKS_DIR, OUTPUT_DIR, CHECKPOINT_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Device configuration
DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"

