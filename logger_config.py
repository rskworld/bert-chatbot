"""
Logging Configuration for BERT Chatbot
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module provides centralized logging configuration.
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
import config


def setup_logger(name: str, log_file: Path = None, level: int = logging.INFO) -> logging.Logger:
    """
    Set up a logger with file and console handlers.
    
    Args:
        name: Logger name
        log_file: Path to log file (optional)
        level: Logging level
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers = []
    
    # Create formatters
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler (if log file specified)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
    
    return logger


# Create loggers for different components
train_logger = setup_logger(
    'train',
    log_file=config.LOG_DIR / 'training.log',
    level=logging.INFO
)

chatbot_logger = setup_logger(
    'chatbot',
    log_file=config.LOG_DIR / 'chatbot.log',
    level=logging.INFO
)

api_logger = setup_logger(
    'api',
    log_file=config.LOG_DIR / 'api.log',
    level=logging.INFO
)

evaluation_logger = setup_logger(
    'evaluation',
    log_file=config.LOG_DIR / 'evaluation.log',
    level=logging.INFO
)

