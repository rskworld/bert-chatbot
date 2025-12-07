"""
BERT-based Chatbot Model
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module contains the BERT-based model architecture for conversational AI.
"""

import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer, BertConfig
from typing import Optional, Tuple
import config


class BERTChatbot(nn.Module):
    """
    BERT-based Chatbot Model for conversational AI.
    
    This model uses BERT as the encoder and adds a classification/response generation head
    for chatbot applications.
    """
    
    def __init__(
        self,
        model_name: str = config.MODEL_NAME,
        num_labels: int = 2,
        dropout: float = 0.1,
        max_length: int = config.MAX_LENGTH
    ):
        """
        Initialize the BERT Chatbot model.
        
        Args:
            model_name: Name of the BERT model to use
            num_labels: Number of output labels (for classification tasks)
            dropout: Dropout rate
            max_length: Maximum sequence length
        """
        super(BERTChatbot, self).__init__()
        
        self.model_name = model_name
        self.max_length = max_length
        
        # Load BERT model
        self.bert = BertModel.from_pretrained(model_name)
        self.config = self.bert.config
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Classification head for response selection
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)
        
        # Response generation head (for generating responses)
        self.response_head = nn.Linear(self.config.hidden_size, self.config.vocab_size)
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        return_embeddings: bool = False
    ) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass through the model.
        
        Args:
            input_ids: Tokenized input sequence
            attention_mask: Attention mask for padding tokens
            token_type_ids: Token type ids for sentence pairs
            return_embeddings: Whether to return embeddings
            
        Returns:
            Tuple containing logits and optionally embeddings
        """
        # Get BERT outputs
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # Get [CLS] token embedding (pooled output)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        
        # Classification logits
        logits = self.classifier(pooled_output)
        
        if return_embeddings:
            return logits, pooled_output, outputs.last_hidden_state
        return logits, pooled_output
    
    def encode(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """
        Encode input text into embeddings.
        
        Args:
            input_ids: Tokenized input sequence
            attention_mask: Attention mask for padding tokens
            
        Returns:
            Encoded embeddings
        """
        with torch.no_grad():
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            return outputs.pooler_output
    
    def generate_response_logits(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """
        Generate response logits for response generation.
        
        Args:
            input_ids: Tokenized input sequence
            attention_mask: Attention mask for padding tokens
            
        Returns:
            Response generation logits
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        # Use last hidden state for response generation
        hidden_states = outputs.last_hidden_state
        response_logits = self.response_head(hidden_states)
        return response_logits


class BERTTokenizerWrapper:
    """
    Wrapper for BERT tokenizer with convenience methods.
    """
    
    def __init__(self, model_name: str = config.MODEL_NAME):
        """
        Initialize tokenizer.
        
        Args:
            model_name: Name of the BERT model
        """
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.max_length = config.MAX_LENGTH
    
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        padding: bool = True,
        truncation: bool = True,
        return_tensors: str = "pt"
    ):
        """
        Encode text into token IDs.
        
        Args:
            text: Input text
            add_special_tokens: Whether to add [CLS] and [SEP] tokens
            max_length: Maximum sequence length
            padding: Whether to pad sequences
            truncation: Whether to truncate sequences
            return_tensors: Return format ('pt' for PyTorch)
            
        Returns:
            Encoded tokens
        """
        if max_length is None:
            max_length = self.max_length
            
        return self.tokenizer(
            text,
            add_special_tokens=add_special_tokens,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors
        )
    
    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True):
        """
        Decode token IDs back to text.
        
        Args:
            token_ids: Token IDs to decode
            skip_special_tokens: Whether to skip special tokens
            
        Returns:
            Decoded text
        """
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

