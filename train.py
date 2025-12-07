"""
Training Script for BERT Chatbot
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This script handles fine-tuning of the BERT model for conversational AI.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AdamW, get_linear_schedule_with_warmup
from tqdm import tqdm
import json
import os
from pathlib import Path
import argparse
import config
from model import BERTChatbot, BERTTokenizerWrapper
from utils import load_training_data, format_conversation_for_training, save_conversations


class ConversationDataset(Dataset):
    """
    Dataset class for conversation data.
    """
    
    def __init__(self, conversations: list, tokenizer: BERTTokenizerWrapper, max_length: int = config.MAX_LENGTH):
        """
        Initialize the dataset.
        
        Args:
            conversations: List of conversation dictionaries
            tokenizer: BERT tokenizer wrapper
            max_length: Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        
        # Format conversations into training examples
        for conv in conversations:
            examples = format_conversation_for_training(conv)
            self.examples.extend(examples)
    
    def __len__(self):
        """Return the size of the dataset."""
        return len(self.examples)
    
    def __getitem__(self, idx):
        """
        Get a training example.
        
        Args:
            idx: Index of the example
            
        Returns:
            Dictionary with input_ids, attention_mask, and labels
        """
        example = self.examples[idx]
        
        # Combine context and input
        context_text = " [SEP] ".join(example['context']) if example['context'] else ""
        input_text = f"{context_text} [SEP] {example['input']}" if context_text else example['input']
        
        # Tokenize input
        encoded = self.tokenizer.encode(
            input_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True
        )
        
        # Tokenize output (for response generation)
        output_encoded = self.tokenizer.encode(
            example['output'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True
        )
        
        return {
            'input_ids': encoded['input_ids'].squeeze(),
            'attention_mask': encoded['attention_mask'].squeeze(),
            'output_ids': output_encoded['input_ids'].squeeze(),
            'output_attention_mask': output_encoded['attention_mask'].squeeze()
        }


def train_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """
    Train for one epoch.
    
    Args:
        model: BERT chatbot model
        dataloader: DataLoader for training data
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to train on
        epoch: Current epoch number
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch in progress_bar:
        # Move batch to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        output_ids = batch['output_ids'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        
        # Get model outputs
        logits, pooled_output = model(input_ids, attention_mask)
        
        # Simple loss calculation (can be improved with proper response generation loss)
        # For now, we'll use a simple classification loss
        # In a full implementation, you'd use cross-entropy for response generation
        loss = nn.CrossEntropyLoss()(logits, torch.zeros(logits.size(0), dtype=torch.long).to(device))
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(dataloader)


def validate(model, dataloader, device):
    """
    Validate the model.
    
    Args:
        model: BERT chatbot model
        dataloader: DataLoader for validation data
        device: Device to validate on
        
    Returns:
        Average loss
    """
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            logits, _ = model(input_ids, attention_mask)
            loss = nn.CrossEntropyLoss()(logits, torch.zeros(logits.size(0), dtype=torch.long).to(device))
            total_loss += loss.item()
    
    return total_loss / len(dataloader)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train BERT Chatbot")
    parser.add_argument("--data_path", type=str, default=str(config.CONVERSATIONS_FILE),
                       help="Path to conversations JSON file")
    parser.add_argument("--output_dir", type=str, default=str(config.OUTPUT_DIR),
                       help="Output directory for model")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE,
                       help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=config.LEARNING_RATE,
                       help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=config.NUM_EPOCHS,
                       help="Number of epochs")
    parser.add_argument("--max_length", type=int, default=config.MAX_LENGTH,
                       help="Maximum sequence length")
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    train_data, val_data, test_data = load_training_data()
    print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    
    # Initialize tokenizer and model
    print("Initializing model...")
    tokenizer = BERTTokenizerWrapper()
    model = BERTChatbot().to(device)
    
    # Create datasets
    train_dataset = ConversationDataset(train_data, tokenizer, args.max_length)
    val_dataset = ConversationDataset(val_data, tokenizer, args.max_length)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Setup optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)
    total_steps = len(train_loader) * args.num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.WARMUP_STEPS,
        num_training_steps=total_steps
    )
    
    # Training loop
    print("Starting training...")
    best_val_loss = float('inf')
    
    for epoch in range(1, args.num_epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, epoch)
        val_loss = validate(model, val_loader, device)
        
        print(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            output_path = Path(args.output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, output_path / "best_model.pt")
            print(f"Saved best model with val loss: {val_loss:.4f}")
    
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()

