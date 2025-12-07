"""
Quick Start Script for BERT Chatbot
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This script helps set up and test the BERT chatbot quickly.
"""

import sys
from pathlib import Path
import config
from utils import save_example_data, load_conversations
from model import BERTChatbot, BERTTokenizerWrapper
from context_manager import ContextManager
from chatbot import BERTChatbotInterface
import torch


def setup_project():
    """Set up the project by creating necessary files and directories."""
    print("Setting up BERT Chatbot project...")
    print("=" * 60)
    
    # Create example data
    if not config.CONVERSATIONS_FILE.exists():
        print("Creating example conversation data...")
        save_example_data()
        print(f"✓ Example data created at {config.CONVERSATIONS_FILE}")
    else:
        print(f"✓ Example data already exists at {config.CONVERSATIONS_FILE}")
    
    # Verify directories
    dirs_to_check = [
        config.DATA_DIR,
        config.MODELS_DIR,
        config.NOTEBOOKS_DIR,
        config.OUTPUT_DIR,
        config.CHECKPOINT_DIR,
        config.LOG_DIR
    ]
    
    for directory in dirs_to_check:
        if directory.exists():
            print(f"✓ Directory exists: {directory}")
        else:
            print(f"✗ Directory missing: {directory}")
    
    print("\n" + "=" * 60)
    print("Setup complete!")
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Train the model: python train.py")
    print("3. Run the chatbot: python chatbot.py")
    print("4. Open the Jupyter notebook: jupyter notebook notebooks/BERT_Chatbot_Demo.ipynb")


def test_imports():
    """Test if all required modules can be imported."""
    print("\nTesting imports...")
    print("=" * 60)
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
    except ImportError:
        print("✗ PyTorch not installed")
    
    try:
        import transformers
        print(f"✓ Transformers {transformers.__version__}")
    except ImportError:
        print("✗ Transformers not installed")
    
    try:
        import nltk
        print(f"✓ NLTK {nltk.__version__}")
    except ImportError:
        print("✗ NLTK not installed")
    
    try:
        import numpy
        print(f"✓ NumPy {numpy.__version__}")
    except ImportError:
        print("✗ NumPy not installed")
    
    try:
        import pandas
        print(f"✓ Pandas {pandas.__version__}")
    except ImportError:
        print("✗ Pandas not installed")
    
    print("=" * 60)


def quick_test():
    """Run a quick test of the chatbot."""
    print("\nRunning quick test...")
    print("=" * 60)
    
    try:
        # Test tokenizer
        tokenizer = BERTTokenizerWrapper()
        test_text = "Hello, how are you?"
        encoded = tokenizer.encode(test_text)
        print(f"✓ Tokenizer test passed")
        
        # Test context manager
        context_mgr = ContextManager()
        context_mgr.add_message('user', 'Hello')
        context_mgr.add_message('bot', 'Hi there!')
        print(f"✓ Context manager test passed")
        
        # Test model initialization (without loading weights)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BERTChatbot().to(device)
        model.eval()
        print(f"✓ Model initialization test passed")
        print(f"  Using device: {device}")
        
        print("\n" + "=" * 60)
        print("All tests passed! ✓")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Main function."""
    print("\n" + "=" * 60)
    print("BERT Chatbot - Quick Start")
    print("Author: RSK World (https://rskworld.in)")
    print("=" * 60)
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "setup":
            setup_project()
        elif command == "test-imports":
            test_imports()
        elif command == "quick-test":
            quick_test()
        else:
            print(f"Unknown command: {command}")
            print("Available commands: setup, test-imports, quick-test")
    else:
        # Run all
        setup_project()
        test_imports()
        quick_test()


if __name__ == "__main__":
    main()

