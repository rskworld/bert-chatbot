"""
Evaluation Metrics for BERT Chatbot
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module contains evaluation metrics for chatbot performance.
"""

import numpy as np
from typing import List, Dict, Tuple
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)


class ChatbotEvaluator:
    """
    Evaluator for chatbot responses using multiple metrics.
    """
    
    def __init__(self):
        """Initialize the evaluator."""
        self.smoothing = SmoothingFunction().method1
    
    def calculate_bleu(self, reference: str, candidate: str, n_gram: int = 4) -> float:
        """
        Calculate BLEU score.
        
        Args:
            reference: Reference response
            candidate: Candidate response
            n_gram: N-gram order (1-4)
            
        Returns:
            BLEU score
        """
        reference_tokens = [word_tokenize(reference.lower())]
        candidate_tokens = word_tokenize(candidate.lower())
        
        if n_gram == 1:
            weights = (1.0, 0, 0, 0)
        elif n_gram == 2:
            weights = (0.5, 0.5, 0, 0)
        elif n_gram == 3:
            weights = (0.33, 0.33, 0.33, 0)
        else:
            weights = (0.25, 0.25, 0.25, 0.25)
        
        return sentence_bleu(reference_tokens, candidate_tokens, 
                            weights=weights, smoothing_function=self.smoothing)
    
    def calculate_meteor(self, reference: str, candidate: str) -> float:
        """
        Calculate METEOR score.
        
        Args:
            reference: Reference response
            candidate: Candidate response
            
        Returns:
            METEOR score
        """
        try:
            reference_tokens = word_tokenize(reference.lower())
            candidate_tokens = word_tokenize(candidate.lower())
            return meteor_score([reference_tokens], candidate_tokens)
        except:
            return 0.0
    
    def calculate_rouge_l(self, reference: str, candidate: str) -> float:
        """
        Calculate ROUGE-L score (Longest Common Subsequence).
        
        Args:
            reference: Reference response
            candidate: Candidate response
            
        Returns:
            ROUGE-L score
        """
        def lcs(x, y):
            m, n = len(x), len(y)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if x[i-1] == y[j-1]:
                        dp[i][j] = dp[i-1][j-1] + 1
                    else:
                        dp[i][j] = max(dp[i-1][j], dp[i][j-1])
            return dp[m][n]
        
        ref_tokens = word_tokenize(reference.lower())
        cand_tokens = word_tokenize(candidate.lower())
        
        lcs_length = lcs(ref_tokens, cand_tokens)
        
        if len(ref_tokens) == 0 or len(cand_tokens) == 0:
            return 0.0
        
        precision = lcs_length / len(cand_tokens)
        recall = lcs_length / len(ref_tokens)
        
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * precision * recall / (precision + recall)
        return f1
    
    def calculate_perplexity(self, text: str, model_probabilities: List[float]) -> float:
        """
        Calculate perplexity (simplified version).
        
        Args:
            text: Input text
            model_probabilities: List of token probabilities from model
            
        Returns:
            Perplexity score
        """
        if not model_probabilities or len(model_probabilities) == 0:
            return float('inf')
        
        log_probs = [np.log(p + 1e-10) for p in model_probabilities]
        avg_log_prob = np.mean(log_probs)
        perplexity = np.exp(-avg_log_prob)
        return perplexity
    
    def evaluate_response(self, reference: str, candidate: str) -> Dict[str, float]:
        """
        Evaluate a response using multiple metrics.
        
        Args:
            reference: Reference response
            candidate: Candidate response
            
        Returns:
            Dictionary of metric scores
        """
        return {
            'bleu_1': self.calculate_bleu(reference, candidate, n_gram=1),
            'bleu_2': self.calculate_bleu(reference, candidate, n_gram=2),
            'bleu_3': self.calculate_bleu(reference, candidate, n_gram=3),
            'bleu_4': self.calculate_bleu(reference, candidate, n_gram=4),
            'meteor': self.calculate_meteor(reference, candidate),
            'rouge_l': self.calculate_rouge_l(reference, candidate)
        }
    
    def evaluate_batch(self, references: List[str], candidates: List[str]) -> Dict[str, float]:
        """
        Evaluate a batch of responses.
        
        Args:
            references: List of reference responses
            candidates: List of candidate responses
            
        Returns:
            Dictionary of average metric scores
        """
        if len(references) != len(candidates):
            raise ValueError("References and candidates must have the same length")
        
        all_scores = []
        for ref, cand in zip(references, candidates):
            scores = self.evaluate_response(ref, cand)
            all_scores.append(scores)
        
        # Calculate averages
        avg_scores = {}
        for metric in all_scores[0].keys():
            avg_scores[metric] = np.mean([s[metric] for s in all_scores])
        
        return avg_scores

