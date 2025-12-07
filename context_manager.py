"""
Context Manager for BERT Chatbot
Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277

This module manages conversation context for the chatbot.
"""

from typing import List, Dict, Optional
from collections import deque
import config


class ContextManager:
    """
    Manages conversation context for the chatbot.
    
    Maintains a sliding window of previous messages to provide context
    for generating appropriate responses.
    """
    
    def __init__(self, context_window: int = config.CONTEXT_WINDOW):
        """
        Initialize the context manager.
        
        Args:
            context_window: Number of previous messages to keep in context
        """
        self.context_window = context_window
        self.conversation_history = deque(maxlen=context_window)
        self.current_session_id = None
    
    def add_message(self, role: str, message: str, session_id: Optional[str] = None):
        """
        Add a message to the conversation history.
        
        Args:
            role: Role of the speaker ('user' or 'bot')
            message: The message content
            session_id: Optional session identifier
        """
        if session_id:
            self.current_session_id = session_id
        
        self.conversation_history.append({
            'role': role,
            'message': message,
            'session_id': session_id or self.current_session_id
        })
    
    def get_context(self, format_type: str = "text") -> str:
        """
        Get the current conversation context.
        
        Args:
            format_type: Format of context ('text' or 'list')
            
        Returns:
            Formatted context string or list
        """
        if format_type == "text":
            context_parts = []
            for msg in self.conversation_history:
                role_prefix = "User" if msg['role'] == 'user' else "Bot"
                context_parts.append(f"{role_prefix}: {msg['message']}")
            return "\n".join(context_parts)
        else:
            return list(self.conversation_history)
    
    def get_context_for_bert(self, current_input: str) -> str:
        """
        Format context for BERT input (with [SEP] tokens).
        
        Args:
            current_input: Current user input
            
        Returns:
            Formatted context string for BERT
        """
        context_parts = []
        for msg in self.conversation_history:
            context_parts.append(msg['message'])
        
        # Add current input
        context_parts.append(current_input)
        
        # Join with [SEP] token (BERT uses [SEP] for sentence separation)
        return " [SEP] ".join(context_parts)
    
    def clear_context(self):
        """Clear the conversation history."""
        self.conversation_history.clear()
    
    def get_recent_messages(self, n: int = 3) -> List[Dict]:
        """
        Get the most recent N messages.
        
        Args:
            n: Number of recent messages to retrieve
            
        Returns:
            List of recent messages
        """
        return list(self.conversation_history)[-n:] if len(self.conversation_history) >= n else list(self.conversation_history)
    
    def has_context(self) -> bool:
        """
        Check if there is any conversation context.
        
        Returns:
            True if context exists, False otherwise
        """
        return len(self.conversation_history) > 0
    
    def get_context_length(self) -> int:
        """
        Get the number of messages in context.
        
        Returns:
            Number of messages
        """
        return len(self.conversation_history)


class SessionManager:
    """
    Manages multiple conversation sessions.
    """
    
    def __init__(self):
        """Initialize the session manager."""
        self.sessions: Dict[str, ContextManager] = {}
    
    def get_session(self, session_id: str) -> ContextManager:
        """
        Get or create a context manager for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            ContextManager for the session
        """
        if session_id not in self.sessions:
            self.sessions[session_id] = ContextManager()
        return self.sessions[session_id]
    
    def clear_session(self, session_id: str):
        """
        Clear a specific session.
        
        Args:
            session_id: Session identifier to clear
        """
        if session_id in self.sessions:
            self.sessions[session_id].clear_context()
    
    def remove_session(self, session_id: str):
        """
        Remove a session entirely.
        
        Args:
            session_id: Session identifier to remove
        """
        if session_id in self.sessions:
            del self.sessions[session_id]

