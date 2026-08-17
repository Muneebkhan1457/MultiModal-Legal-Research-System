# langchain_community/shim.py - Monkey patch for ragas compatibility with langchain >= 0.3
# This must be imported BEFORE ragas

import sys
import types

# Create the shim module for vertexai
vertexai_shim = types.ModuleType('langchain_community.chat_models.vertexai')

# Import from the new standalone package
try:
    from langchain_google_vertexai import ChatVertexAI
    vertexai_shim.ChatVertexAI = ChatVertexAI
except ImportError:
    # Fallback - create a dummy class
    class ChatVertexAI:
        pass
    vertexai_shim.ChatVertexAI = ChatVertexAI

# Install the shim
sys.modules['langchain_community.chat_models.vertexai'] = vertexai_shim

# Also ensure langchain_community.chat_models exists and has vertexai
import langchain_community.chat_models
langchain_community.chat_models.vertexai = vertexai_shim

print("langchain_community vertexai shim installed")