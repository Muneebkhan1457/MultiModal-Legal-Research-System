import { useState, useRef, useEffect } from 'react';
import usePersistentState from '../hooks/usePersistentState.js';
import ChatInput from '../components/ChatInput.jsx';
import ChatMessage from '../components/ChatMessage.jsx';
import { sendChatMessage } from '../api/client.js';

function detectLanguage(text) {
  if (!text) return 'english';
  let urduChars = 0;
  let alphaChars = 0;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (/[a-zA-Z\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]/.test(text[i])) {
      alphaChars++;
      if (
        (code >= 0x0600 && code <= 0x06FF) ||
        (code >= 0x0750 && code <= 0x077F) ||
        (code >= 0x08A0 && code <= 0x08FF) ||
        (code >= 0xFB50 && code <= 0xFDFF) ||
        (code >= 0xFE70 && code <= 0xFEFF)
      ) {
        urduChars++;
      }
    }
  }
  if (alphaChars === 0) return 'english';
  const ratio = urduChars / alphaChars;
  if (ratio >= 0.6) return 'urdu';
  if (ratio >= 0.1) return 'mixed';
  return 'english';
}

function ChatPage() {
  const [messages, setMessages] = usePersistentState('chat_messages', [], true);
  const [conversationId, setConversationId] = usePersistentState('chat_conversationId', null, true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const messagesEndRef = useRef(null);
  const initialized = useRef(false);

  useEffect(() => {
    if (!initialized.current && messages.length === 0) {
      initialized.current = true;
      setMessages([{
        role: 'assistant',
        content: null,
        isWelcome: true,
      }]);
    }
    initialized.current = true;
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  async function handleSend(text) {
    setError(null);
    setLoading(true);

    const userMsg = { role: 'user', content: text, language: detectLanguage(text) };
    setMessages(prev => {
      const filtered = prev.filter(m => !m.isWelcome);
      return [...filtered, userMsg];
    });

    try {
      const res = await sendChatMessage(text, conversationId);

      setConversationId(res.conversation_id);

      const assistantMsg = {
        role: 'assistant',
        content: res.answer,
        confidence: res.confidence,
        language: res.language,
        abstained: res.abstained,
        citations: res.citations || [],
        cross_references: res.cross_references || [],
      };
      setMessages(prev => [...prev, assistantMsg]);
    } catch (err) {
      const errorMsg = {
        role: 'assistant',
        content: err.message || 'Failed to reach the backend. Make sure the server is running on port 8000.',
        confidence: null,
        language: null,
        abstained: true,
        isError: true,
        citations: [],
        cross_references: [],
      };
      setMessages(prev => [...prev, errorMsg]);
      setError(err.message || 'Connection failed');
    } finally {
      setLoading(false);
    }
  }

  function handleRetry() {
    setMessages([]);
    setConversationId(null);
    setError(null);
    initialized.current = false;
    sessionStorage.removeItem('chat_messages');
    sessionStorage.removeItem('chat_conversationId');
  }

  const hasRealMessages = messages.some(m => !m.isWelcome);

  return (
    <div className="flex flex-col w-full max-w-[1280px] mx-auto px-[16px] md:px-[64px] py-6 h-[calc(100vh-80px)] overflow-hidden">
      <div className="flex-1 flex flex-col bg-surface-container-lowest rounded-xl border border-outline-variant/30 shadow-[0px_4px_12px_rgba(15,23,42,0.03)] overflow-hidden">
        <div className="flex-1 overflow-y-auto custom-scrollbar p-6 md:p-8 space-y-6">
          {!hasRealMessages && (
            <div className="text-center py-8">
              <h1 className="font-display text-3xl md:text-5xl text-primary mb-2 font-bold">
                How can I assist your research?
              </h1>
              <p className="text-lg text-on-surface-variant max-w-2xl mx-auto">
                Explore jurisprudence, analyze case law, and draft directives with precision.
              </p>
            </div>
          )}

          {messages.map((msg, i) => {
            if (msg.isWelcome) return null;
            return (
              <ChatMessage
                key={i}
                role={msg.role}
                content={msg.content}
                confidence={msg.confidence}
                language={msg.language}
                abstained={msg.abstained}
                citations={msg.citations}
                cross_references={msg.cross_references}
              />
            );
          })}

          {loading && (
            <div className="flex items-start gap-3">
              <div className="w-8 h-8 rounded-full bg-primary-container flex items-center justify-center">
                <span className="material-symbols-outlined text-[18px] text-on-primary-container">gavel</span>
              </div>
              <div className="flex flex-col gap-2">
                <span className="text-xs font-semibold tracking-[0.05em] text-primary-container uppercase">
                  Legal RAG AI
                </span>
                <div className="flex items-center gap-2 px-4 py-3">
                  <div className="w-2 h-2 rounded-full bg-primary-container animate-bounce [animation-delay:0ms]" />
                  <div className="w-2 h-2 rounded-full bg-primary-container animate-bounce [animation-delay:150ms]" />
                  <div className="w-2 h-2 rounded-full bg-primary-container animate-bounce [animation-delay:300ms]" />
                  <span className="text-sm text-on-surface-variant ml-2">Researching...</span>
                </div>
              </div>
            </div>
          )}

          {error && !loading && (
            <div className="flex justify-center">
              <button
                onClick={handleRetry}
                className="text-xs font-semibold tracking-[0.05em] uppercase text-primary hover:underline flex items-center gap-2"
              >
                <span className="material-symbols-outlined text-sm">refresh</span>
                Start new conversation
              </button>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        <div className="p-4 md:p-6 bg-surface-container-lowest border-t border-outline-variant/20">
          <ChatInput onSend={handleSend} disabled={loading} />
          <p className="text-center mt-2 text-xs text-on-surface-variant/60">
            Legal RAG can make mistakes. Verify critical citations.
          </p>
        </div>
      </div>
    </div>
  );
}

export default ChatPage;
