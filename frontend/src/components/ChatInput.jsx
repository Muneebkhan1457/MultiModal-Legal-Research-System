import { useState, useRef } from 'react';

const URDU_REGEX = /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/;

function isUrdu(text) {
  return URDU_REGEX.test(text);
}

function ChatInput({ onSend, disabled }) {
  const [text, setText] = useState('');
  const textareaRef = useRef(null);
  const hasUrdu = isUrdu(text);

  function handleSend() {
    const trimmed = text.trim();
    if (!trimmed || disabled) return;
    onSend(trimmed);
    setText('');
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  }

  function handleInput(e) {
    setText(e.target.value);
    e.target.style.height = 'auto';
    e.target.style.height = Math.min(e.target.scrollHeight, 128) + 'px';
  }

  return (
    <div className="relative max-w-4xl mx-auto flex items-end gap-2 bg-surface focus-within:bg-surface-container-lowest border border-outline-variant/40 focus-within:border-primary-container rounded-xl p-2 transition-all">
      <button
        type="button"
        className="p-2 text-on-surface-variant hover:text-primary-container rounded-lg transition-colors shrink-0"
        tabIndex={-1}
      >
        <span className="material-symbols-outlined">attach_file</span>
      </button>
      <textarea
        ref={textareaRef}
        value={text}
        onChange={handleInput}
        onKeyDown={handleKeyDown}
        className="w-full bg-transparent border-none resize-none max-h-32 min-h-[44px] py-3 text-base text-on-surface placeholder:text-on-surface-variant/60 custom-scrollbar focus:outline-none"
        placeholder="Ask a legal question in English or Urdu..."
        rows={1}
        disabled={disabled}
        dir={hasUrdu ? 'rtl' : 'ltr'}
      />
      <button
        type="button"
        onClick={handleSend}
        disabled={disabled || !text.trim()}
        className="p-3 bg-primary-container text-on-primary rounded-lg hover:bg-primary-container/90 transition-colors shrink-0 shadow-sm flex items-center justify-center disabled:opacity-40 disabled:cursor-not-allowed"
      >
        <span className="material-symbols-outlined">arrow_upward</span>
      </button>
    </div>
  );
}

export default ChatInput;
