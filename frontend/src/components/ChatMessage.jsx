import { useState } from 'react';

const cleanFilename = (path) => {
  if (!path) return '';
  return path.split(/[/\\]/).pop();
};

function ChatMessage({ role, content, confidence, language, abstained, citations = [], cross_references = [] }) {
  const [expandedCitation, setExpandedCitation] = useState(null);
  const [showCrossRefs, setShowCrossRefs] = useState(false);
  const isUser = role === 'user';
  const isUrdu = language === 'urdu' || language === 'mixed';

  if (isUser) {
    return (
      <div className="flex flex-col items-end w-full">
        <div
          className="bg-surface-variant/30 rounded-2xl rounded-tr-sm p-5 max-w-[85%] border border-outline-variant/20"
          dir={isUrdu ? 'rtl' : 'ltr'}
        >
          <p className="text-base text-on-surface whitespace-pre-wrap">{content}</p>
        </div>
      </div>
    );
  }

  const confidencePct = confidence != null ? Math.round(confidence * 100) : null;

  function renderAnswer(text) {
    return <p className="text-base text-on-surface whitespace-pre-wrap leading-relaxed">{text}</p>;
  }

  return (
    <div className="flex flex-col items-start w-full">
      <div className="flex items-center gap-3 mb-2 flex-wrap">
        <div className="w-8 h-8 rounded-full bg-primary-container flex items-center justify-center">
          <span className="material-symbols-outlined text-[18px] text-on-primary-container">gavel</span>
        </div>
        <span className="text-xs font-semibold tracking-[0.05em] text-primary-container uppercase">
          Legal RAG AI
        </span>
        {confidencePct != null && (
          <span className="flex items-center gap-1 bg-secondary/10 text-on-secondary-container px-2 py-0.5 rounded-full border border-secondary/20">
            <span className="material-symbols-outlined text-[12px]">verified</span>
            <span className="text-sm">{confidencePct}% Confidence</span>
          </span>
        )}
        {isUrdu && (
          <span className="flex items-center gap-1 bg-tertiary-container/20 text-tertiary-container px-2 py-0.5 rounded-full border border-tertiary-container/30 text-xs font-semibold">
            <span className="material-symbols-outlined text-[12px]">translate</span>
            Urdu
          </span>
        )}
        {abstained && (
          <span className="flex items-center gap-1 bg-error-container/50 text-on-error-container px-2 py-0.5 rounded-full border border-error-container/40 text-xs font-semibold">
            <span className="material-symbols-outlined text-[12px]">warning</span>
            Low Confidence
          </span>
        )}
      </div>

      <div
        className="bg-surface-container-lowest p-6 rounded-2xl rounded-tl-sm border border-outline-variant/30 shadow-sm max-w-[95%] w-full"
        dir={isUrdu ? 'rtl' : 'ltr'}
      >
        {abstained ? (
          <div className="flex flex-col gap-3">
            <p className="text-base text-on-surface font-semibold">
              I couldn't generate a confident answer.
            </p>
            <p className="text-sm text-on-surface-variant">
              The system retrieved insufficient relevant context to produce a reliable response.
              Try rephrasing your question or uploading more relevant documents.
            </p>
          </div>
        ) : (
          renderAnswer(content)
        )}

        {/* Inline Citations */}
        {citations.length > 0 && (
          <div className="mt-6 pt-4 border-t border-outline-variant/20">
            <p className="text-xs font-semibold tracking-[0.05em] text-on-surface-variant uppercase mb-3 flex items-center gap-1">
              <span className="material-symbols-outlined text-sm">library_books</span>
              Citations ({citations.length})
            </p>
            <div className="flex flex-wrap gap-2">
              {citations.map((cit, i) => {
                const rawSource = cit.source || '';
                const displaySource = cleanFilename(rawSource);
                return (
                  <div key={i} className="relative">
                    <button
                      onClick={() => setExpandedCitation(expandedCitation === i ? null : i)}
                      className="text-xs font-semibold bg-surface-container-high hover:bg-primary-container/20 text-primary px-3 py-1.5 rounded-full border border-outline-variant/30 transition-colors flex items-center gap-1"
                    >
                      <span className="material-symbols-outlined text-[14px]">description</span>
                      [{i + 1}] {displaySource}
                    </button>
                    {expandedCitation === i && cit.text && (
                      <div 
                        className={`absolute bottom-full left-0 mb-2 w-80 bg-surface-container-lowest border border-outline-variant/30 rounded-xl shadow-lg p-4 z-10 ${isUrdu ? 'text-right' : 'text-left'}`}
                        dir={isUrdu ? 'rtl' : 'ltr'}
                      >
                        <p className="text-xs font-semibold text-on-surface-variant mb-1">Source: {displaySource}</p>
                        {cit.court && <p className="text-xs text-on-surface-variant mb-1">{cit.court}{cit.year ? ` (${cit.year})` : ''}</p>}
                        <p className="text-xs text-on-surface/80 leading-relaxed whitespace-pre-wrap">{cit.text}</p>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Cross-References */}
        {cross_references.length > 0 && (
          <div className="mt-4">
            <button
              onClick={() => setShowCrossRefs(!showCrossRefs)}
              className="text-xs font-semibold tracking-[0.05em] text-on-tertiary-container uppercase flex items-center gap-1 hover:underline"
            >
              <span className="material-symbols-outlined text-sm">account_tree</span>
              Cross-References ({cross_references.length})
              <span className="material-symbols-outlined text-sm">{showCrossRefs ? 'expand_less' : 'expand_more'}</span>
            </button>
            {showCrossRefs && (
              <div className="mt-3 space-y-2">
                {cross_references.map((ref, i) => (
                  <div key={i} className="bg-tertiary-container/5 border border-tertiary-container/20 rounded-lg p-3 text-xs">
                    <div className="flex items-center gap-2 mb-1">
                      <span className={`font-semibold px-1.5 py-0.5 rounded ${
                        ref.severity === 'high' ? 'bg-error-container text-on-error-container' :
                        ref.severity === 'medium' ? 'bg-tertiary-container/30 text-tertiary-container' :
                        'bg-surface-container-high text-on-surface-variant'
                      }`}>{ref.severity}</span>
                      <span className="font-semibold text-on-surface-variant">{ref.type}</span>
                    </div>
                    <p className="text-on-surface/80">{ref.description}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        <div className="flex items-center gap-4 mt-6 pt-4 border-t border-outline-variant/20">
          <button
            type="button"
            onClick={() => navigator.clipboard.writeText(content)}
            className="flex items-center gap-1.5 text-on-surface-variant hover:text-primary-container transition-colors text-sm"
          >
            <span className="material-symbols-outlined text-[18px]">content_copy</span>
            Copy
          </button>
          <button
            type="button"
            className="flex items-center gap-1.5 text-on-surface-variant hover:text-primary-container transition-colors text-sm ml-auto"
          >
            <span className="material-symbols-outlined text-[18px]">g_translate</span>
            Translate to {isUrdu ? 'English' : 'Urdu'}
          </button>
        </div>
      </div>
    </div>
  );
}

export default ChatMessage;
