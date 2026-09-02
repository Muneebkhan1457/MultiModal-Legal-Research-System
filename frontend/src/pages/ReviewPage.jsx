import { useState, useEffect } from 'react';
import { getPendingReviews, submitReview } from '../api/client.js';

function ReviewPage() {
  const [reviews, setReviews] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [editingId, setEditingId] = useState(null);
  const [editText, setEditText] = useState('');

  const renderTextWithLinks = (text) => {
    if (!text) return null;
    const parts = text.split(/(data[\\/]+uploads[\\/]+[a-zA-Z0-9_.-]+)/g);
    return parts.map((part, index) => {
      if (part.match(/^data[\\/]+uploads[\\/]+/)) {
        const filename = part.replace(/^data[\\/]+uploads[\\/]+/, '');
        const url = `${import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'}/data/uploads/${filename}`;
        return (
          <a
            key={index}
            href={url}
            target="_blank"
            rel="noopener noreferrer"
            className="text-secondary hover:underline break-all font-mono text-sm bg-secondary/10 px-1 py-0.5 rounded"
            dir="ltr"
          >
            {filename}
          </a>
        );
      }
      return <span key={index}>{part}</span>;
    });
  };

  async function fetchReviews() {
    try {
      setLoading(true);
      setError(null);
      const data = await getPendingReviews();
      setReviews(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    fetchReviews();
  }, []);

  async function handleAction(messageId, action) {
    try {
      await submitReview(messageId, action);
      setReviews(prev => prev.filter(r => r.message_id !== messageId));
      setEditingId(null);
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleEditSubmit(messageId) {
    try {
      await submitReview(messageId, 'edit', editText);
      setReviews(prev => prev.filter(r => r.message_id !== messageId));
      setEditingId(null);
      setEditText('');
    } catch (err) {
      setError(err.message);
    }
  }

  const pendingCount = reviews.length;
  const avgConfidence = reviews.length > 0
    ? Math.round(reviews.reduce((sum, r) => sum + r.confidence, 0) / reviews.length * 100)
    : 0;

  return (
    <div className="w-full max-w-[1280px] mx-auto px-[16px] md:px-[64px] py-8 flex flex-col gap-12">
      <header className="flex flex-col gap-2">
        <h1 className="font-display text-3xl md:text-5xl text-primary font-bold">
          Audit Portal
        </h1>
        <p className="text-base text-on-surface-variant max-w-2xl">
          Human-in-the-loop review queue for verifying AI-generated legal intelligence and citation accuracy before vault committal.
        </p>
      </header>

      <section className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {[
          {
            label: 'Pending Reviews',
            value: pendingCount.toString(),
            sub: loading ? 'Loading...' : `${reviews.length} awaiting review`,
            icon: 'pending_actions',
            subClass: reviews.length > 0 ? 'text-on-tertiary-container' : 'text-on-surface-variant',
            subIcon: reviews.length > 0 ? 'arrow_upward' : '',
          },
          {
            label: 'Accuracy Rate',
            value: reviews.length > 0 ? `${avgConfidence}%` : '--',
            sub: reviews.length > 0 ? 'Average confidence across queue' : 'No reviews pending',
            icon: 'fact_check',
            subClass: avgConfidence >= 80 ? 'text-secondary' : 'text-on-tertiary-container',
            subIcon: avgConfidence >= 80 ? 'check_circle' : '',
          },
          {
            label: 'Avg Confidence',
            value: reviews.length > 0 ? `${avgConfidence}%` : '--',
            sub: 'System baseline: 70%',
            icon: 'psychiatry',
            subClass: 'text-on-surface-variant',
            subIcon: '',
          },
        ].map(({ label, value, sub, icon, subClass, subIcon }) => (
          <div
            key={label}
            className="bg-surface-container-lowest rounded-lg border border-outline-variant shadow-sm p-6 flex flex-col gap-1 relative overflow-hidden group"
          >
            <div className="absolute top-0 right-0 p-4 opacity-10 group-hover:opacity-20 transition-opacity">
              <span className="material-symbols-outlined text-6xl text-primary">{icon}</span>
            </div>
            <span className="text-xs font-semibold tracking-[0.05em] text-on-surface-variant uppercase">
              {label}
            </span>
            <span className="font-display text-5xl text-primary mt-2 font-bold">{value}</span>
            <div className={`flex items-center gap-1 mt-2 ${subClass}`}>
              {subIcon && (
                <span className="material-symbols-outlined text-sm" style={{ fontVariationSettings: "'FILL' 1" }}>
                  {subIcon}
                </span>
              )}
              <span className="text-xs font-semibold tracking-[0.05em]">{sub}</span>
            </div>
          </div>
        ))}
      </section>

      <section className="flex flex-col gap-6">
        <div className="flex justify-between items-end border-b border-outline-variant pb-2">
          <h2 className="font-display text-2xl text-primary font-semibold">
            {loading ? 'Loading...' : `Pending Queue (${reviews.length})`}
          </h2>
          <button
            onClick={fetchReviews}
            className="flex items-center gap-2 text-on-surface-variant hover:text-primary transition-colors"
          >
            <span className="material-symbols-outlined text-sm">refresh</span>
            <span className="text-xs font-semibold tracking-[0.05em] uppercase">Refresh</span>
          </button>
        </div>

        {loading && (
          <div className="flex items-center justify-center py-16">
            <div className="flex items-center gap-3">
              <div className="w-2 h-2 rounded-full bg-primary-container animate-bounce [animation-delay:0ms]" />
              <div className="w-2 h-2 rounded-full bg-primary-container animate-bounce [animation-delay:150ms]" />
              <div className="w-2 h-2 rounded-full bg-primary-container animate-bounce [animation-delay:300ms]" />
              <span className="text-sm text-on-surface-variant ml-2">Loading reviews...</span>
            </div>
          </div>
        )}

        {error && (
          <div className="bg-error-container/10 border border-error-container/30 rounded-xl p-6 text-center">
            <span className="material-symbols-outlined text-error text-3xl mb-2">error</span>
            <p className="text-sm text-on-surface-variant">{error}</p>
            <button
              onClick={fetchReviews}
              className="mt-4 text-xs font-semibold tracking-[0.05em] uppercase text-primary hover:underline"
            >
              Try Again
            </button>
          </div>
        )}

        {!loading && !error && reviews.length === 0 && (
          <div className="bg-surface-container-lowest rounded-xl border border-outline-variant/30 p-12 text-center">
            <span className="material-symbols-outlined text-4xl text-on-surface-variant/40 mb-3">fact_check</span>
            <p className="text-base text-on-surface-variant font-semibold">No pending reviews</p>
            <p className="text-sm text-on-surface-variant/70 mt-1">
              All AI-generated answers have been processed. New items will appear here when confidence is below threshold.
            </p>
          </div>
        )}

        {!loading && !error && reviews.map((item) => (
          <article key={item.message_id} className="bg-surface-container-lowest rounded-lg border border-outline-variant shadow-sm flex flex-col overflow-hidden">
            <div className="bg-surface px-6 py-4 border-b border-outline-variant flex justify-between items-center">
              <div className="flex items-center gap-3">
                <span className="text-xs font-semibold tracking-[0.05em] text-primary bg-primary/5 px-2 py-1 rounded">
                  ID: {item.message_id}
                </span>
                {item.language && (
                  <span className="text-xs font-semibold tracking-[0.05em] text-on-surface-variant flex items-center gap-1">
                    <span className="material-symbols-outlined text-sm">translate</span>
                    {item.language}
                  </span>
                )}
              </div>
              <span className="flex items-center gap-1 bg-on-tertiary-container/10 text-on-tertiary-container px-2 py-0.5 rounded-full border border-on-tertiary-container/30 text-xs font-semibold">
                <span className="material-symbols-outlined text-[12px]">priority_high</span>
                {Math.round(item.confidence * 100)}% Confidence
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-0">
              <div className="col-span-2 p-6 flex flex-col gap-8 border-r border-outline-variant/50">
                <div className="flex flex-col gap-2">
                  <h3 className="text-xs font-semibold tracking-[0.05em] text-on-surface-variant uppercase flex items-center gap-2">
                    <span className="material-symbols-outlined text-sm">person</span>
                    Original Query
                  </h3>
                  <p className="text-base text-primary border-l-2 border-outline-variant pl-4">
                    &ldquo;{item.query || 'Query not available'}&rdquo;
                  </p>
                </div>
                <div className="flex flex-col gap-2">
                  <h3 className="text-xs font-semibold tracking-[0.05em] text-on-surface-variant uppercase flex items-center gap-2">
                    <span className="material-symbols-outlined text-sm text-on-tertiary-container">smart_toy</span>
                    AI Resolution
                  </h3>
                  {editingId === item.message_id ? (
                    <textarea
                      value={editText}
                      onChange={(e) => setEditText(e.target.value)}
                      className="bg-surface-container p-4 rounded-md text-base text-primary leading-relaxed w-full min-h-[120px] resize-y border border-outline-variant focus:outline-none focus:border-primary-container"
                      dir={item.language === 'urdu' ? 'rtl' : 'ltr'}
                    />
                  ) : (
                    <div
                      className="bg-surface-container p-4 rounded-md text-base text-primary leading-relaxed whitespace-pre-wrap"
                      dir={item.language === 'urdu' ? 'rtl' : 'ltr'}
                    >
                      {renderTextWithLinks(item.answer)}
                    </div>
                  )}
                </div>
              </div>
              <div className="col-span-1 p-6 bg-surface flex flex-col gap-4">
                <h3 className="text-xs font-semibold tracking-[0.05em] text-on-surface-variant uppercase flex items-center gap-2">
                  <span className="material-symbols-outlined text-sm">info</span>
                  Details
                </h3>
                <div className="space-y-3 text-xs text-on-surface-variant">
                  <p><span className="font-semibold">Message ID:</span> {item.message_id}</p>
                  <p><span className="font-semibold">Conversation:</span> {item.conversation_id}</p>
                  {item.language && <p><span className="font-semibold">Language:</span> {item.language}</p>}
                  <p><span className="font-semibold">Confidence:</span> {Math.round(item.confidence * 100)}%</p>
                </div>
              </div>
            </div>

            <div className="bg-surface px-6 py-4 border-t border-outline-variant flex justify-end items-center gap-4">
              <button
                onClick={() => handleAction(item.message_id, 'reject')}
                className="text-xs font-semibold tracking-[0.05em] uppercase text-error hover:bg-error/5 px-4 py-2 rounded transition-colors flex items-center gap-2"
              >
                <span className="material-symbols-outlined text-sm">close</span>
                Reject
              </button>
              {editingId === item.message_id ? (
                <>
                  <button
                    onClick={() => { setEditingId(null); setEditText(''); }}
                    className="text-xs font-semibold tracking-[0.05em] uppercase text-on-surface-variant hover:bg-surface-container-low px-4 py-2 rounded transition-colors"
                  >
                    Cancel
                  </button>
                  <button
                    onClick={() => handleEditSubmit(item.message_id)}
                    className="text-xs font-semibold tracking-[0.05em] uppercase text-on-primary bg-primary hover:bg-primary/90 px-6 py-2 rounded transition-colors shadow-sm flex items-center gap-2"
                  >
                    <span className="material-symbols-outlined text-sm" style={{ fontVariationSettings: "'FILL' 1" }}>done</span>
                    Save Edit
                  </button>
                </>
              ) : (
                <>
                  <button
                    onClick={() => { setEditingId(item.message_id); setEditText(item.answer); }}
                    className="text-xs font-semibold tracking-[0.05em] uppercase text-primary bg-surface-container-lowest border border-outline-variant hover:bg-surface-container-low px-4 py-2 rounded transition-colors flex items-center gap-2"
                  >
                    <span className="material-symbols-outlined text-sm">edit</span>
                    Edit &amp; Approve
                  </button>
                  <button
                    onClick={() => handleAction(item.message_id, 'approve')}
                    className="text-xs font-semibold tracking-[0.05em] uppercase text-on-primary bg-primary hover:bg-primary/90 px-6 py-2 rounded transition-colors shadow-sm flex items-center gap-2"
                  >
                    <span className="material-symbols-outlined text-sm" style={{ fontVariationSettings: "'FILL' 1" }}>done</span>
                    Approve Committal
                  </button>
                </>
              )}
            </div>
          </article>
        ))}
      </section>
    </div>
  );
}

export default ReviewPage;
