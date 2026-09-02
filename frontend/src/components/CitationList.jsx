const TYPE_COLORS = {
  Statute: 'bg-primary-container',
  Precedent: 'bg-secondary',
  Analysis: 'bg-outline',
  Case: 'bg-secondary',
  Document: 'bg-surface-container-high',
};

import { useState } from 'react';

const cleanFilename = (path) => {
  if (!path) return '';
  return path.split(/[/\\]/).pop();
};

function CitationList({ citations }) {
  const [expandedIndex, setExpandedIndex] = useState(null);

  if (!citations || citations.length === 0) return null;

  return (
    <aside className="hidden lg:flex flex-col w-[320px] shrink-0 bg-surface-container-lowest rounded-xl border border-outline-variant/30 shadow-[0px_4px_12px_rgba(15,23,42,0.03)] overflow-hidden">
      <div className="p-5 border-b border-outline-variant/20 bg-surface-variant/10 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="material-symbols-outlined text-primary-container text-xl">library_books</span>
          <h2 className="text-xl font-semibold text-primary">Sourced Citations</h2>
        </div>
        <span className="bg-surface-container-high text-on-surface text-xs px-2 py-1 rounded-full">
          {citations.length} found
        </span>
      </div>
      <div className="flex-1 overflow-y-auto custom-scrollbar p-4 space-y-4">
        {citations.map((cit, i) => {
          const rawSource = cit.source || '';
          const displaySource = cleanFilename(rawSource);
          const label = cit.label || displaySource || `Citation ${i + 1}`;
          const docType = cit.doc_type || cit.type || 'Document';
          const colorClass = TYPE_COLORS[docType] || 'bg-primary-container';
          const isExpanded = expandedIndex === i;

          return (
            <div key={cit.source + i || i}>
              <div
                onClick={() => setExpandedIndex(isExpanded ? null : i)}
                className="group p-4 rounded-lg border border-outline-variant/30 hover:border-primary-container/50 bg-surface hover:bg-surface-container-lowest transition-all cursor-pointer relative overflow-hidden"
              >
                <div className={`absolute left-0 top-0 bottom-0 w-1 ${colorClass} opacity-0 group-hover:opacity-100 transition-opacity`} />
                <div className="flex justify-between items-start mb-2">
                  <span className="text-sm text-on-surface-variant bg-surface-container-high px-2 py-0.5 rounded">
                    {docType}
                  </span>
                  <span className="material-symbols-outlined text-sm text-on-surface-variant group-hover:text-primary-container transition-colors">
                    {isExpanded ? 'expand_less' : 'open_in_new'}
                  </span>
                </div>
                <p className="text-base font-semibold text-primary mb-1">{label}</p>
                {cit.court && (
                  <p className="text-sm text-on-surface-variant">{cit.court}{cit.year ? ` (${cit.year})` : ''}</p>
                )}
                {cit.paragraph != null && cit.paragraph > 0 && (
                  <p className="text-xs text-on-surface-variant/70 mt-1">Paragraph {cit.paragraph}</p>
                )}
                {cit.source && (
                  <p className="text-xs text-on-surface-variant/50 mt-1 truncate" title={cit.source}>
                    {displaySource}
                  </p>
                )}
              </div>
              {isExpanded && (
                <div className="mx-2 mb-2 p-3 bg-surface-container-lowest rounded-lg border border-outline-variant/20 text-xs text-on-surface-variant space-y-2">
                  {cit.source && <p><span className="font-semibold">Source:</span> {displaySource}</p>}
                  {cit.court && <p><span className="font-semibold">Court:</span> {cit.court}</p>}
                  {cit.year && <p><span className="font-semibold">Year:</span> {cit.year}</p>}
                  {cit.paragraph != null && <p><span className="font-semibold">Paragraph:</span> {cit.paragraph}</p>}
                  {cit.text && (
                    <div className="mt-2 pt-2 border-t border-outline-variant/20">
                      <p className="font-semibold mb-1">Chunk Content:</p>
                      <p className="text-on-surface/80 leading-relaxed whitespace-pre-wrap">{cit.text}</p>
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
      <div className="p-4 border-t border-outline-variant/20 bg-surface-container-lowest">
        <button
          type="button"
          onClick={() => {
            const text = citations.map(c => `${c.label || c.source || ''}`).join('\n');
            navigator.clipboard.writeText(text);
          }}
          className="w-full py-2 px-4 border border-outline-variant text-on-surface text-xs font-semibold tracking-[0.05em] rounded-lg hover:bg-surface-variant/30 transition-colors flex items-center justify-center gap-2 uppercase"
        >
          <span className="material-symbols-outlined text-lg">download</span>
          Export Citations
        </button>
      </div>
    </aside>
  );
}

export default CitationList;
