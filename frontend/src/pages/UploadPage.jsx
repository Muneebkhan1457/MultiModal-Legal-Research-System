import { useState, useEffect, useRef } from 'react';
import usePersistentState from '../hooks/usePersistentState.js';
import FileUploadBox from '../components/FileUploadBox.jsx';
import DocumentStatusBadge from '../components/DocumentStatusBadge.jsx';
import { getDocumentStatus, deleteDocument, resolveDocument, listDocuments } from '../api/client.js';

const TABS = [
  { key: 'case_law', label: 'Law Cases', icon: 'gavel' },
  { key: 'statutes', label: 'Statutes', icon: 'menu_book' },
  { key: 'client_documents', label: 'Client Documents', icon: 'folder' },
];

function relativeTime(timestamp) {
  if (!timestamp) return '-';
  const ts = typeof timestamp === 'string' ? new Date(timestamp).getTime() : timestamp;
  if (isNaN(ts)) return '-';
  const diff = Math.floor((Date.now() - ts) / 1000);
  if (diff < 0) return 'Just now';
  if (diff < 60) return 'Just now';
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return `${Math.floor(diff / 86400)}d ago`;
}

function fileTypeFromName(name) {
  const ext = name.split('.').pop().toLowerCase();
  const map = { pdf: 'PDF', docx: 'DOCX', txt: 'TXT', jpg: 'Image', jpeg: 'Image', png: 'Image', tiff: 'Image', bmp: 'Image' };
  return map[ext] || ext.toUpperCase();
}

function UploadPage() {
  const [activeTab, setActiveTab] = usePersistentState('upload_active_tab', 'case_law');
  const [documents, setDocuments] = useState([]);
  const [resolvingDoc, setResolvingDoc] = useState(null);
  const [correctedText, setCorrectedText] = useState('');
  const [resolvingLoading, setResolvingLoading] = useState(false);
  const [fetchingTextId, setFetchingTextId] = useState(null);

  const docsRef = useRef(documents);
  docsRef.current = documents;

  async function handleStartResolve(doc) {
    try {
      setFetchingTextId(doc.document_id);
      const details = await getDocumentStatus(doc.document_id);
      setResolvingDoc(doc);
      setCorrectedText(details.extracted_text || '');
    } catch (err) {
      alert('Failed to load document text for review: ' + err.message);
    } finally {
      setFetchingTextId(null);
    }
  }

  async function handleSaveResolve() {
    if (!resolvingDoc) return;
    try {
      setResolvingLoading(true);
      await resolveDocument(resolvingDoc.document_id, correctedText);
      setDocuments(prev => prev.map(d =>
        d.document_id === resolvingDoc.document_id ? { ...d, status: 'processing' } : d
      ));
      setResolvingDoc(null);
      setCorrectedText('');
    } catch (err) {
      alert('Failed to save resolution: ' + err.message);
    } finally {
      setResolvingLoading(false);
    }
  }

  // Load documents from backend on mount
  useEffect(() => {
    async function loadDocs() {
      try {
        const list = await listDocuments();
        const formatted = list.map(d => ({
          ...d,
          uploadedAt: d.created_at ? new Date(d.created_at).getTime() : Date.now(),
        }));
        setDocuments(formatted);
      } catch (err) {
        console.error('Failed to load documents from backend:', err);
      }
    }
    loadDocs();
  }, []);

  function handleUploadComplete(doc) {
    setDocuments(prev => [{ ...doc, uploadedAt: Date.now(), collection: activeTab }, ...prev]);
  }

  useEffect(() => {
    let mounted = true;
    const timer = setInterval(async () => {
      const current = docsRef.current;
      const processing = current.filter(d => d.status === 'processing');
      if (processing.length === 0) return;

      for (const doc of processing) {
        try {
          const updated = await getDocumentStatus(doc.document_id);
          if (mounted) {
            setDocuments(prev =>
              prev.map(d =>
                d.document_id === updated.document_id ? { ...d, ...updated } : d
              )
            );
          }
        } catch {
        }
      }
    }, 3000);

    return () => { mounted = false; clearInterval(timer); };
  }, []);

  async function handleDelete(docId) {
    if (!window.confirm('Delete this document from Qdrant and disk?')) return;
    try {
      await deleteDocument(docId);
      setDocuments(prev => prev.filter(d => d.document_id !== docId));
    } catch (err) {
      // If backend says not found, just remove from local list
      if (err.message?.includes('not found') || err.message?.includes('404')) {
        setDocuments(prev => prev.filter(d => d.document_id !== docId));
      } else {
        alert('Delete failed: ' + err.message);
      }
    }
  }

  const tabDocs = documents.filter(d => (d.collection || 'client_documents') === activeTab);
  const needsReviewDocs = tabDocs.filter(d => d.status === 'needs_manual_review');
  const needsReviewCount = needsReviewDocs.length;

  return (
    <div className="w-full max-w-[1280px] mx-auto px-[16px] md:px-[64px] py-8 md:py-12">
      <header className="mb-8">
        <h1 className="font-display text-3xl md:text-5xl text-primary mb-2 font-bold">
          Vault
        </h1>
        <p className="text-lg text-on-surface-variant">
          Upload and manage your legal documents by category.
        </p>
      </header>

      <div className="flex gap-1 mb-8 bg-surface-container-low rounded-xl p-1">
        {TABS.map(tab => (
          <button
            key={tab.key}
            onClick={() => setActiveTab(tab.key)}
            className={`flex items-center gap-2 px-4 py-2.5 rounded-lg text-sm font-semibold transition-all ${
              activeTab === tab.key
                ? 'bg-primary text-on-primary shadow-sm'
                : 'text-on-surface-variant hover:text-primary hover:bg-surface-container'
            }`}
          >
            <span className="material-symbols-outlined text-lg">{tab.icon}</span>
            {tab.label}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-8 flex flex-col gap-8">
          <FileUploadBox onUploadComplete={handleUploadComplete} collection={activeTab} />

          <section className="bg-surface/80 backdrop-blur-xl border border-outline-variant/20 shadow-[0px_4px_12px_rgba(15,23,42,0.03)] rounded-xl p-6">
            <div className="flex justify-between items-center mb-6">
              <h3 className="font-display text-2xl text-primary font-semibold">
                {TABS.find(t => t.key === activeTab)?.label || 'Documents'}
              </h3>
              <span className="text-xs text-on-surface-variant font-semibold">
                {tabDocs.length} document{tabDocs.length !== 1 ? 's' : ''}
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-outline-variant/20">
                    <th className="py-3 px-4 text-xs font-semibold tracking-[0.05em] text-on-surface-variant uppercase">Name</th>
                    <th className="py-3 px-4 text-xs font-semibold tracking-[0.05em] text-on-surface-variant uppercase">Type</th>
                    <th className="py-3 px-4 text-xs font-semibold tracking-[0.05em] text-on-surface-variant uppercase">Date</th>
                    <th className="py-3 px-4 text-xs font-semibold tracking-[0.05em] text-on-surface-variant uppercase">Status</th>
                    <th className="py-3 px-4 text-xs font-semibold tracking-[0.05em] text-on-surface-variant uppercase text-right">Action</th>
                  </tr>
                </thead>
                <tbody>
                  {tabDocs.length === 0 ? (
                    <tr>
                      <td colSpan={5} className="py-8 text-center text-sm text-on-surface-variant">
                        No documents in this category yet.
                      </td>
                    </tr>
                  ) : (
                    tabDocs.map((doc) => (
                      <tr key={doc.document_id} className="border-b border-outline-variant/10 hover:bg-surface-container-lowest/50 transition-colors">
                        <td className="py-4 px-4">
                          <div className="flex items-center gap-3">
                            <span className="material-symbols-outlined text-on-surface-variant">description</span>
                            <span className="text-sm font-semibold text-primary truncate max-w-[220px]">{doc.filename}</span>
                          </div>
                        </td>
                        <td className="py-4 px-4 text-base text-on-surface-variant">{fileTypeFromName(doc.filename)}</td>
                        <td className="py-4 px-4 text-base text-on-surface-variant">
                          {doc.uploadedAt ? relativeTime(doc.uploadedAt) : '-'}
                        </td>
                        <td className="py-4 px-4">
                          <DocumentStatusBadge status={doc.status} />
                        </td>
                        <td className="py-4 px-4 text-right">
                          <button
                            onClick={() => handleDelete(doc.document_id)}
                            className="text-error hover:bg-error/5 p-1 rounded transition-colors"
                            title="Delete document"
                          >
                            <span className="material-symbols-outlined text-sm">delete</span>
                          </button>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </div>

        <div className="lg:col-span-4 flex flex-col gap-6">
          <aside className={`bg-surface/80 backdrop-blur-xl border shadow-[0px_4px_12px_rgba(15,23,42,0.03)] rounded-xl p-6 border-l-4 ${needsReviewCount > 0 ? 'border-l-error' : 'border-l-outline-variant'}`}>
            <div className="flex items-start justify-between mb-4">
              <div className="flex items-center gap-2 text-error">
                <span className="material-symbols-outlined" style={{ fontVariationSettings: "'FILL' 1" }}>warning</span>
                <h3 className="text-xs font-semibold tracking-[0.05em] uppercase font-bold">Needs Review</h3>
              </div>
              <span className={`text-xs font-bold px-2 py-1 rounded-full ${needsReviewCount > 0 ? 'bg-error-container text-on-error-container' : 'bg-surface-container-high text-on-surface-variant'}`}>
                {needsReviewCount}
              </span>
            </div>
            {needsReviewCount > 0 ? (
              <ul className="space-y-3">
                {needsReviewDocs.map(doc => (
                  <li key={doc.document_id} className="flex items-center justify-between p-3 bg-surface-container-lowest rounded-lg border border-outline-variant/10">
                    <span className="text-xs font-semibold text-primary truncate max-w-[150px]">{doc.filename}</span>
                    <button
                      onClick={() => handleStartResolve(doc)}
                      className="text-primary text-xs font-semibold hover:underline ml-2"
                      disabled={fetchingTextId !== null}
                    >
                      {fetchingTextId === doc.document_id ? 'Loading...' : 'Resolve'}
                    </button>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-sm text-on-surface-variant">No documents need review.</p>
            )}
          </aside>

          <aside className="bg-surface/80 backdrop-blur-xl border border-outline-variant/20 shadow-[0px_4px_12px_rgba(15,23,42,0.03)] rounded-xl p-6">
            <h3 className="text-xs font-semibold tracking-[0.05em] text-primary mb-4 flex items-center gap-2 uppercase">
              <span className="material-symbols-outlined text-on-surface-variant">cloud</span>
              Vault Storage
            </h3>
            <div className="w-full bg-surface-container-high rounded-full h-2 mb-2 overflow-hidden">
              <div className="bg-primary h-2 rounded-full" style={{ width: '45%' }} />
            </div>
            <div className="flex justify-between text-xs font-semibold text-on-surface-variant">
              <span>45 GB Used</span>
              <span>100 GB Total</span>
            </div>
          </aside>
        </div>
      </div>

      {resolvingDoc && (
        <div className="fixed inset-0 bg-black/50 backdrop-blur-sm flex items-center justify-center z-50 p-4">
          <div className="bg-surface border border-outline-variant/30 rounded-2xl shadow-2xl max-w-2xl w-full p-6 flex flex-col gap-4">
            <div className="flex justify-between items-center">
              <h3 className="font-display text-xl text-primary font-bold">
                Manual OCR Correction
              </h3>
              <button
                onClick={() => setResolvingDoc(null)}
                className="text-on-surface-variant hover:text-primary transition-colors"
              >
                <span className="material-symbols-outlined">close</span>
              </button>
            </div>
            <div>
              <p className="text-sm font-semibold text-primary mb-1">
                File: {resolvingDoc.filename}
              </p>
              <p className="text-xs text-on-surface-variant">
                Confirm or correct the extracted OCR text below before saving to the index.
              </p>
            </div>
            <textarea
              value={correctedText}
              onChange={e => setCorrectedText(e.target.value)}
              className="w-full h-80 border border-outline-variant/30 rounded-xl p-4 text-base focus:outline-none focus:border-primary bg-surface-container-lowest resize-none text-on-surface leading-relaxed"
              placeholder="Enter corrected document text here..."
              dir={/[^\x00-\x7F]/.test(correctedText) ? 'rtl' : 'ltr'}
            />
            <div className="flex justify-end gap-3 mt-2">
              <button
                onClick={() => setResolvingDoc(null)}
                className="px-4 py-2 border border-outline-variant/30 rounded-lg text-sm font-semibold hover:bg-surface-container transition-colors"
                disabled={resolvingLoading}
              >
                Cancel
              </button>
              <button
                onClick={handleSaveResolve}
                className="px-5 py-2 bg-primary text-on-primary rounded-lg text-sm font-semibold hover:bg-primary-container hover:text-on-primary-container shadow-sm transition-all flex items-center gap-2"
                disabled={resolvingLoading}
              >
                {resolvingLoading && (
                  <span className="w-4 h-4 border-2 border-on-primary border-t-transparent rounded-full animate-spin" />
                )}
                Save & Index
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default UploadPage;
