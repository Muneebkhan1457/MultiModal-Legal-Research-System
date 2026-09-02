const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

async function fetchWithTimeout(url, options, timeout = 180000) {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeout);
  try {
    const res = await fetch(url, { ...options, signal: controller.signal });
    return res;
  } finally {
    clearTimeout(id);
  }
}

export async function uploadDocument(file, collection = 'client_documents') {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('collection', collection);

  const res = await fetchWithTimeout(`${API_BASE}/documents/upload`, {
    method: 'POST',
    body: formData,
  }, 60000);

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.message || 'Upload failed');
  }

  return res.json();
}

export async function getDocumentStatus(documentId) {
  const res = await fetchWithTimeout(`${API_BASE}/documents/${documentId}/status`, {}, 15000);

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.message || 'Status check failed');
  }

  return res.json();
}

export async function sendChatMessage(message, conversationId = null) {
  const body = { message };
  if (conversationId) {
    body.conversation_id = conversationId;
  }

  // Pipeline takes 60-90s. Use 3-minute timeout to avoid premature abort.
  const res = await fetchWithTimeout(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }, 180000);

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.message || 'Chat request failed');
  }

  return res.json();
}

export async function getPendingReviews() {
  const res = await fetchWithTimeout(`${API_BASE}/review/pending`);

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.message || 'Failed to fetch pending reviews');
  }

  return res.json();
}

export async function deleteDocument(documentId) {
  const res = await fetchWithTimeout(`${API_BASE}/documents/${documentId}`, {
    method: 'DELETE',
  });

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.message || 'Delete failed');
  }

  return res.json();
}

export async function submitReview(messageId, action, editedAnswer = null) {
  const body = { action };
  if (editedAnswer !== null) {
    body.edited_answer = editedAnswer;
  }

  const res = await fetchWithTimeout(`${API_BASE}/review/${messageId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.message || 'Review submission failed');
  }

  return res.json();
}

export async function resolveDocument(documentId, correctedText) {
  const res = await fetchWithTimeout(`${API_BASE}/documents/${documentId}/resolve`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ corrected_text: correctedText }),
  });

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.message || 'Resolution failed');
  }

  return res.json();
}

export async function listDocuments() {
  const res = await fetchWithTimeout(`${API_BASE}/documents`);

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.message || 'Failed to fetch documents');
  }

  return res.json();
}
