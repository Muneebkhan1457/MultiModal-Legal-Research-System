import { useState, useRef } from 'react';
import { uploadDocument } from '../api/client.js';

const ALLOWED_TYPES = [
  'application/pdf',
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  'text/plain',
  'image/jpeg',
  'image/png',
  'image/tiff',
  'image/bmp',
];
const ALLOWED_EXTENSIONS = '.pdf,.docx,.txt,.jpg,.jpeg,.png,.tiff,.bmp';
const MAX_SIZE = 50 * 1024 * 1024; // 50 MB

function FileUploadBox({ onUploadComplete, collection = 'client_documents' }) {
  const [state, setState] = useState('idle'); // idle | dragging | uploading | success | error
  const [errorMsg, setErrorMsg] = useState('');
  const [fileName, setFileName] = useState('');
  const inputRef = useRef(null);

  function reset() {
    setState('idle');
    setErrorMsg('');
    setFileName('');
  }

  function validateFile(file) {
    if (!file) return 'No file selected';
    if (!ALLOWED_TYPES.includes(file.type) && !ALLOWED_EXTENSIONS.includes(file.name.toLowerCase().slice(file.name.lastIndexOf('.')))) {
      return 'Unsupported file type. Allowed: PDF, DOCX, TXT, JPG, PNG, TIFF, BMP.';
    }
    if (file.size > MAX_SIZE) {
      return 'File too large. Maximum size is 50 MB.';
    }
    return null;
  }

  async function handleFile(file) {
    const validationError = validateFile(file);
    if (validationError) {
      setState('error');
      setErrorMsg(validationError);
      return;
    }

    setState('uploading');
    setFileName(file.name);

    try {
      const result = await uploadDocument(file, collection);
      setState('success');
      setFileName(result.filename);
      if (onUploadComplete) {
        onUploadComplete(result);
      }
      setTimeout(reset, 4000);
    } catch (err) {
      setState('error');
      setErrorMsg(err.message || 'Upload failed. Backend may be offline.');
    }
  }

  function handleDrop(e) {
    e.preventDefault();
    setState('idle');
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  }

  function handleDragOver(e) {
    e.preventDefault();
    setState('dragging');
  }

  function handleDragLeave() {
    setState('idle');
  }

  function handleBrowseClick() {
    inputRef.current?.click();
  }

  function handleInputChange(e) {
    const file = e.target.files[0];
    if (file) handleFile(file);
    e.target.value = '';
  }

  const isDroppable = state === 'idle' || state === 'dragging';

  return (
    <section
      onDrop={isDroppable ? handleDrop : undefined}
      onDragOver={isDroppable ? handleDragOver : undefined}
      onDragLeave={isDroppable ? handleDragLeave : undefined}
      className={`bg-surface/80 backdrop-blur-xl rounded-xl p-8 border-dashed border-2 transition-colors flex flex-col items-center justify-center min-h-[260px] ${
        state === 'dragging'
          ? 'border-primary bg-primary/5'
          : state === 'error'
          ? 'border-error bg-error/5'
          : state === 'success'
          ? 'border-primary'
          : 'border-outline-variant/40 hover:border-primary/50'
      } ${isDroppable ? 'cursor-pointer' : ''}`}
    >
      {state === 'uploading' && (
        <div className="flex flex-col items-center gap-4">
          <div className="w-12 h-12 rounded-full border-4 border-outline-variant/30 border-t-primary animate-spin" />
          <p className="text-sm text-on-surface-variant">Uploading <span className="font-medium text-primary">{fileName}</span>&hellip;</p>
        </div>
      )}

      {state === 'success' && (
        <div className="flex flex-col items-center gap-3">
          <div className="w-14 h-14 rounded-full bg-primary/10 flex items-center justify-center">
            <span className="material-symbols-outlined text-primary text-3xl" style={{ fontVariationSettings: "'FILL' 1" }}>check_circle</span>
          </div>
          <div className="text-center">
            <p className="text-sm font-semibold text-primary">{fileName}</p>
            <p className="text-xs text-on-surface-variant mt-1">Uploaded successfully &mdash; processing started</p>
          </div>
        </div>
      )}

      {state === 'error' && (
        <div className="flex flex-col items-center gap-3">
          <div className="w-14 h-14 rounded-full bg-error/10 flex items-center justify-center">
            <span className="material-symbols-outlined text-error text-3xl">error</span>
          </div>
          <div className="text-center">
            <p className="text-sm text-error">{errorMsg}</p>
            <button onClick={reset} className="mt-2 text-xs font-semibold text-primary hover:underline">Try again</button>
          </div>
        </div>
      )}

      {(state === 'idle' || state === 'dragging') && (
        <>
          <div className={`w-14 h-14 rounded-full bg-surface-container-low flex items-center justify-center mb-4 transition-transform duration-300 ${state === 'dragging' ? 'scale-110' : ''}`}>
            <span className="material-symbols-outlined text-primary text-3xl">upload_file</span>
          </div>
          <h2 className="font-display text-2xl text-primary mb-1 font-semibold">Document Ingestion</h2>
          <p className="text-base text-on-surface-variant text-center max-w-md mb-5">
            {state === 'dragging'
              ? 'Drop your file here'
              : 'Drag and drop legal files here, or click to browse. Supported formats: PDF, DOCX, TXT, PNG, JPEG.'}
          </p>
          <button
            onClick={handleBrowseClick}
            className="bg-surface-container-low text-primary border border-outline-variant/30 text-xs font-semibold tracking-[0.05em] uppercase px-6 py-2.5 rounded-lg hover:bg-surface-container transition-colors shadow-sm"
          >
            Select Files
          </button>
          <input
            ref={inputRef}
            type="file"
            accept={ALLOWED_EXTENSIONS}
            onChange={handleInputChange}
            className="hidden"
          />
        </>
      )}
    </section>
  );
}

export default FileUploadBox;
