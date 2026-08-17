const STATUS_MAP = {
  processing: {
    label: 'Processing',
    className: 'bg-secondary-container/50 text-on-secondary-container border border-secondary-container',
  },
  indexed: {
    label: 'Indexed',
    className: 'bg-primary/10 text-primary border border-primary/20',
  },
  needs_manual_review: {
    label: 'Review Needed',
    className: 'bg-error-container text-on-error-container border border-error-container',
  },
  failed: {
    label: 'Failed',
    className: 'bg-error/10 text-error border border-error/20',
  },
};

function DocumentStatusBadge({ status }) {
  const config = STATUS_MAP[status] || {
    label: status || 'Unknown',
    className: 'bg-surface-container-high text-on-surface-variant border border-outline-variant/30',
  };

  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium ${config.className}`}>
      {config.label}
    </span>
  );
}

export default DocumentStatusBadge;
