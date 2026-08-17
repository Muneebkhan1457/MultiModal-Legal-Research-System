import { Component } from 'react';

class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-background p-8">
          <div className="bg-surface-container-lowest rounded-xl border border-outline-variant/30 shadow-sm p-8 max-w-md w-full text-center">
            <span className="material-symbols-outlined text-5xl text-error mb-4">error</span>
            <h1 className="font-display text-2xl text-primary font-bold mb-2">Something went wrong</h1>
            <p className="text-sm text-on-surface-variant mb-6">
              An unexpected error occurred. Please refresh the page.
            </p>
            <button
              onClick={() => window.location.reload()}
              className="bg-primary text-on-primary text-xs font-semibold tracking-[0.05em] uppercase px-6 py-2.5 rounded-lg hover:bg-primary/90 transition-colors"
            >
              Refresh Page
            </button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}

export default ErrorBoundary;
