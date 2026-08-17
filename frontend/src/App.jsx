import { useState } from 'react';
import { Routes, Route, NavLink } from 'react-router-dom';
import ChatPage from './pages/ChatPage.jsx';
import UploadPage from './pages/UploadPage.jsx';
import ReviewPage from './pages/ReviewPage.jsx';

const navItems = [
  { to: '/chat', label: 'Research', icon: 'travel_explore' },
  { to: '/upload', label: 'Vault', icon: 'inventory_2' },
  { to: '/review', label: 'Audit', icon: 'fact_check' },
];

function NotFound() {
  return (
    <div className="flex items-center justify-center min-h-[60vh]">
      <div className="text-center">
        <span className="material-symbols-outlined text-5xl text-on-surface-variant/40 mb-4">map</span>
        <h1 className="font-display text-3xl text-primary font-bold mb-2">Page not found</h1>
        <p className="text-sm text-on-surface-variant">This route does not exist.</p>
        <NavLink to="/chat" className="inline-block mt-4 text-xs font-semibold tracking-[0.05em] uppercase text-primary hover:underline">
          Go to Research
        </NavLink>
      </div>
    </div>
  );
}

function App() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  return (
    <div className="min-h-screen flex flex-col bg-background text-on-surface">
      <nav className="sticky top-0 z-50 bg-surface/80 backdrop-blur-md border-b border-outline-variant/20 shadow-sm">
        <div className="mx-auto flex items-center justify-between w-full max-w-[1280px] px-[16px] md:px-[64px] py-4">
          <div className="flex items-center gap-8">
            <span className="font-display text-2xl md:text-headline-sm font-bold text-primary">
              Legal RAG
            </span>
            <div className="hidden md:flex items-center gap-6">
              {navItems.map(({ to, label }) => (
                <NavLink
                  key={to}
                  to={to}
                  className={({ isActive }) =>
                    `text-xs font-semibold tracking-[0.05em] uppercase transition-colors duration-200 pb-1 ${
                      isActive
                        ? 'text-primary border-b-2 border-primary font-bold'
                        : 'text-on-surface-variant hover:text-primary'
                    }`
                  }
                >
                  {label}
                </NavLink>
              ))}
            </div>
          </div>
          <div className="flex items-center gap-4">
            <button
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              className="md:hidden w-8 h-8 rounded-full border border-outline-variant bg-surface-container-low flex items-center justify-center"
            >
              <span className="material-symbols-outlined text-sm text-on-surface-variant">
                {mobileMenuOpen ? 'close' : 'menu'}
              </span>
            </button>
          </div>
        </div>
        {mobileMenuOpen && (
          <div className="md:hidden border-t border-outline-variant/20 bg-surface/95 backdrop-blur-md">
            <div className="flex flex-col px-[16px] py-3 gap-1">
              {navItems.map(({ to, label, icon }) => (
                <NavLink
                  key={to}
                  to={to}
                  onClick={() => setMobileMenuOpen(false)}
                  className={({ isActive }) =>
                    `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-semibold transition-colors ${
                      isActive
                        ? 'bg-primary/5 text-primary'
                        : 'text-on-surface-variant hover:bg-surface-container-low'
                    }`
                  }
                >
                  <span className="material-symbols-outlined text-lg">{icon}</span>
                  {label}
                </NavLink>
              ))}
            </div>
          </div>
        )}
      </nav>
      <main className="flex-1">
        <Routes>
          <Route path="/" element={<ChatPage />} />
          <Route path="/chat" element={<ChatPage />} />
          <Route path="/upload" element={<UploadPage />} />
          <Route path="/review" element={<ReviewPage />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>
    </div>
  );
}

export default App;
