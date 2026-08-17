import { useState, useEffect } from 'react';

export default function usePersistentState(key, defaultValue, useSession = false) {
  const storage = useSession ? sessionStorage : localStorage;

  const [state, setState] = useState(() => {
    try {
      const stored = storage.getItem(key);
      return stored ? JSON.parse(stored) : defaultValue;
    } catch {
      return defaultValue;
    }
  });

  useEffect(() => {
    try {
      storage.setItem(key, JSON.stringify(state));
    } catch {
    }
  }, [key, state, storage]);

  return [state, setState];
}
