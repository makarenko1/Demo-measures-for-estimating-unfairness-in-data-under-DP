import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App.tsx';
import './index.css';

// For screenshots: /?paper hides the check marks and the pulse on the step numbers.
if (new URLSearchParams(window.location.search).has('paper')) document.documentElement.classList.add('paper');

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
