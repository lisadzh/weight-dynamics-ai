import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'
import './DesignSystem.css'
import './DesktopRefinement.css'
import './JournalPolish.css'

import './AuthComposition.css'
import './EditorialPolish.css'
import './GardenFinish.css'

if (window.location.pathname === '/admin/' || window.location.pathname === '/admin') {
  window.location.replace('/admin/index.html')
} else {
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <App />
    </StrictMode>,
  )
}
