import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import { ErrorBoundary, Connectivity } from './components/AppStatus'
import App from './App'
import './styles.css'

createRoot(document.getElementById('root')!, { onCaughtError: () => { /* ErrorBoundary handles development logging. */ } }).render(
  <StrictMode><ErrorBoundary><Connectivity /><BrowserRouter><App /></BrowserRouter></ErrorBoundary></StrictMode>,
)
