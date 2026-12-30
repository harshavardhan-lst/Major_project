import { Component, useSyncExternalStore, type ReactNode } from 'react'

export class ErrorBoundary extends Component<{ children: ReactNode }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  componentDidCatch(error: Error) {
    if (import.meta.env.DEV) console.error(error)
  }
  render() {
    if (!this.state.failed) return this.props.children
    return <main className="main-content">
      <h1>Unable to display this page</h1>
      <p>Reload to reconnect. Check inspection history before submitting an image again.</p>
      <button className="btn btn-primary" onClick={() => window.location.reload()}>Reload page</button>
    </main>
  }
}

function subscribe(update: () => void) {
  window.addEventListener('online', update)
  window.addEventListener('offline', update)
  return () => {
    window.removeEventListener('online', update)
    window.removeEventListener('offline', update)
  }
}

export function Connectivity() {
  const online = useSyncExternalStore(subscribe, () => navigator.onLine)
  return <div role="status">{!online && <div className="offline">Browser offline. Check your connection before retrying.</div>}</div>
}
