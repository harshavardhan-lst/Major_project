import { Activity, BookOpen, ChevronRight, ClipboardList, FlaskConical, Info, Landmark, LayoutDashboard, LogOut, Menu, Plus, Scale, ShieldCheck, UserRound, X } from 'lucide-react'
import { Suspense, useEffect, useRef, useState } from 'react'
import { Link, NavLink, Outlet, useNavigate, useLocation } from 'react-router-dom'
import { useResource } from '../hooks/useResource'
import { useAuth } from '../hooks/useAuth'
import { SystemContext, useSystemInfo } from '../hooks/useSystem'
import { api } from '../services/api'
import { modeLabels } from '../utils/display'

const inspectionNavigation = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/inspections/new', label: 'New inspection', icon: Plus },
  { to: '/inspections', label: 'Inspection history', icon: ClipboardList },
  { to: '/compare', label: 'Compare inspections', icon: Scale },
]

export default function AppShell() {
  const auth = useAuth()
  const navigate = useNavigate()
  const isAdmin = auth.session?.user.role === 'administrator'
  const home = isAdmin ? '/admin' : '/'
  const navigation = [
    ...(isAdmin ? [{ to: '/admin', label: 'Administration', icon: ShieldCheck }] : inspectionNavigation),
    { to: '/knowledge', label: 'Knowledge base', icon: BookOpen },
    { to: '/about', label: 'About project', icon: Info },
    { to: '/account', label: 'Your account', icon: UserRound },
  ]
  const [menuOpen, setMenuOpen] = useState(false)
  const sidebar = useRef<HTMLElement>(null)
  const toggle = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!menuOpen) return
    sidebar.current?.querySelector<HTMLAnchorElement>('nav a')?.focus()
    function escape(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        setMenuOpen(false)
        toggle.current?.focus()
      }
    }
    document.addEventListener('keydown', escape)
    return () => document.removeEventListener('keydown', escape)
  }, [menuOpen])
  const [preview, setPreview] = useState<{ id: string; file: File }>()
  const info = useSystemInfo()
  const health = useResource(api.health)
  const apiNotConnected = health.errorCode === 'api_not_connected'
  const { pathname } = useLocation()
  const current = navigation.find((item) => item.to === pathname)?.label ??
    (pathname.startsWith('/inspections/') ? 'Inspection report' : 'Workspace')
  function refresh() { health.retry(); info.retry() }
  const viewingReport = pathname.startsWith('/inspections/') && pathname !== '/inspections/new'

  return <SystemContext.Provider value={{
    info: info.data, health: health.data, loading: info.loading || health.loading,
    healthError: health.error, infoError: info.error, apiNotConnected, refresh,
  }}>
    <a className="skip-link" href="#main-content">Skip to content</a>
    <div className="app-shell">
      {menuOpen && <button type="button" className="mobile-backdrop" aria-label="Close navigation" onClick={() => setMenuOpen(false)} />}
      <aside ref={sidebar} className={`sidebar ${menuOpen ? 'sidebar-open' : ''}`} id="sidebar">
        <Link to={home} className="brand" onClick={() => setMenuOpen(false)}>
          <span className="brand-icon"><Landmark size={24} strokeWidth={2} /></span>
          <span><span className="brand-name">BridgeInspect <span>AI</span></span><span className="brand-subtitle">Engineering workspace</span></span>
        </Link>
        <nav className="navigation" aria-label="Main navigation">
          {navigation.map(({ to, label, icon: Icon }) =>
            <NavLink end={to !== '/inspections'} key={to} to={to} onClick={() => setMenuOpen(false)}
              className={({ isActive }) => `nav-link ${isActive && !(to === '/inspections' && pathname === '/inspections/new') ? 'nav-active' : ''}`}>
              <Icon size={19} strokeWidth={1.8} /><span>{label}</span>
            </NavLink>)}
        </nav>
        <button type="button" className="nav-link signout-link" data-leaves-inspection onClick={() => { void auth.logout(); navigate('/login', { replace: true }) }}><LogOut size={19} /> Sign out</button>
        <div className="sidebar-footer">
          <span className="sidebar-footer-icon"><Activity size={18} /></span>
          <div><strong>Inference mode</strong><small>{info.data ? modeLabels[info.data.inference_mode] : apiNotConnected ? 'Unavailable in preview' : 'Awaiting backend status'}</small></div>
        </div>
      </aside>
      <div className="shell-body">
        <header className="topbar">
          <div className="topbar-left">
            <button ref={toggle} className="icon-btn mobile-toggle" type="button" aria-label={menuOpen ? 'Close navigation' : 'Open navigation'} aria-expanded={menuOpen} aria-controls="sidebar" onClick={() => setMenuOpen((open) => !open)}>
              {menuOpen ? <X size={21} /> : <Menu size={21} />}
            </button>
            <div className="breadcrumbs"><span>Workspace</span><ChevronRight size={15} /><strong>{current}</strong></div>
          </div>
          <button className={`connection ${health.data ? 'connected' : health.error && !apiNotConnected ? 'disconnected' : ''}`} title="Refresh service status" onClick={refresh}>
            <span className="connection-dot" />{health.data ? 'Backend online' : apiNotConnected ? 'Frontend preview' : health.error ? 'Backend offline' : 'Checking backend'}
          </button>
        </header>
        <main id="main-content" className="main-content">
          {apiNotConnected && <div className="demo-banner preview-banner" role="status">
            <Info size={20} /><div><strong>Frontend preview</strong>
              <span>Image analysis, inspection history, and reports require a connected FastAPI backend.</span></div>
          </div>}
          {info.data?.synthetic && !viewingReport && <div className="demo-banner" role="note">
            <FlaskConical size={20} /><div><strong>Synthetic demonstration mode</strong>
              <span>Uploads are validated. Findings come from a generated fixture.</span></div>
          </div>}
          {info.data?.knowledge.status === 'initializing' && <div className="demo-banner preview-banner" role="status">
            <Activity size={20} /><div><strong>Preparing inspections</strong>
              <span>{info.data.knowledge.explanation}</span>
              {info.expired && <span>Automatic status checks have ended. Use Refresh service status to check again.</span>}</div>
          </div>}
          {info.data?.knowledge.status !== 'initializing' && info.data?.readiness.status === 'initializing' &&
            <div className="demo-banner preview-banner" role="status"><Activity size={20} /><div>
              <strong>Preparing inference</strong><span>{info.expired
                ? 'Automatic status checks have ended. Use Refresh service status to check again.'
                : 'The inference service is loading.'}</span></div></div>}
          <Suspense fallback={<p role="status">Loading page…</p>}><Outlet context={{ preview, setPreview }} /></Suspense>
        </main>
      </div>
    </div>
  </SystemContext.Provider>
}
