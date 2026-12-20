import { Navigate, Outlet, Route, Routes, useOutletContext, useLocation } from 'react-router-dom'
import { EmptyState, LoadingBlock } from './components/ui'
import { useAuth } from './hooks/useAuth'
import AuthProvider from './layouts/AuthProvider'
import AppShell from './layouts/AppShell'
import Landing from './pages/Landing'
import About from './pages/About'
import Dashboard from './pages/Dashboard'
import CompareInspections from './pages/CompareInspections'
import History from './pages/History'
import InspectionResult from './pages/InspectionResult'
import Knowledge from './pages/Knowledge'
import NewInspection from './pages/NewInspection'
import { Profile, SignIn } from './pages/Account'
import Admin from './pages/Admin'
import type { Role } from './types/api'

function ProtectedWorkspace() {
  const { session, checking, expired, logoutFailed, issue } = useAuth()
  const { pathname } = useLocation()
  if (checking) return <main className="account-screen"><LoadingBlock label="Checking session" /></main>
  if (!session && pathname === '/' && !expired && !logoutFailed) return <Landing issue={issue} />
  if (!session) return <Navigate to="/login" replace />
  return <AppShell key={session.user.user_id} />
}

function RoleGate({ role }: { role: Role }) {
  const { session } = useAuth()
  const workspace = useOutletContext()
  if (session?.user.role === role) return <Outlet context={workspace} />
  return <Navigate to={role === 'engineer' ? '/admin' : '/'} replace />
}

export default function App() {
  return <AuthProvider><Routes>
    <Route path="/login" element={<SignIn key="login" />} />
    <Route path="/register" element={<SignIn register key="register" />} />
    <Route element={<ProtectedWorkspace />}>
      <Route element={<RoleGate role="engineer" />}>
        <Route index element={<Dashboard />} />
        <Route path="/inspections" element={<History />} />
        <Route path="/compare" element={<CompareInspections />} />
        <Route path="/inspections/new" element={<NewInspection />} />
        <Route path="/inspections/:id" element={<InspectionResult />} />
      </Route>
      <Route element={<RoleGate role="administrator" />}><Route path="/admin" element={<Admin />} /></Route>
      <Route path="/account" element={<Profile />} />
      <Route path="/knowledge" element={<Knowledge />} />
      <Route path="/about" element={<About />} />
      <Route path="*" element={<EmptyState title="Page not found" description="Choose a destination in the workspace navigation." />} />
    </Route>
  </Routes></AuthProvider>
}
