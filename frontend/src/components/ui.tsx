import { AlertCircle, ArrowUpRight, ChevronDown, CircleCheck, CircleHelp, FileSearch, FlaskConical, Info, LoaderCircle, TriangleAlert } from 'lucide-react'
import type { ReactNode, ToggleEventHandler } from 'react'
import { Link } from 'react-router-dom'
import type { ReviewStatus, RunKind, Severity } from '../types/api'
import { reviewLabels } from '../utils/display'

export function SeverityBadge({ level }: { level: Severity }) {
  const Icon = { Low: CircleCheck, Moderate: Info, High: TriangleAlert, Uncertain: CircleHelp }[level]
  return <span className={`badge severity-${level.toLowerCase()}`}><Icon size={14} aria-hidden="true" />{level}</span>
}

export function ReportField({ label, children }: { label: string; children?: ReactNode }) {
  return <div className="report-field"><dt>{label}</dt><dd>{children || 'Unavailable'}</dd></div>
}

export function Disclosure({ title, note, children, onToggle, print = true }: {
  title: string; note?: string; children: ReactNode; onToggle?: ToggleEventHandler<HTMLDetailsElement>; print?: boolean
}) {
  return <details className="report-disclosure" data-print-expand={print || undefined} onToggle={onToggle}>
    <summary><span><strong>{title}</strong>{note && <small>{note}</small>}</span><ChevronDown size={18} aria-hidden="true" /></summary>
    <div className="disclosure-content">{children}</div>
  </details>
}

export function ReviewBadge({ status }: { status: ReviewStatus }) {
  return <span className={`badge review-${status}`}>{reviewLabels[status]}</span>
}

export function ProvenanceBadge({ kind }: { kind: RunKind }) {
  return <span className={`badge ${kind === 'synthetic' ? 'is-synthetic' : 'is-model'}`}>
    {kind === 'synthetic' ? <FlaskConical size={13} /> : <span className="badge-dot" />}
    {kind === 'synthetic' ? 'Synthetic' : 'Model inference'}
  </span>
}

export function SectionHeading({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return <div className="section-heading">
    <div><h2>{title}</h2>{children && <p>{children}</p>}</div>{action}
  </div>
}

export function PageHeading({ title, description, action }: { title: string; description?: string; action?: ReactNode }) {
  return <div className="page-heading"><div><h1>{title}</h1>{description && <p>{description}</p>}</div>{action}</div>
}

export function ErrorNotice({ message, retry }: { message: string; retry?: () => void }) {
  return <div role="alert" className="error-notice">
    <AlertCircle size={19} /><div>{message}</div>
    {retry && <button className="btn btn-quiet" type="button" onClick={retry}>Try again</button>}
  </div>
}

export function EmptyState({ title, description, action }: { title: string; description: string; action?: boolean }) {
  return <div className="empty-state"><span className="empty-icon"><FileSearch size={24} /></span>
    <h3>{title}</h3><p>{description}</p>
    {action && <Link className="btn btn-secondary" to="/inspections/new">New inspection <ArrowUpRight size={15} /></Link>}
  </div>
}

export function LoadingBlock({ label = 'Loading' }: { label?: string }) {
  return <div className="loading-block" role="status" aria-label={label}><span className="skeleton" /><span className="skeleton" /><span className="skeleton" /></div>
}

export function BusyLabel({ children }: { children: ReactNode }) {
  return <span className="busy-label"><LoaderCircle className="spinner" size={17} aria-hidden="true" />{children}</span>
}
