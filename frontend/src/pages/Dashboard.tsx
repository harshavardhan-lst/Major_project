import { Activity, ArrowRight, BookOpen, CheckCircle2, ClipboardList, Clock3, Cpu, Layers3, Plus } from 'lucide-react'
import { lazy, Suspense, useCallback, useState } from 'react'
import { Link } from 'react-router-dom'
import InspectionTable from '../components/InspectionTable'
import { EmptyState, ErrorNotice, LoadingBlock, SectionHeading } from '../components/ui'
import { useResource } from '../hooks/useResource'
import { useSystem } from '../hooks/useSystem'
import { api } from '../services/api'
import type { RunKind } from '../types/api'
import { labelText, modeLabels, serviceLabels, severityOrder } from '../utils/display'

const DistributionChart = lazy(() => import('../components/DistributionChart'))
const colors = ['#32856e', '#bf852c', '#c7525b', '#71829d']

export default function Dashboard() {
  const system = useSystem()
  const [scope, setScope] = useState<'all' | RunKind>('all')
  const [distribution, setDistribution] = useState<'severity' | 'damage'>('severity')
  const load = useCallback((signal: AbortSignal) => api.statistics(scope, signal), [scope])
  const records = useResource(load)
  const statistics = records.data
  const chartData = distribution === 'severity'
    ? severityOrder.map((name, index) => ({ name, count: statistics?.by_severity[name] ?? 0, color: colors[index] }))
    : Object.entries(statistics?.by_damage ?? {}).sort(([a], [b]) => a.localeCompare(b))
      .map(([label, count]) => ({ name: labelText(label), count, color: '#3f6fa8' }))
  const metrics = [
    { label: 'Total inspections', value: statistics?.total, icon: ClipboardList, tone: 'blue',
      detail: statistics && scope === 'all' ? `${statistics.by_run_kind.synthetic ?? 0} synthetic · ${statistics.by_run_kind.model ?? 0} model` : 'Records in this view' },
    { label: 'Pending reviews', value: statistics && statistics.total - statistics.reviewed, icon: Clock3, tone: 'amber', detail: 'Awaiting review completion' },
    { label: 'Reviewed inspections', value: statistics?.reviewed, icon: CheckCircle2, tone: 'green', detail: 'Engineer review recorded' },
    { label: 'Indexed sources', value: system.info?.knowledge.source_count, icon: Layers3, tone: 'slate', detail: system.info?.knowledge.status === 'ready' ? 'Engineering knowledge ready' : 'Knowledge index status' },
  ]

  return <div className="page-stack dashboard">
    <section className="dashboard-hero">
      <div className="hero-inner">
        <div className="hero-context"><Activity size={16} /> Inspection workspace</div>
        <h1>Inspection dashboard</h1>
        <p>Review bridge image observations, engineering evidence, and inspector decisions in one workspace.</p>
        <Link className="btn btn-hero" to="/inspections/new"><Plus size={19} /> {system.apiNotConnected ? 'View inspection form' : 'Start new inspection'} <ArrowRight size={16} /></Link>
      </div>
    </section>
    <div className="overview-heading">
      <h2>Overview</h2>
      <div className="segmented" aria-label="Inspection provenance filter">
        {([['all', 'All records'], ['model', 'Model'], ['synthetic', 'Synthetic']] as const).map(([value, label]) =>
          <button key={value} type="button" aria-pressed={scope === value} onClick={() => setScope(value)}>{label}</button>)}
      </div>
    </div>
    {records.error && records.errorCode !== 'api_not_connected' && <ErrorNotice message={records.error} retry={records.retry} />}
    <div className="metric-grid">
      {metrics.map(({ label, value, icon: Icon, tone, detail }) => <article className="panel metric" key={label}>
        <span className={`metric-icon tone-${tone}`}><Icon size={19} /></span>
        <div><h3>{label}</h3><strong>{value ?? '—'}</strong><small>{detail}</small></div>
      </article>)}
    </div>
    <div className="dashboard-grid">
      <section className="panel content-panel">
        <SectionHeading title="Inspection distribution" action={<div className="segmented" aria-label="Distribution type">
          <button type="button" aria-pressed={distribution === 'severity'} onClick={() => setDistribution('severity')}>Severity</button>
          <button type="button" aria-pressed={distribution === 'damage'} onClick={() => setDistribution('damage')}>Damage</button>
        </div>}>{distribution === 'severity' ? 'Visual severity across the selected records' : 'Damage labels across the selected records'}</SectionHeading>
        {records.loading ? <LoadingBlock label="Loading inspection distribution" /> :
          !statistics?.total || !chartData.length ? <EmptyState title="No distribution available" description="Charts use saved inspection records in the selected view." /> :
            <Suspense fallback={<LoadingBlock label="Loading inspection chart" />}><DistributionChart data={chartData} /></Suspense>}
      </section>
      <section className="panel content-panel system-panel">
        <SectionHeading title="System status">Current backend and evidence services</SectionHeading>
        <div className="system-list">
          <div className="system-row"><span className="system-icon"><Activity size={18} /></span><div><strong>FastAPI backend</strong><small>{system.health ? 'Connected' : system.apiNotConnected ? 'Connection required' : system.healthError ? 'Unreachable' : 'Checking connection'}</small></div><span className={`connection-dot ${system.health ? 'status-green' : system.healthError && !system.apiNotConnected ? 'status-red' : ''}`} /></div>
          <div className="system-row"><span className="system-icon"><Cpu size={18} /></span><div><strong>{system.info ? `${modeLabels[system.info.inference_mode]} inference` : 'Inference service'}</strong><small>{system.info ? serviceLabels[system.info.readiness.inference] : system.infoError ?? 'Waiting for model information'}</small></div></div>
          <div className="system-row"><span className="system-icon"><BookOpen size={18} /></span><div><strong>Knowledge base</strong><small>{system.info ? serviceLabels[system.info.readiness.knowledge] : 'Waiting for backend'}</small></div></div>
        </div>
        {system.info && <p className="muted-note">Database {serviceLabels[system.info.readiness.database].toLowerCase()}</p>}
        {system.info?.readiness.status === 'degraded' && system.info.readiness.knowledge !== 'ready' && <p className="muted-note" role="status">
          Engineering references are unavailable. {system.info.knowledge.explanation}
        </p>}
        <Link to="/knowledge" className="text-link">View knowledge base <ArrowRight size={15} /></Link>
      </section>
    </div>
    <section className="panel content-panel recent-panel">
      <SectionHeading title="Recent inspections" action={<Link to="/inspections" className="text-link">View history <ArrowRight size={16} /></Link>}>Latest reports in the selected view</SectionHeading>
      {records.loading ? <LoadingBlock label="Loading recent inspections" /> :
        statistics?.recent.length ? <InspectionTable records={statistics.recent} /> :
          records.error ? <EmptyState title="Inspection history unavailable" description={
            records.errorCode === 'api_not_connected' ? 'Connect the inspection backend to load saved reports.' : 'Saved reports could not be loaded.'
          } /> :
          <EmptyState title="No inspections in this view" description="New inspections appear here after the backend saves their reports." />}
    </section>
  </div>
}
