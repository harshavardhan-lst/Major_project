import { Archive, BookOpen, Database, Layers3, LibraryBig } from 'lucide-react'
import { EmptyState, ErrorNotice, LoadingBlock, PageHeading, SectionHeading } from '../components/ui'
import { useSystem } from '../hooks/useSystem'
import { categoryLabels, serviceLabels } from '../utils/display'

const categories = [
  { key: 'guideline', icon: BookOpen, description: 'Attributable sections of published engineering guidelines and protocols.' },
  { key: 'historical_case', icon: Archive, description: 'Context drawn from documented bridge investigations or inspections.' },
  { key: 'general_knowledge', icon: LibraryBig, description: 'General bridge inspection context for reviewing visual observations.' },
]

export default function Knowledge() {
  const state = useSystem()
  const info = state.info?.knowledge
  return <div className="page-stack">
    <PageHeading title="Knowledge base" description="View the engineering sources and vector index available to this backend." />
    {state.loading && <LoadingBlock label="Loading knowledge status" />}
    {state.apiNotConnected ?
      <section className="panel content-panel"><EmptyState title="Knowledge status unavailable" description="The inspection backend provides index status and source counts." /></section> :
      state.infoError && <ErrorNotice message={state.infoError} retry={state.refresh} />}
    {info && <>
      <section className="panel content-panel knowledge-summary">
        <SectionHeading title="Vector index" action={<span className={`badge ${info.status === 'ready' ? 'severity-low' : 'severity-uncertain'}`}>
          <span className="badge-dot" />{serviceLabels[info.index_state]}</span>}>{info.explanation}</SectionHeading>
        <div className="knowledge-facts">
          <div><CpuIcon /><span>Embedding model · {serviceLabels[info.embedding_state]}</span><strong className="break-word">{info.embedding_model.split('@')[0]}</strong>
            {info.embedding_model.includes('@') && <small className="break-word">Revision {info.embedding_model.split('@')[1]}</small>}</div>
          <div><Layers3 size={20} /><span>Embedding dimensions</span><strong>{info.embedding_dimensions ?? 'Unavailable'}</strong></div>
          <div><BookOpen size={20} /><span>Indexed sources</span><strong>{info.source_count}</strong><small>{info.record_count} indexed sections</small></div>
        </div>
      </section>
      <section className="panel content-panel">
        <SectionHeading title="Knowledge categories">Source details appear in reports when a section is retrieved.</SectionHeading>
        <div className="category-grid">{categories.map(({ key, icon: Icon, description }) => <article className="reference" key={key}>
          <span className="system-icon"><Icon size={21} /></span><h3>{categoryLabels[key]}</h3><p>{description}</p>
          <span className={`badge ${info.categories.includes(key) ? 'severity-low' : 'severity-uncertain'}`}>
            <span className="badge-dot" />{info.categories.includes(key) ? 'Indexed' : 'No indexed sections'}</span>
        </article>)}</div>
      </section>
    </>}
  </div>
}

function CpuIcon() { return <Database size={20} /> }
