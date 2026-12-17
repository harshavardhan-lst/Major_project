import { ArrowRight, BookOpen, ClipboardCheck, Cpu, ShieldCheck } from 'lucide-react'
import { PageHeading, SectionHeading } from '../components/ui'

const steps = ['Engineer', 'React dashboard', 'FastAPI', 'Qwen visual assessment', 'Evidence extraction', 'MiniLM and FAISS', 'RAG retrieval', 'Evidence reasoning', 'Decision support', 'Inspection report', 'Engineer review']

export default function About() {
  return <div className="page-stack">
    <PageHeading title="About project" description="BridgeInspect AI · Final-year B.Tech major project" />
    <section className="panel content-panel about-title">
      <h2>Explainable Multimodal AI for Bridge Damage Assessment and Maintenance Prioritisation</h2>
      <p>The project helps engineers review visible deterioration in bridge images, relate findings to attributable engineering sources, and record follow-up decisions.</p>
    </section>
    <section className="panel content-panel">
      <SectionHeading title="System architecture" />
      <ol className="architecture">{steps.map((step, index) => <li key={step}>
        <span>{step}</span>{index < steps.length - 1 && <ArrowRight size={15} />}
      </li>)}</ol>
    </section>
    <div className="about-grid">
      <article className="panel content-panel about-card"><Cpu size={22} /><h2>Visual assessment</h2>
        <p>Qwen3-VL-2B-Instruct is the provisional model. Its structured result is checked against the reported visible evidence, with one corrective attempt available.</p></article>
      <article className="panel content-panel about-card"><BookOpen size={22} /><h2>Engineering evidence</h2>
        <p>MiniLM encodes validated observations for FAISS similarity search. Retrieved sections retain their source, location, and excerpt.</p></article>
      <article className="panel content-panel about-card"><ClipboardCheck size={22} /><h2>Explainable severity</h2>
        <p>Provisional visual rules classify the available evidence as Low, Moderate, High, or Uncertain. The report records the applied rules and limitations.</p></article>
      <article className="panel content-panel about-card"><ShieldCheck size={22} /><h2>Engineer decisions</h2>
        <p>The React and FastAPI application preserves draft reports and separate engineer reviews. Maintenance prioritisation remains with qualified engineers.</p></article>
    </div>
    <section className="panel content-panel">
      <SectionHeading title="Known limitations" />
      <ul className="report-list">
        <li>The local backend uses a generated fixture in synthetic mode. Live integrated GPU inference remains pending.</li>
        <li>Single-image views can omit details. Automated observations and the provisional rubric require engineer review.</li>
        <li>The indexed source collection has limited coverage. Check source scope and jurisdiction before applying guidance.</li>
        <li>Independent model accuracy and engineering validation remain pending.</li>
      </ul>
      <p className="photo-credit">Dashboard photograph by <a href="https://unsplash.com/photos/the-underside-of-a-bridge-over-a-river-L4gJ1Go7BmM" target="_blank" rel="noreferrer">Babak Habibi on Unsplash</a>.</p>
    </section>
  </div>
}
