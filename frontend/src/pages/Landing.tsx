import { ArrowRight, Camera, ClipboardCheck, GitCompareArrows, Landmark } from 'lucide-react'
import { Link } from 'react-router-dom'

const capabilities = [
  { icon: Camera, title: 'Inspect photographs', detail: 'Review visible damage and the image evidence supporting each finding.' },
  { icon: ClipboardCheck, title: 'Assess visual severity', detail: 'Track provisional grades, uncertain observations and engineer reviews.' },
  { icon: GitCompareArrows, title: 'Compare inspection priorities', detail: 'Compare two independent reports with their supporting engineering references.' },
]

export default function Landing({ issue }: { issue?: string }) {
  return <div className="portal">
    <a className="skip-link" href="#overview">Skip to content</a>
    <header className="portal-nav"><Link to="/" className="portal-brand"><Landmark aria-hidden="true" /> BridgeInspect AI</Link>
      <nav aria-label="Account access"><Link to="/login">Sign in</Link><Link className="btn btn-primary" to="/register">Request access</Link></nav>
    </header>
    <main id="overview">
      {issue && <p role="status" className="demo-banner">{issue}</p>}
      <section className="portal-hero">
        <div className="portal-intro">
          <p className="discipline">Civil engineering</p>
          <h1>Bridge inspection<br />&amp; assessment<span>.</span></h1>
          <p className="portal-lead">A workspace for engineers to examine bridge photographs, review visible deterioration and compare maintenance inspection priorities.</p>
          <Link className="btn btn-primary" to="/login">Enter workspace <ArrowRight size={17} /></Link>
        </div>
        <figure className="portal-photo"><img src="/bridge-viaduct.webp" alt="Underside of a concrete bridge deck and its supporting piers" />
          <figcaption>Concrete viaduct <a href="https://unsplash.com/photos/the-underside-of-a-bridge-over-a-river-L4gJ1Go7BmM">Photograph by Babak Habibi</a></figcaption>
        </figure>
      </section>
      <section className="portal-capabilities" aria-label="Platform capabilities">{capabilities.map(({ icon: Icon, title, detail }) =>
        <article key={title}><Icon size={25} strokeWidth={1.6} aria-hidden="true" /><h2>{title}</h2><p>{detail}</p></article>)}</section>
    </main>
  </div>
}
