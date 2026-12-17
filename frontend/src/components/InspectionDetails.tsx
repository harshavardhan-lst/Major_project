import { ExternalLink } from 'lucide-react'
import type { Report } from '../types/api'
import { categoryLabels, labelText, safeSourceUrl } from '../utils/display'
import { Disclosure, ReportField as Field } from './ui'

export default function InspectionDetails({ report }: { report: Report }) {
  const { observation, attempts } = report.vision
  const severity = report.visual_severity
  const references = report.retrieved_engineering_references
  const reasoning = report.reasoning
  const reasons = new Map<string, string[]>()
  for (const link of reasoning?.links ?? []) {
    const key = JSON.stringify([link.source_id, link.locator])
    const relation = labelText(link.relationship)
    const labels = link.shared_damage_types.map(labelText).join(', ')
    reasons.set(key, [...(reasons.get(key) ?? []), labels ? `${relation} (${labels})` : relation])
  }
  const limitations = [...new Set([...report.limitations, ...(reasoning?.cautions ?? [])])]
  return <section className="panel content-panel technical-panel" aria-labelledby="technical-heading">
    <h2 id="technical-heading">Technical details</h2>
    <Disclosure title="Detailed visual observations">
      <dl className="field-grid">
        <Field label="Structural component">{observation.bridge_component}</Field>
        <Field label="Damage types">{observation.damage_types.map(labelText).join(', ')}</Field>
        <Field label="Response validation">{labelText(observation.response_status)}</Field>
      </dl>
      {report.inspection_concerns.length > 0 && <ul className="report-list">{report.inspection_concerns.map((concern) => <li key={concern}>{concern}</li>)}</ul>}
    </Disclosure>
    {Boolean(report.target_review?.findings?.length) && <Disclosure title="Provisional severity by finding">
      {report.target_review?.findings?.map((finding) => <dl className="field-grid single" key={finding.damage_type}>
        <Field label={labelText(finding.damage_type)}>{finding.visual_severity.level} · {finding.visual_severity.justification}</Field>
        <Field label="Structural component">{finding.bridge_component}</Field>
        <Field label="Damage location">{finding.damage_location}</Field>
        <Field label="Visual extent">{finding.visual_extent}</Field>
        {finding.visual_attributes && <>
          <Field label="Validated appearance">{labelText(finding.visual_attributes.appearance)}</Field>
          <Field label="Supporting material evidence">{finding.visual_attributes.evidence}</Field>
        </>}
        {finding.visible_span && finding.visible_span !== finding.damage_location && <Field label="Visible span">{finding.visible_span}</Field>}
      </dl>)}
    </Disclosure>}
    <Disclosure title="Damage location and visual evidence">
      <dl className="field-grid single"><Field label="Damage location">{observation.damage_location}</Field>
        {report.visual_extent && <Field label="Visible extent">{report.visual_extent}</Field>}
        <Field label="Visible evidence">{observation.visible_evidence}</Field></dl>
    </Disclosure>
    <Disclosure title="Severity assessment and applied rubric">
      <dl className="field-grid single"><Field label="Visual severity">{severity.level}</Field>
        <Field label="Justification">{severity.justification}</Field>
        {severity.supporting_visible_evidence && severity.supporting_visible_evidence !== observation.visible_evidence &&
          <Field label="Supporting visible evidence">{severity.supporting_visible_evidence}</Field>}
        <Field label="Rubric"><code>{severity.rubric_version}</code></Field>
        <Field label="Applied rules">{severity.rules_fired.join(', ') || 'No rules reported'}</Field></dl>
    </Disclosure>
    <Disclosure title="Engineering references" note={references.length ? `${references.length} cited ${references.length === 1 ? 'section' : 'sections'}` : 'No retrieved references'}>
      <p className="muted-note">Retrieved engineering guidance accompanies the image observations. Similarity measures text relevance.</p>
      {references.length === 0 && <p>{reasoning?.explanation || 'No engineering excerpts were returned for this observation.'}</p>}
      {references.map((reference) => {
        const url = safeSourceUrl(reference.source_url) ?? safeSourceUrl(reference.source)
        const key = JSON.stringify([reference.source_id, reference.locator])
        return <article className="reference" key={key}>
          <div className="reference-top"><span className="tag">{categoryLabels[reference.category] ?? labelText(reference.category)}</span>
            {reference.similarity_score != null && <span className="reference-score">Similarity {reference.similarity_score.toFixed(3)}</span>}</div>
          <h3>{reference.title}</h3><p className="reference-meta">{[reference.author, reference.year, reference.locator, reference.source_id].filter(Boolean).join(' · ')}</p>
          {reference.excerpt && <blockquote>{reference.excerpt}</blockquote>}
          {reasons.has(key) && <p><strong>Relevance</strong> · {reasons.get(key)?.join(' · ')}</p>}
          <p className="reference-meta">{[labelText(reference.provenance), reference.damage_types.map(labelText).join(', '), reference.review_topic, reference.review_position].filter(Boolean).join(' · ')}</p>
          {url ? <a className="text-link source-link" href={url} target="_blank" rel="noreferrer">Open source <ExternalLink size={14} aria-hidden="true" /></a>
            : reference.source && <span className="reference-meta">{reference.source}</span>}
        </article>
      })}
    </Disclosure>
    <Disclosure title="Evidence-grounded reasoning">
      <p>{reasoning ? labelText(reasoning.status) : 'No reasoning was recorded.'}</p>
      {reasoning && references.length > 0 && <p>{reasoning.explanation}</p>}
      {reasoning?.links.length ? <p className="muted-note">Individual evidence relationships appear alongside their citations.</p> : null}
    </Disclosure>
    <Disclosure title="Uncertainty and limitations">
      <dl className="field-grid single"><Field label="Observation uncertainty">{observation.uncertainty_reason || 'None reported'}</Field></dl>
      <ul className="report-list">{limitations.map((item) => <li key={item}>{item}</li>)}</ul>
    </Disclosure>
    <Disclosure title="Model provenance and technical trace">
      <dl className="field-grid">
        <Field label="Model">{report.model.name}</Field><Field label="Model revision">{report.model.revision}</Field>
        {report.adapter_sha256 && <Field label="LoRA adapter SHA-256"><code>{report.adapter_sha256}</code></Field>}
        <Field label="Image used for observation">{report.image.filename}</Field>
        <Field label="Image dimensions">{report.image.oriented_dimensions.join(' × ')} px original · {report.image.processed_dimensions.join(' × ')} px processed · {report.image.color_mode}</Field>
        <Field label="Report schema">{report.schema_version}</Field><Field label="Retrieval status">{labelText(report.reference_status)}</Field>
      </dl>
      <h3>Response validation history</h3>
      <ol className="model-attempts">{attempts.map((attempt, index) => <li key={index}>
        <strong>Attempt {index + 1} · {labelText(attempt.prompt_variant)} · {labelText(attempt.status)}</strong>
        {attempt.validation_reason && <p>{attempt.validation_reason}</p>}
        {attempt.raw_response && <pre>{attempt.raw_response}</pre>}
      </li>)}</ol>
      {observation.raw_model_response && !attempts.some((attempt) => attempt.raw_response === observation.raw_model_response) &&
        <><h3>Raw observation response</h3><pre>{observation.raw_model_response}</pre></>}
    </Disclosure>
  </section>
}
