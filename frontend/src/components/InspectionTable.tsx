import { ArrowUpRight } from 'lucide-react'
import SavedPreview from './SavedPreview'
import { Link } from 'react-router-dom'
import type { InspectionSummary } from '../types/api'
import { displayDate, labelText, modeLabels, shortId } from '../utils/display'
import { ProvenanceBadge, ReviewBadge, SeverityBadge } from './ui'
import ReportDownloads from './ReportDownloads'

export default function InspectionTable({ records, downloads = false }: { records: InspectionSummary[]; downloads?: boolean }) {
  return <div className="table-wrap" tabIndex={0} role="region" aria-label="Scrollable inspection records">
    <table className="data-table">
      <caption className="sr-only">Inspection records</caption>
      <thead><tr><th scope="col">Inspection</th><th scope="col">Damage</th><th scope="col">Visual severity</th><th scope="col">Inference</th><th scope="col">Review</th><th scope="col">Actions</th></tr></thead>
      <tbody>{records.map((row) => <tr key={row.inspection_id}>
        <td><div className="record-cell"><SavedPreview id={row.inspection_id} synthetic={row.run_kind === 'synthetic'} thumbnail /><div>
          <Link className="record-link" to={`/inspections/${row.inspection_id}`} title={row.inspection_id}>{shortId(row.inspection_id)}</Link>
          <small>{displayDate(row.inspected_at_utc)}</small>
        </div></div></td>
        <td className="damage-cell">{row.damage_types?.length ? row.damage_types.map(labelText).join(', ') : '—'}</td>
        <td><SeverityBadge level={row.visual_severity} /></td>
        <td>{row.run_kind === 'synthetic' ? <ProvenanceBadge kind={row.run_kind} /> : <span className="badge is-model"><span className="badge-dot" />{modeLabels[row.inference_mode]}</span>}</td>
        <td><ReviewBadge status={row.review_status} /></td>
        <td><div className="table-actions"><Link className="btn btn-quiet btn-small" aria-label={`View inspection ${shortId(row.inspection_id)}`} to={`/inspections/${row.inspection_id}`}>View <ArrowUpRight size={14} /></Link>
          {downloads && <ReportDownloads id={row.inspection_id} compact />}</div></td>
      </tr>)}</tbody>
    </table>
  </div>
}
