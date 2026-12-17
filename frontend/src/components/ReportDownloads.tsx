import { Download } from 'lucide-react'
import { useState } from 'react'
import { downloadReport, errorText } from '../services/api'
import type { ReportFormat } from '../types/api'

export default function ReportDownloads({ id, compact = false }: { id: string; compact?: boolean }) {
  const [pending, setPending] = useState<ReportFormat | null>(null)
  const [error, setError] = useState('')
  async function save(format: ReportFormat) {
    setError('')
    setPending(format)
    try { await downloadReport(id, format) }
    catch (error) { setError(errorText(error)) }
    finally { setPending(null) }
  }
  return <div className="download-actions">
    <div className="inline-actions">
      {(['json', 'markdown'] as const).map((format) => {
        const label = format === 'json' ? 'JSON' : 'Markdown'
        return <button key={format} type="button" className={`btn ${compact ? 'btn-quiet btn-small' : 'btn-secondary'}`}
          onClick={() => void save(format)} disabled={pending !== null} aria-label={`Download ${label} report`}>
          {!compact && <Download size={16} />}{pending === format ? 'Preparing…' : label}
        </button>
      })}
    </div>
    {error && <div className="inline-error" role="alert">{error}</div>}
  </div>
}
