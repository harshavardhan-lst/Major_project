import { FileText, ImageOff } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router-dom'
import { shortId } from '../utils/display'

export default function SavedPreview({ id, synthetic, thumbnail = false }: {
  id: string; synthetic: boolean; thumbnail?: boolean
}) {
  const [failed, setFailed] = useState<string>()
  if (synthetic || failed === id) {
    if (thumbnail) return <span className="record-icon"><FileText size={17} /></span>
    return <div className="image-unavailable">
      <ImageOff size={23} aria-hidden="true" /><strong>Image preview unavailable</strong>
      <p>{synthetic ? 'Synthetic reports have no saved photograph.' : 'The photo could not be loaded for this record.'}</p>
    </div>
  }
  const src = `/api/inspections/${encodeURIComponent(id)}/preview`
  if (thumbnail) return <Link to={`/inspections/${id}`} aria-label={`Open photo for ${shortId(id)}`}>
    <img className="history-thumbnail" src={src} alt="" loading="lazy" onError={() => setFailed(id)} />
  </Link>
  return <figure className="report-image">
    <a href={src} target="_blank" rel="noopener noreferrer" aria-label="Open larger bridge preview in a new tab">
      <img src={src} alt="Saved bridge inspection photograph" onError={() => setFailed(id)} />
    </a>
    <figcaption>Saved preview · Select the photo to enlarge</figcaption>
  </figure>
}
