import { ImagePlus } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { BusyLabel, ErrorNotice, PageHeading } from '../components/ui'
import { api, errorText } from '../services/api'
import type { SystemInfo } from '../types/api'
import { acceptedImages, inspectFile } from '../utils/imageUpload'
import { ComparisonResult } from './CompareInspections'

interface Photo { file: File; key: string; digest: string; url: string }

function PhotoInput({ side, disabled, info, onChange }: {
  side: string; disabled: boolean; info: SystemInfo; onChange: (photo?: Photo) => void
}) {
  const [dragging, setDragging] = useState(false)
  const [photo, setPhoto] = useState<Photo>()
  const [error, setError] = useState('')
  const version = useRef(0)
  useEffect(() => () => { version.current++ }, [])
  useEffect(() => () => { if (photo) URL.revokeObjectURL(photo.url) }, [photo])

  async function choose(file: File) {
    const current = ++version.current
    setPhoto(undefined)
    onChange()
    setError('')
    try {
      await inspectFile(file, info.upload_limits)
      const bytes = await crypto.subtle.digest('SHA-256', await file.arrayBuffer())
      if (current !== version.current) return
      const selected = { file, key: crypto.randomUUID(), digest: new Uint8Array(bytes).join('-'), url: URL.createObjectURL(file) }
      setPhoto(selected)
      onChange(selected)
    } catch (err) {
      if (current === version.current) setError(errorText(err))
    }
  }

  return <section className="panel content-panel page-stack">
    <h2>Bridge {side === 'A' ? 1 : 2} · Image {side}</h2>
    {photo && <div className="preview-box"><img src={photo.url} alt={`Preview of image ${side}`} />
      <div className="preview-meta"><strong>{photo.file.name}</strong></div></div>}
    <label className={`photo-drop ${dragging ? 'is-dragging' : ''}`}
      onDragOver={event => { event.preventDefault(); if (!disabled) setDragging(true) }}
      onDragLeave={() => setDragging(false)}
      onDrop={event => {
        event.preventDefault()
        setDragging(false)
        if (disabled) return
        const files = event.dataTransfer.files
        if (files.length === 1) void choose(files[0])
        else setError('Drop one photograph in each image panel.')
      }}>
      <ImagePlus aria-hidden="true" size={24} />
      <span>{photo ? 'Replace' : 'Choose'} image {side}</span><small aria-hidden="true">or drop a JPG or PNG here</small>
      <input className="sr-only" type="file" aria-label={`${photo ? 'Replace' : 'Choose'} image ${side}`} accept={acceptedImages} disabled={disabled}
        onChange={event => {
          const file = event.target.files?.[0]
          if (file) void choose(file)
          event.target.value = ''
        }} />
    </label>
    {error && <ErrorNotice message={error} />}
  </section>
}

export default function LocalPair({ info, available }: { info: SystemInfo; available: boolean }) {
  const [first, setFirst] = useState<Photo>()
  const [second, setSecond] = useState<Photo>()
  const [pair, setPair] = useState<[string, string]>()
  const [stage, setStage] = useState('')
  const [error, setError] = useState('')
  const active = useRef<AbortController | null>(null)
  useEffect(() => () => active.current?.abort(), [])
  const duplicate = first && second && first.digest === second.digest
  const busy = !!stage

  async function analyze() {
    if (!first || !second || duplicate || !available || active.current) return
    const controller = new AbortController()
    active.current = controller
    setError('')
    try {
      const ids: string[] = []
      for (const photo of [first, second]) {
        setStage(ids.length ? 'Image A saved. Analyzing image B (2 of 2)' : 'Analyzing image A (1 of 2)')
        const { report } = await api.create(photo.file, controller.signal, photo.key, info.inspection_timeout_seconds)
        if (controller.signal.aborted) return
        if (report.run_kind !== 'model' || report.inference_mode !== 'local_cpu_validation')
          throw new Error('The service changed inference mode. Refresh before continuing.')
        ids.push(report.inspection_id)
      }
      setPair([ids[0], ids[1]])
    } catch (err) {
      if (!controller.signal.aborted) setError(errorText(err))
    } finally {
      active.current = null
      setStage('')
    }
  }

  function changed() {
    setPair(undefined)
    setError('')
  }

  return <div className="page-stack">
    <PageHeading title="Compare two bridge images" description="Choose two different JPG or PNG files. Each inspection is saved separately." />
    <div className="demo-banner">Local validation only. Findings may be missed or misidentified. Engineer review required.</div>
    <div className="comparison-grid">
      <PhotoInput side="A" disabled={busy} info={info} onChange={photo => { changed(); setFirst(photo) }} />
      <PhotoInput side="B" disabled={busy} info={info} onChange={photo => { changed(); setSecond(photo) }} />
    </div>
    {duplicate && <ErrorNotice message="Choose two different photographs." />}
    {error && <ErrorNotice message={error} />}
    {!pair && <div className="upload-footer">
      <p role="status">{stage || (!available ? (info.readiness.status === 'initializing' ? 'Preparing local inference…' : 'Local inference unavailable. Check the CPU runtime and model files.') : '')}</p>
      {busy && <button className="btn btn-secondary" onClick={() => {
        active.current?.abort()
        setError('Stopped waiting. Retry the same selections to recover any saved inspection.')
      }}>Cancel wait</button>}
      <button className="btn btn-primary" disabled={busy || !available || !first || !second || duplicate} onClick={() => void analyze()}>
        {busy ? <BusyLabel>Analyzing…</BusyLabel> : 'Analyze both images'}
      </button>
    </div>}
    {pair && <ComparisonResult pair={pair} />}
  </div>
}
