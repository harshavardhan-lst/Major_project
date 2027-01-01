import { labelText } from '../utils/display'
import { useSubmission } from '../hooks/useSubmission'
import { ImagePlus } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { BusyLabel, ErrorNotice, PageHeading } from '../components/ui'
import { api, errorText } from '../services/api'
import type { LocalMemory, SystemInfo } from '../types/api'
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
  const { submit, recovery } = useSubmission()
  const [first, setFirst] = useState<Photo>()
  const [second, setSecond] = useState<Photo>()
  const [pair, setPair] = useState<[string, string]>()
  const [stage, setStage] = useState('')
  const [elapsed, setElapsed] = useState(0)
  const [memory, setMemory] = useState<LocalMemory | null | undefined>(info.local_memory)
  const [checkingMemory, setCheckingMemory] = useState(false)
  const [completed, setCompleted] = useState<Partial<Record<'A' | 'B', { key: string; id: string; findings: string }>>>({})
  const [error, setError] = useState('')
  const active = useRef<AbortController | null>(null)
  useEffect(() => () => active.current?.abort(), [])
  const duplicate = first && second && first.digest === second.digest
  const busy = !!stage
  const savedA = first && completed.A?.key === first.key ? completed.A.id : undefined
  const savedB = second && completed.B?.key === second.key ? completed.B.id : undefined
  const savedCount = Number(!!savedA) + Number(!!savedB)
  const lowMemory = memory?.can_start === false
  useEffect(() => {
    if (!busy) return
    const started = performance.now()
    setElapsed(0)
    const timer = window.setInterval(() => setElapsed(Math.floor((performance.now() - started) / 1000)), 1000)
    return () => window.clearInterval(timer)
  }, [busy])

  async function recheckMemory() {
    setCheckingMemory(true)
    setError('')
    try {
      const updated = await api.system()
      setMemory(updated.local_memory)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setCheckingMemory(false)
    }
  }

  async function analyze() {
    if (!first || !second || duplicate || !available || active.current || lowMemory || checkingMemory) return
    const controller = new AbortController()
    active.current = controller
    setError('')
    try {
      const ids: Partial<Record<'A' | 'B', string>> = { A: savedA, B: savedB }
      for (const [side, photo] of [['A', first], ['B', second]] as const) {
        if (ids[side]) continue
        setStage('Checking local memory')
        const updated = await api.system(controller.signal)
        if (controller.signal.aborted) return
        setMemory(updated.local_memory)
        if (updated.local_memory?.can_start === false) return
        setStage('Submitting image ' + side)
        const { report } = await submit(photo.file, controller.signal, photo.key, info.inspection_timeout_seconds,
          message => setStage('Image ' + side + ' · ' + message))
        if (controller.signal.aborted) return
        if (report.run_kind !== 'model' || report.inference_mode !== 'local_cpu_validation')
          throw new Error('The service changed inference mode. Refresh before continuing.')
        ids[side] = report.inspection_id
        setCompleted(previous => ({ ...previous, [side]: { key: photo.key, id: report.inspection_id,
          findings: report.vision?.observation.damage_types.map(labelText).join(', ') || 'No screened finding' } }))
      }
      if (ids.A && ids.B) setPair([ids.A, ids.B])
    } catch (err) {
      if (!controller.signal.aborted) setError(errorText(err))
    } finally {
      active.current = null
      setStage('')
    }
  }

  function changed(side: 'A' | 'B') {
    setPair(undefined)
    setCompleted(previous => ({ ...previous, [side]: undefined }))
    setError('')
  }

  return <div className="page-stack">
    <PageHeading title="Compare two bridge images" description="Choose two different JPG or PNG files. Each inspection is saved separately with a resized photo in your history." />
    <div className="demo-banner">Local validation only. Findings may be missed or misidentified. Engineer review required.</div>
    <div className="comparison-grid">
      <PhotoInput side="A" disabled={busy} info={info} onChange={photo => { changed('A'); setFirst(photo) }} />
      <PhotoInput side="B" disabled={busy} info={info} onChange={photo => { changed('B'); setSecond(photo) }} />
    </div>
    {memory && <section className="panel content-panel page-stack" aria-label="Local memory">
      <h2>Local model memory</h2>
      <p>{(memory.available_bytes / 2 ** 30).toFixed(2)} GiB available RAM; {(memory.required_bytes / 2 ** 30).toFixed(2)} GiB required to start.</p>
      {memory.commit_available_bytes != null && <p>Windows commit headroom is {(memory.commit_available_bytes / 2 ** 30).toFixed(2)} GiB. The same minimum applies.</p>}
      {lowMemory ? <ErrorNotice message={memory.available_bytes < memory.required_bytes
        ? 'Free more RAM before analyzing. Close unused applications, then recheck.'
        : 'Windows commit headroom is too low. Close unused applications, then recheck.'} /> :
        <small>Memory snapshot passed. The worker checks memory and paging again before and during inference.</small>}
      <button className="btn btn-secondary" disabled={busy || checkingMemory} onClick={() => void recheckMemory()}>
        {checkingMemory ? 'Checking RAM...' : 'Recheck RAM'}
      </button>
    </section>}
    {recovery}
    {duplicate && <ErrorNotice message="Choose two different photographs." />}
    {error && <ErrorNotice message={error} />}
    {!pair && <div className="upload-footer">
      <p role="status">{stage || (!available ? (info.readiness.status === 'initializing' ? 'Preparing local inference…' : 'Local inference unavailable. Check the CPU runtime and model files.') : '')}</p>
      <div className="page-stack">
        <p><span role="status">{savedCount} of 2 inspections saved.</span>{busy && ' ' + elapsed + ' seconds elapsed.'}</p>
        <progress aria-label="Saved inspections" max={2} value={savedCount} />
        {savedCount === 1 && <>
          <p role="status">Image {savedA ? 'A' : 'B'} saved &middot; Automated screening &middot; {(savedA ? completed.A : completed.B)?.findings}</p>
          {!busy && <p>The saved result is retained. Retry only the unfinished image.</p>}
        </>}
        {busy && <small>Local CPU inference may take a minute or more. Do not close this page while analysis is running.</small>}
      </div>
      {busy && <button className="btn btn-secondary" onClick={() => {
        active.current?.abort()
        setError('Stopped waiting. Retry the same selections to recover any saved inspection.')
      }}>Cancel wait</button>}
      <button className="btn btn-primary" disabled={busy || !available || !first || !second || duplicate || lowMemory || checkingMemory} onClick={() => void analyze()}>
        {busy ? <BusyLabel>Analyzing…</BusyLabel> : savedCount === 1 ? 'Retry unfinished image' : 'Analyze both images'}
      </button>
    </div>}
    {pair && <ComparisonResult pair={pair} />}
  </div>
}
