import { useSubmission } from '../hooks/useSubmission'
import { ArrowRight, Camera, FileImage, FlaskConical, ImagePlus, Info, RotateCcw, ShieldCheck, Trash2, UploadCloud } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { BusyLabel, ErrorNotice, PageHeading, SectionHeading } from '../components/ui'
import { useSystem } from '../hooks/useSystem'
import LocalPair from './LocalPair'
import { useInspectionPreview } from '../hooks/useInspectionPreview'
import { ApiError, errorText } from '../services/api'
import { formatBytes, labelText, modeLabels } from '../utils/display'
import { acceptedImages, checkLimits, defaultUploadLimits, inspectFile } from '../utils/imageUpload'

interface Selection { file: File; dimensions: [number, number]; preview: string; key: string }

export default function NewInspection() {
  const { submit: send, recovery } = useSubmission()
  const [serverStage, setServerStage] = useState('')
  const system = useSystem()
  // A status refresh temporarily clears info. Keep photo keys and saved IDs
  // mounted, but only current readiness may authorize another submission.
  const [lastInfo, setLastInfo] = useState(system.info)
  useEffect(() => {
    if (system.info) setLastInfo(system.info)
  }, [system.info])
  const { setPreview } = useInspectionPreview()
  const navigate = useNavigate()
  const location = useLocation()
  const input = useRef<HTMLInputElement>(null)
  const selectionVersion = useRef(0)
  const requestInFlight = useRef<AbortController | null>(null)
  const mounted = useRef(false)
  const [selection, setSelection] = useState<Selection>()
  const [checking, setChecking] = useState(false)
  const [stage, setStage] = useState<'idle' | 'sending' | 'receiving' | 'failed'>('idle')
  const busy = stage === 'sending' || stage === 'receiving'
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const limits = system.info?.upload_limits ?? defaultUploadLimits
  const preview = selection?.preview
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      requestInFlight.current?.abort()
    }
  }, [])
  const readiness = system.info?.readiness
  const gpu = system.info?.remote_gpu
  const remoteMode = system.info?.inference_mode === 'remote_finetuned' ? 'remote_finetuned' : 'remote_gpu'
  const inferenceAvailable = readiness?.accepts_inspections === true && !!system.health
  const status = stage === 'receiving' ? 'Report received. Opening inspection…' :
    stage === 'sending' ? serverStage || 'Submitting the image and waiting for the inspection response.' :
    stage === 'failed' ? 'The last request ended without opening a report.' :
    system.loading ? 'Checking inference availability…' :
    readiness?.status === 'initializing' ? 'Preparing the inspection services…' :
    inferenceAvailable ? (selection ? 'Image ready for analysis.' : 'Choose an image to begin.') :
    readiness?.database === 'failed' || readiness?.database === 'unavailable' ? 'Inspection storage is unavailable.' :
    readiness?.inference === 'failed' ? 'The inference service failed to initialize.' : 'Inference is currently unavailable.'

  async function select(files: FileList | File[]) {
    if (requestInFlight.current) return
    const version = ++selectionVersion.current
    setStage('idle')
    setSelection(undefined)
    setError('')
    setChecking(true)
    try {
      if (files.length !== 1) throw new Error('Choose one image for this inspection.')
      const file = files[0]
      const dimensions = await inspectFile(file, limits)
      if (mounted.current && version === selectionVersion.current) setSelection({
        file, dimensions, preview: URL.createObjectURL(file), key: crypto.randomUUID(),
      })
    } catch (error) {
      if (mounted.current && version === selectionVersion.current) setError(errorText(error))
    } finally {
      if (mounted.current && version === selectionVersion.current) setChecking(false)
    }
  }

  async function submit() {
    if (!selection || requestInFlight.current || !inferenceAvailable) return
    const controller = new AbortController()
    requestInFlight.current = controller
    setServerStage('')
    setStage('sending')
    setError('')
    try {
      checkLimits(selection.file, limits, selection.dimensions)
      const inspection = await send(selection.file, controller.signal, selection.key, system.info?.inspection_timeout_seconds, setServerStage)
      if (!controller.signal.aborted && mounted.current) {
        setStage('receiving')
        setPreview({ id: inspection.report.inspection_id, file: selection.file })
        navigate(`/inspections/${inspection.report.inspection_id}`)
      }
    } catch (error) {
      if (!controller.signal.aborted && mounted.current) {
        setStage('failed')
        const retry = error instanceof ApiError && ['timeout', 'inspection_timeout', 'inspection_in_progress', 'network_error', 'remote_gpu_timeout'].includes(error.code)
        setError(errorText(error) + (retry ? ' Keep this image selected and retry to recover the result safely.' : ''))
        if (error instanceof ApiError && ['inference_unavailable', 'services_initializing', 'database_unavailable',
          'remote_gpu_timeout', 'remote_gpu_memory', 'remote_gpu_unavailable', 'remote_gpu_busy'].includes(error.code)) {
          system.refresh()
        }
      }
    } finally {
      requestInFlight.current = null
      if (controller.signal.aborted && mounted.current) setStage('failed')
    }
  }

  function cancel() {
    requestInFlight.current?.abort()
    setError('Stopped waiting. The backend may still save this inspection. Analyze the same selection again to recover its result.')
  }

  const workspace = system.info ?? lastInfo
  if (workspace?.inference_mode === 'local_cpu_validation') {
    return <>
      {system.infoError && <ErrorNotice message={system.infoError} retry={system.refresh} />}
      <LocalPair key={location.key} info={workspace} available={inferenceAvailable} />
    </>
  }
  if (!system.info && system.loading) return <BusyLabel>Checking inspection mode…</BusyLabel>

  return <div className="page-stack">
    <PageHeading title="New inspection" description="Upload one bridge image to create an independent inspection draft." />
    {recovery}
    {system.infoError && !system.apiNotConnected && <ErrorNotice message={system.infoError} retry={system.refresh} />}
    {gpu && <div className="demo-banner preview-banner" role="status">
      <Info size={20} /><div><strong>{modeLabels[remoteMode]} · {gpu.busy && gpu.model === 'ready' ? 'Busy' : labelText(gpu.model)}</strong>
        <span>{gpu.code === 'awaiting_previous_generation' ? 'Waiting for the GPU to finish or confirm the previous request expired.'
          : gpu.code === 'adapter_mismatch' ? 'The worker did not identify the required trained adapter. Check the configured checksum.'
          : gpu.code === 'observation_contract_mismatch' ? 'The GPU worker and application use different inspection versions. Update the worker before uploading an image.'
          : gpu.code === 'adapter_load_failed' ? 'The worker could not validate or load the trained adapter.'
          : gpu.model === 'initializing' ? 'Checking the private service and loading the pinned checkpoint.'
          : gpu.model === 'ready' ? 'Only submit images authorized for transfer to the private GPU.'
          : 'The private GPU is unavailable. Check service status before submitting an inspection.'}</span></div>
    </div>}
    {readiness?.status === 'degraded' && readiness.knowledge !== 'ready' && <div className="demo-banner preview-banner" role="status">
      <Info size={20} /><div><strong>Engineering references unavailable</strong>
        <span>Inspections can continue without reference evidence. {system.info?.knowledge.explanation}</span></div>
    </div>}
    {readiness?.inference === 'degraded' && <div className="demo-banner preview-banner" role="status">
      <Info size={20} /><div><strong>Inference degraded</strong><span>The previous inference attempt failed. An explicit retry is available.</span></div>
    </div>}
    <div className="upload-layout">
      <section className="panel content-panel">
        <SectionHeading title="Bridge image">Select a JPG, JPEG, or PNG file.</SectionHeading>
        <input type="file" aria-label="Select bridge image" ref={input} className="sr-only" accept={acceptedImages}
          disabled={busy} onChange={(event) => { if (event.target.files?.length) void select(event.target.files); event.target.value = '' }} />
        {selection ? <div className="preview-box">
          <div className="preview-header"><FileImage size={18} /><h3>Uploaded image preview</h3></div>
          <img src={selection.preview} alt="Preview of the selected upload" />
          <div className="preview-meta"><div><strong>{selection.file.name}</strong><small>
            {selection.dimensions.join(' × ')} px · {formatBytes(selection.file.size)}
          </small></div><div className="inline-actions">
            <button type="button" className="btn btn-secondary btn-small" disabled={busy} onClick={() => input.current?.click()}><RotateCcw size={14} /> Replace</button>
            <button type="button" className="icon-btn" disabled={busy} aria-label="Remove image" onClick={() => { setSelection(undefined); setError(''); setStage('idle'); input.current?.focus() }}><Trash2 size={17} /></button>
          </div></div>
        </div> : <div className={`drop-zone ${dragging ? 'is-dragging' : ''}`} onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
          onDragLeave={() => setDragging(false)} onDrop={(e) => { e.preventDefault(); setDragging(false); void select(e.dataTransfer.files) }}>
          <span className="drop-icon"><ImagePlus size={29} /></span>
          <h3>{checking ? 'Checking your image…' : 'Drag and drop a bridge image'}</h3>
          <p>JPG, JPEG or PNG up to {formatBytes(limits.max_bytes)}</p>
          <button type="button" className="btn btn-secondary" onClick={() => input.current?.click()} disabled={checking}><UploadCloud size={17} /> Browse files</button>
        </div>}
        {error && <ErrorNotice message={error} />}
        <div className="upload-footer">
          <p aria-live="polite">{status}</p>
          <div className="inline-actions">
            {busy && <button type="button" className="btn btn-secondary" onClick={cancel}>Cancel wait</button>}
            <button type="button" className="btn btn-primary" disabled={!selection || !inferenceAvailable || busy || checking} onClick={() => void submit()}>
              {busy ? <BusyLabel>Analyzing image…</BusyLabel> : <>Analyze bridge <ArrowRight size={18} /></>}
            </button>
          </div>
        </div>
      </section>
      <aside className="page-stack">
        {system.info?.synthetic && <section className="panel content-panel upload-note">
          <FlaskConical size={23} /><h2>Synthetic findings</h2>
          <p>The preview shows your upload. Analysis in this mode uses a generated fixture, so the report’s observations refer to that fixture.</p>
        </section>}
        <section className="panel content-panel upload-guidance">
          <SectionHeading title="Image requirements" />
          <div className="guidance-row"><Camera size={19} /><p>Use a clear, well-lit view of a single bridge component.</p></div>
          <div className="guidance-row"><Info size={19} /><p>Maximum edge {limits.max_edge.toLocaleString()} px and {limits.max_pixels.toLocaleString()} total pixels.</p></div>
          <div className="guidance-row"><ShieldCheck size={19} /><p>Model reports include a resized photo in your history. Original uploads are temporary.</p></div>
        </section>
      </aside>
    </div>
  </div>
}
