import { Maximize2, Minimize2, RotateCcw } from 'lucide-react'
import { useRef, useState } from 'react'
import { damageClasses, type Damage, type Diagnostics, type Mask } from '../../types/bvdi'
import { labelText } from '../../utils/display'

const percent = (value: number | null) => value == null ? 'Unavailable' : (100 * value).toFixed(3) + '%'
const count = (value: number) => value.toLocaleString('en-US')
type Layer = [Damage, Mask]

function Measurements({ data, layers }: { data: NonNullable<Diagnostics['diagnostic']>; layers: Layer[] }) {
  return <details className="bv-details">
    <summary>Diagnostic measurements · {percent(data.frame_fraction)} of frame</summary>
    <p>Diagnostic only. Totals cover retained masks. Layer controls only change the view. Pixel counts do not determine severity.</p>
    <dl className="bv-metrics">
      <div><dt>Mask dimensions</dt><dd>{data.width} × {data.height}</dd></div>
      <div><dt>Unique union</dt><dd>{count(data.union_pixels)} px</dd></div>
      <div><dt>Frame coverage</dt><dd>{percent(data.frame_fraction)}</dd></div>
      <div><dt>Component coverage</dt><dd>{percent(data.component_coverage)}</dd></div>
      <div><dt>Shared by ≥2 classes</dt><dd>{count(data.shared_pixels)} px</dd></div>
      <div><dt>Triple overlap</dt><dd>{count(data.triple_pixels)} px</dd></div>
    </dl>
    {data.pairwise_overlap?.map(pair => <p key={pair.classes.join('-')}>
      {pair.classes.map(labelText).join(' + ')} · {count(pair.intersection_pixels)} shared px · IoU {percent(pair.iou)}
    </p>)}
    {layers.map(([name, layer]) => <div className="bv-layer" key={name}>
      <strong>{labelText(name)} · {layer.supported ? 'Qwen-supported' : 'Raw only'}</strong>
      <p>{count(layer.pixels)} px · {percent(layer.fraction)} of frame · {count(layer.components)} connected regions</p>
      <p>Largest share {percent(layer.largest_share)} · Grid dispersion {percent(layer.dispersion)}</p>
      {layer.skeleton && <p>Skeleton · {count(layer.skeleton.pixels)} px · {count(layer.skeleton.endpoint_pixels)} endpoint pixels</p>}
    </div>)}
  </details>
}

export function DiagnosticViewer({ id, side, info }: { id: string; side: string; info: Diagnostics }) {
  const data = info.diagnostic
  const layers: Layer[] = []
  for (const name of damageClasses) {
    const layer = data?.classes[name]
    if (layer) layers.push([name, layer])
  }
  const available = layers.filter(([, layer]) => layer.pixels > 0 && layer.mask?.startsWith('data:image/png;base64,'))
  const primary = available.filter(([, layer]) => layer.supported).map(([name]) => name)
  const [selected, setSelected] = useState(primary)
  const [overlay, setOverlay] = useState(primary.length > 0)
  const [zoom, setZoom] = useState(100)
  const [ratio, setRatio] = useState(data ? data.width / data.height : 1)
  const [opacity, setOpacity] = useState(55)
  const [failed, setFailed] = useState(false)
  const [badLayer, setBadLayer] = useState(false)
  const [enlarged, setEnlarged] = useState(false)
  const dialog = useRef<HTMLDialogElement>(null)
  const viewport = useRef<HTMLDivElement>(null)

  function reset() {
    setZoom(100)
    setOpacity(55)
    setSelected(primary)
    setOverlay(primary.length > 0)
    if (viewport.current) viewport.current.scrollTop = viewport.current.scrollLeft = 0
  }

  const viewer = <>
    <div className="bv-toolbar inline-actions">
      {available.length > 0 && <div className="segmented">
        <button type="button" aria-pressed={!overlay} onClick={() => setOverlay(false)}>Original</button>
        <button type="button" aria-pressed={overlay} onClick={() => setOverlay(true)}>Overlay</button>
      </div>}
      <button type="button" className="btn btn-secondary btn-small" onClick={reset}><RotateCcw size={14} />Reset view</button>
      <button type="button" className="btn btn-secondary btn-small" onClick={() => {
        if (enlarged) dialog.current?.close()
        else {
          setEnlarged(true)
          dialog.current?.showModal()
        }
      }}>{enlarged ? <><Minimize2 size={14} />Close</> : <><Maximize2 size={14} />Enlarge</>}</button>
    </div>
    <div ref={viewport} className="bv-viewport" tabIndex={0} role="region" aria-label={`Bridge ${side} image`}>
      <div className="bv-image" style={{ width: `min(${zoom}%, ${zoom * ratio}cqh)` }}>
        <img src={`/api/inspections/${encodeURIComponent(id)}/preview`} alt={`Bridge ${side} saved photograph`}
          onLoad={({ currentTarget }) => setRatio(currentTarget.naturalWidth / currentTarget.naturalHeight)}
          onError={() => { setFailed(true); dialog.current?.close() }} />
        {overlay && <div className="bv-masks" style={{ opacity: opacity / 100 }}>
          {available.map(([name, layer]) => selected.includes(name) &&
            <img key={name} alt={`${labelText(name)} candidate mask`} src={layer.mask} onError={() => setBadLayer(true)} />)}
        </div>}
      </div>
    </div>
    <div className="bv-sliders">
      <label>Zoom {zoom}%<input type="range" aria-label="Zoom" min={100} max={400} step={25} value={zoom}
        onChange={event => setZoom(event.target.valueAsNumber)} /></label>
      {available.length > 0 && <label>Opacity {opacity}%<input type="range" aria-label="Overlay opacity" min={0} max={90}
        disabled={!overlay} value={opacity} onChange={event => setOpacity(event.target.valueAsNumber)} /></label>}
    </div>
    {available.length > 0 && <>
      <div className="inline-actions bv-legend">
        {available.map(([name, layer]) => <label key={name} className={`bv-${name}`}>
          <input type="checkbox" checked={selected.includes(name)} onChange={event => {
            setSelected(event.target.checked ? [...selected, name] : selected.filter(item => item !== name))
            setOverlay(true)
          }} />
          <span aria-hidden="true" />{labelText(name)}{!layer.supported && ' · Raw only'}
        </label>)}
      </div>
      <p>AI-generated candidate regions — visual verification required.</p>
      {available.some(([, layer]) => !layer.supported) && <p>Raw only layers were withheld from the Qwen-supported overlay and start hidden.</p>}
      {overlay && !selected.length && <p>Select a layer to display candidate regions.</p>}
    </>}
    {badLayer && <p role="alert">A candidate layer could not be displayed. Check the original photograph.</p>}
  </>

  return <div className="bv-viewer">
    {failed ? <p role="alert">Saved photograph unavailable. Check the original before confirming observations.</p> : !enlarged && viewer}
    <dialog className="bv-dialog" ref={dialog} aria-label={`Enlarged Bridge ${side}`} onClose={() => setEnlarged(false)}>
      {enlarged && <><h3>Bridge {side}</h3>{viewer}</>}
    </dialog>
    {!data ? <p className="bv-note">{info.status.startsWith('Segmentation unavailable') ? info.status :
      'Segmentation unavailable · ' + labelText(info.status) + '. Continue with visual review.'}</p>
      : <>
        {!available.length && <p>No candidate layers available. Check the photograph for missed damage.</p>}
        <Measurements data={data} layers={layers} />
      </>}
  </div>
}
