// Invoked by bvdi_browser.py. Credentials arrive only over stdin.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const { isDeepStrictEqual: same } = require('node:util')
const { setTimeout: pause } = require('node:timers/promises')
const config = JSON.parse(fs.readFileSync(0, 'utf8'))
const { origin, out, photos } = config
const desktop = { width: 1440, height: 900 }
const damages = ['crack', 'corrosion', 'spalling', 'exposed_reinforcement']
const results = {
  status: 'running', checks: {}, failures: [], screenshots: [], pageErrors: 0,
  inputs: photos.map(({ name, sha256 }) => ({ name, sha256 })),
  reports: [], automated: {}, diagnostics: {}, provisional: {},
  timings: { requests: [], progress: [] },
  scope: 'Fresh local CPU uploads. Reverse comparison uses saved reports. No engineer confirmation or review save.',
}
const timings = results.timings
const events = []
let page, uploads = 0, allowUploads = false, analysisStart
const ms = start => Math.round(performance.now() - start)
function write() {
  const file = path.join(out, 'genuine_inspection_results.json')
  fs.writeFileSync(file + '.tmp', JSON.stringify(results, (key, value) =>
    /^(password|cookie|csrf_token|access_token|secret)$/i.test(key) ? undefined : value, 2))
  fs.renameSync(file + '.tmp', file)
}
function stage(name) {
  results.stage = name
  console.log(name)
  write()
}
class CheckError extends Error {}
function check(name, passed) {
  results.checks[name] = Boolean(passed)
  if (!passed) throw new CheckError(name)
}
function fail(error) {
  // Playwright error messages and call logs can contain form values. Do not persist them.
  const reason = error instanceof CheckError ? error.message : error.name
  results.failures.push({ stage: results.stage, reason })
  console.error('QA failed at', results.stage, reason)
  write()
}
async function attempt(name, action) {
  stage(name)
  try {
    await action()
    results.checks[name] = true
  } catch (error) {
    results.checks[name] = false
    fail(error)
  }
}
async function shot(name) {
  await page.screenshot({ path: path.join(out, name + '.png'), fullPage: true,
    animations: 'disabled', maskColor: '#edf1f4', mask: [page.locator('input[type=password], input[type=email]')] })
  results.screenshots.push(name + '.png')
}
const button = (name, scope = page) => scope.getByRole('button', { name, exact: true })
const heading = name => page.getByRole('heading', { name, exact: true }).waitFor()
const navigate = name => page.getByRole('navigation', { name: 'Main navigation' })
  .getByRole('link', { name, exact: true }).click()
const get = route => page.request.get(route, { maxRedirects: 0 })
const find = (method, route, start = 0) =>
  events.slice(start).find(e => e.method === method && e.url.pathname === route)
async function until(test, message, timeout = 20000) {
  const start = performance.now()
  while (ms(start) < timeout) {
    const value = await test()
    if (value) return value
    await pause(150)
  }
  throw new CheckError(message)
}
async function read(event, status = 200) {
  if (event.response.status() !== status) {
    const code = (await event.response.json().catch(() => null))?.error?.code
    if (/^[a-z_]+$/.test(code)) results.apiError = code
    throw new CheckError('Unexpected HTTP ' + event.response.status() + ' for ' + event.url.pathname)
  }
  return event.response.json()
}

function unconfirmed(body) {
  return body.confirmed === false && body.save === false && body.comparable === false &&
    body.photos.length === 2 && body.photos.every(photo => photo.visibility === 'unknown' &&
      photo.findings.every(f => f.confirmed === false && f.presence === 'unresolved' &&
        f.extent === null && f.effect === null && f.contradictory === false))
}
async function watch(context) {
  const started = new WeakMap()
  page.on('request', request => started.set(request, performance.now()))
  page.on('pageerror', () => { results.pageErrors++ })
  // No third-party assets, redirects to external services, reviews, or upload retries.
  await context.route('**/*', async route => {
    const request = route.request()
    const url = new URL(request.url())
    const method = request.method()
    const endpoint = url.pathname
    let allowed = method === 'GET' || (method === 'POST' && /^\/api\/auth\/(register|login|logout)$/.test(endpoint)) ||
      (method === 'PATCH' && /^\/api\/admin\/users\/[\da-f-]+$/.test(endpoint))
    if (method === 'POST' && endpoint === '/api/inspections') {
      allowed = allowUploads && ++uploads <= 2 && !!request.headers()['x-csrf-token']
    }
    if (method === 'POST' && endpoint === '/api/bvdi') {
      try { allowed = !!request.headers()['x-csrf-token'] &&
        unconfirmed(request.postDataJSON()) }
      catch { allowed = false }
    }
    if (url.origin !== origin || !allowed) {
      results.blockedRequests = (results.blockedRequests || 0) + 1
      return route.abort('blockedbyclient')
    }
    await route.continue()
  })
  page.on('response', response => {
    const url = new URL(response.url())
    const request = response.request()
    const method = request.method()
    if (!url.pathname.startsWith('/api/')) return
    if (url.pathname.startsWith('/api/auth/') && method !== 'POST') return
    const event = { method, url, response }
    events.push(event)
    if (url.pathname.startsWith('/api/inspections') || url.pathname === '/api/bvdi') {
      event.timing = { method, path: url.pathname, status: response.status(),
        request_id: response.headers()['x-request-id'], headers_ms: ms(started.get(request)),
        unix_ms: Date.now() }
      timings.requests.push(event.timing)
    }
  })
}

async function fill(user) {
  await page.locator('input[name=email]').fill(user.email)
  await page.locator('input[name=password]').fill(user.password)
}
async function login(user, destination) {
  await heading('Sign in')
  await fill(user)
  const offset = events.length
  const start = performance.now()
  await button('Sign in').click()
  const reply = await until(() => find('POST', '/api/auth/login', offset), 'login response')
  check(destination || 'pending login rejected', reply.response.status() === (destination ? 200 : 401))
  if (destination) await heading(destination)
  else await page.getByRole('alert').first().waitFor()
  return ms(start)
}
async function logout() {
  const offset = events.length
  await button('Sign out').click()
  await heading('Sign in')
  const response = await until(() => find('POST', '/api/auth/logout', offset), 'logout response')
  check('session ended ' + offset, response.response.status() === 204 && (await get('/api/auth/me')).status() === 401)
}
async function authenticate() {
  stage('Anonymous access and registration')
  await page.goto('/')
  await page.getByRole('link', { name: 'Enter workspace' }).waitFor()
  await shot('00-landing')
  await page.goto('/inspections/new')
  await heading('Sign in')
  check('protected workspace', (await get('/api/inspections')).status() === 401)
  await page.getByLabel('Email').waitFor()
  await shot('01-login')
  await page.getByRole('link', { name: 'Register as an engineer' }).click()
  await page.getByLabel('Full name').fill('Local QA Engineer')
  await fill(config.engineer)
  await button('Request account').click()
  await page.getByText(/administrator can approve access/i).waitFor()
  check('registered', find('POST', '/api/auth/register')?.response.status() === 202)
  await shot('02-registration')
  await page.getByText('Back to sign in').click()
  await login(config.engineer)
  stage('Account activation')
  await login(config.admin, 'Administration')
  await button('Activate').click()
  await page.getByText('Account updated.').waitFor()
  await logout()
  stage('Engineer sign-in and dashboard')
  timings.login_to_dashboard_ms = await login(config.engineer, 'Inspection dashboard')
  await page.reload()
  await heading('Inspection dashboard')
  await page.getByText(/0 synthetic .* 0 model/).waitFor()
  check('engineer access', (await get('/api/admin/users')).status() === 403)
  check('empty isolated history', (await (await get('/api/inspections')).json()).total === 0)
  await shot('03-dashboard')
}

async function prepare() {
  stage('CPU and memory preflight')
  const info = await until(async () => {
    const system = await (await get('/api/system/info')).json()
    results.readiness = system.readiness
    results.memory = system.local_memory
    check('local CPU only', system.inference_mode === 'local_cpu_validation' && system.synthetic === false)
    if (system.readiness.accepts_inspections && system.local_memory?.can_start) return system
    if (system.readiness.status === 'failed') throw new CheckError('CPU initialization failed')
    await pause(1800)
  }, 'Insufficient memory or model not ready', 120000)
  results.model = info.model
  await navigate('New inspection')
  await page.getByLabel('Choose image A').waitFor({ state: 'attached' })
  await shot('04-workspace')
  stage('Preview and duplicate detection')
  async function select(side, photo) {
    const start = performance.now()
    await page.locator('input[type=file][aria-label$="image ' + side + '"]').setInputFiles(photo.path)
    const preview = page.getByAltText('Preview of image ' + side)
    await preview.locator('..').getByText(photo.name, { exact: true }).waitFor()
    await preview.evaluate(img => img.decode())
    return ms(start)
  }
  const analyze = button('Analyze both images')
  timings.preview_A_ms = await select('A', photos[0])
  await select('B', photos[0])
  const duplicate = page.getByText('Choose two different photographs.', { exact: true })
  await duplicate.waitFor()
  check('duplicate blocked', await analyze.isDisabled() && !find('POST', '/api/inspections'))
  await shot('05-duplicate')
  timings.preview_B_ms = await select('B', photos[1])
  await duplicate.waitFor({ state: 'hidden' })
  await button('Recheck RAM').click()
  await button('Recheck RAM').waitFor()
  await shot('06-previews')
  await until(() => analyze.isEnabled(), 'Analyze disabled after readiness and RAM check')
  return analyze
}

async function analyzePair(analyze) {
  stage('Genuine pair upload')
  allowUploads = true
  analysisStart = performance.now()
  timings.click_unix_ms = Date.now()
  await analyze.click()
  const captured = new Set()
  let last
  const seen = new Set()
  await until(async () => {
    const progress = await page.locator('.upload-footer').evaluateAll(nodes => nodes.map(node => ({
      text: [...node.querySelectorAll('[role=status]')].map(el => el.innerText).join(' '),
      saved: node.querySelector('progress')?.value,
    }))[0])
    if (progress?.text && progress.text !== last) {
      last = progress.text
      timings.progress.push({ ...progress, ms: ms(analysisStart) })
      if (/analyzing|identifying|preparing|locating|extracting|retrieving|processing|elapsed/i.test(last) &&
          !captured.has(progress.saved)) {
        captured.add(progress.saved)
        await shot('07-progress-' + captured.size)
      }
    }
    for (const event of events.filter(e => e.method === 'POST' && e.url.pathname === '/api/inspections')) {
      if (seen.has(event)) continue
      seen.add(event)
      const index = results.reports.length
      const { report } = await read(event, 201)
      event.timing.inspection_id = report.inspection_id
      results.reports.push(report)
      check('fresh local model report ' + index, report.run_kind === 'model' &&
        report.inference_mode === 'local_cpu_validation' && report.adapter_sha256 === config.adapter &&
        report.image_sha256 === photos[index].sha256 && report.human_inspector_review_required === true &&
        event.response.headers()['idempotency-replayed'] !== 'true')
      write()
    }
    if (results.reports.length === 2) return true
    if (await page.getByRole('alert').first().isVisible()) throw new CheckError('Inspection interrupted by portal alert')
  }, 'Pair upload timeout', 440000)
  allowUploads = false
  timings.click_to_both_reports_ms = ms(analysisStart)
  check('independent reports', new Set(results.reports.map(r => r.inspection_id)).size === 2)
  await attempt('Live progress captured', async () => check('progress observed', captured.size > 0))
}

const inspection = id => '/api/inspections/' + id
const orderMatches = (event, ids) => event.url.searchParams.get('first_id') === ids[0] &&
  event.url.searchParams.get('second_id') === ids[1]
const threeLines = lines => lines.length === 3 && lines.every(line => line.trim() && !line.includes('\n'))
const viewer = index => page.locator('.bv-viewer').nth(index)

async function automated(order, ids, offset) {
  const event = await until(() => find('GET', '/api/inspections/compare', offset), 'Compare saved reports')
  const data = results.automated[order] = await read(event)
  if (results.reports.every(r => r.target_review?.predictions)) {
    const screen = data.visual_screening
    check(order + ' photo screening present', screen && threeLines(screen.explanation))
    const panel = page.getByRole('region', { name: 'Photo screening', exact: true })
    await panel.waitFor()
    if (order === 'AB' && !config.replay) timings.click_to_screening_ms = ms(analysisStart)
    check(order + ' default screening', same(await panel.locator('ol li').allTextContents(), screen.explanation) &&
      await page.locator('.bv-observations').count() === 0 && await panel.locator('.bv-viewer').count() === 2)
    for (const [i, key] of ['A','B'].entries()) {
      const item = screen[key]
      const photo = panel.getByRole('article').nth(i)
      check(order + key + ' screening score', (await photo.innerText()).includes(item.screening_level + ' · ' + item.score + '/100'))
      check(order + key + ' FHWA links', same(await photo.locator('a').evaluateAll(links => links.map(a => a.href)),
        item.references.map(ref => ref.url)))
    }
    if (order === 'BA') {
      const prior = results.automated.AB.visual_screening
      check('screening swap', same(prior.A, screen.B) && same(prior.B, screen.A) &&
        screen.priority === ({ A_FIRST: 'B_FIRST', B_FIRST: 'A_FIRST', EQUAL: 'EQUAL' })[prior.priority])
    } else {
      await panel.locator('img').evaluateAll(images => Promise.all(images.map(img => img.decode())))
      await panel.screenshot({path: path.join(out,'Screening.png'), animations:'disabled'})
      await page.pdf({path: path.join(out,'Screening.pdf'), format:'A4', printBackground:true})
    }
    await button('Open engineering assessment').click()
  }
  check(order + ' automated order', orderMatches(event, ids) && data.basis === 'model' &&
    data.human_inspector_review_required && same(data.inspections.map(row => row.inspection_id), ids) &&
    threeLines(data.explanation))
  if (order === 'BA') {
    const first = results.automated.AB
    check('reverse automated priority', first.status === data.status &&
      first.higher_review_priority === data.higher_review_priority &&
      same(first.inspections.map(row => row.level), data.inspections.map(row => row.level).reverse()))
  }
}

async function references(data) {
  const outer = page.locator('.bv-automated > summary')
  if (await outer.count()) await outer.click()
  check('single three-line conclusion', await page.locator('.priority-lines').count() === 1 &&
    await page.locator('.bv-order li').count() === 3)
  const summary = page.locator('summary').filter({ hasText: /Technical evidence and engineering references/i })
  await summary.waitFor()
  if (!await summary.evaluate(el => el.parentElement.open)) await summary.click()
  for (const [i, finding] of data.inspections.entries()) {
    const section = page.locator('[aria-label="Findings for inspection ' + 'AB'[i] + '"]')
    await section.getByRole('heading', { name: 'Engineering references' }).waitFor()
    for (const citation of finding.citations) {
      await section.getByText(citation.title, { exact: true }).first().waitFor()
      await section.getByText(citation.locator, { exact: false }).first().waitFor()
    }
  }
  await shot('13-engineering-references')
  check('retrieved citations or explicit absence', data.inspections.every(f =>
    f.citations.length > 0 || f.reference_status !== 'retrieved'))
}

async function provisional(order, ids, offset) {
  const diagnostics = await Promise.all(ids.map(id => until(
    () => find('GET', inspection(id) + '/diagnostics', offset), 'Browser diagnostics request', 35000)))
  if (diagnostics.every(event => event.response.status() === 404)) {
    await page.getByText(/Engineer-Assisted Assessment|Engineer-assisted grading requires/i).first().waitFor()
    await shot(order + '-legacy-fallback')
    check(order + ' dual 404 fallback', true)
    throw new CheckError('BVDI unavailable on both reports')
  }
  const infos = await Promise.all(diagnostics.map(event => read(event)))
  for (const [i, info] of infos.entries()) {
    // The PNGs are checked in the browser. Keep diagnostic numbers separately from the screenshots.
    const clean = JSON.parse(JSON.stringify(info, (key, value) => key === 'mask' ? undefined : value))
    if (order === 'AB') results.diagnostics[ids[i]] = clean
    else check('same saved diagnostics ' + i, same(results.diagnostics[ids[i]], clean))
  }
  const saved = await until(() => find('GET', '/api/bvdi', offset), 'Lookup ordered review')
  check(order + ' no existing review', orderMatches(saved, ids) && await read(saved) === null)
  const event = await until(() => find('POST', '/api/bvdi', offset), 'Live BVDI preview')
  const inputs = event.response.request().postDataJSON()
  const result = await read(event)
  results.provisional[order] = { inputs, result }
  check(order + ' unconfirmed preview', unconfirmed(inputs) && same(inputs.photos.map(p => p.inspection_id), ids) &&
    result.priority === 'INSUFFICIENT' && result.saved === false && result.reviewed_at === null &&
    result.photos.length === 2 && result.photos.every(p => p.grade === 'Uncertain' && p.missing.length) &&
    threeLines(result.explanation) && result.version && result.rules.length)
  const panel = page.locator('.bv-results')
  const orderPanel = page.locator('.bv-order')
  const preliminary = result.preliminary
  if (results.reports.some(r => r.vision.attempts.some(a => a.prompt_variant === 'photo_impression_v1'))) {
    const estimate = preliminary.photo_check
    const photoPanel = page.getByRole('region', { name: 'AI photo estimate' })
    await photoPanel.waitFor()
    check(order + ' separate photo estimate', threeLines(estimate.explanation) &&
      same(await photoPanel.locator('li').allTextContents(), estimate.explanation))
    if (order === 'BA') {
      const prior = results.provisional.AB.result.preliminary.photo_check
      check('consistent reversed photo estimate', same([...estimate.photos].reverse(), prior.photos) &&
        estimate.outcome === ({ A_FIRST: 'B_FIRST', B_FIRST: 'A_FIRST' }[prior.outcome] ?? prior.outcome))
    }
  }
  const heading = preliminary.field_check ? 'Bridge ' + preliminary.field_check.side + ' first for a steel check' : 'Insufficient evidence'
  await orderPanel.getByRole('heading', { name: heading, exact: true }).waitFor()
  if (order === 'BA') {
    const prior = results.provisional.AB.result.preliminary.field_check
    check('same physical field check on reversal', prior
      ? preliminary.field_check?.side === (prior.side === 'A' ? 'B' : 'A')
      : !preliminary.field_check)
  }
  check(order + ' preview UI', preliminary.outcome === 'INSUFFICIENT' &&
    same(await orderPanel.locator('li').allTextContents(), preliminary.explanation) &&
    preliminary.explanation.every(line => /^[^.!?]+\.$/.test(line)) &&
    await panel.locator('input:checked').count() === 0 && await button('Save reviewed assessment').isDisabled())
  if (order === 'AB' && !config.replay) timings.click_to_bvdi_visible_ms = ms(analysisStart)
  check(order + ' provisional label and replacement', /provisional/i.test(await page.locator('main').innerText()) &&
    await page.locator('.assisted-review').count() === 0)
  for (const [i, info] of infos.entries()) {
    const expected = [...new Set([...info.suggested, ...info.supported])].sort()
    const fields = page.locator('.bv-observations').nth(i)
    const missing = damages.filter(name => !expected.includes(name))
    const options = await fields.getByLabel(/Add missed finding/).locator('option').evaluateAll(rows =>
      rows.map(opt => opt.value).filter(Boolean))
    const prepared = preliminary.cards[i].rows.filter(r => r.screened && !r.conflict).map(r => r.damage)
    check(order + ' unconfirmed findings ' + i,
      same(inputs.photos[i].findings.map(f => f.damage).sort(), expected) &&
      await fields.locator('.bv-row select').inputValue() === 'unknown' &&
      await fields.locator('.bv-finding button[aria-pressed=true]').count() === expected.length &&
      await fields.locator('.bv-finding button[aria-pressed=true]').filter({ hasText: /^Unresolved$/ }).count() === expected.length - prepared.length &&
      await fields.locator('.bv-finding button[aria-pressed=true]').filter({ hasText: /^Present$/ }).count() === prepared.length &&
      await fields.locator('input:checked').count() === 0 && (!missing.length || same(options.sort(), missing.sort())))
  }
  if (order === 'BA') {
    check('reversed evidence mappings', same(preliminary.cards.slice().reverse(),
      results.provisional.AB.result.preliminary.cards))
    const values = row => [row.grade, row.interval, row.missing.slice().sort()]
    check('reverse provisional results', same(result.photos.map(values).reverse(),
      results.provisional.AB.result.photos.map(values)))
  }
  return infos
}

// Decode the actual transparent PNGs and independently count retained pixels, including overlaps.
async function checkMasks(data, index) {
  const measured = await page.evaluate(async ({ width, height, classes }) => {
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    const counts = new Uint8Array(width * height)
    const pixels = {}
    for (const [name, layer] of Object.entries(classes)) {
      if (!layer.mask.startsWith('data:image/png;base64,')) return null
      const img = new Image()
      img.src = layer.mask
      await img.decode()
      if (img.naturalWidth !== width || img.naturalHeight !== height) return null
      ctx.clearRect(0, 0, width, height)
      ctx.drawImage(img, 0, 0)
      const rgba = ctx.getImageData(0, 0, width, height).data
      pixels[name] = 0
      for (let i = 0; i < counts.length; i++) {
        if (!rgba[4 * i + 3]) continue
        pixels[name]++
        if (layer.supported) counts[i]++
      }
    }
    return { pixels, union: counts.filter(c => c > 0).length,
      shared: counts.filter(c => c >= 2).length, triple: counts.filter(c => c >= 3).length }
  }, data)
  const area = data.width * data.height
  check('PNG dimensions and overlap ' + index, measured && data.component_coverage === null &&
    measured.union === data.union_pixels && measured.shared === data.shared_pixels &&
    measured.triple === data.triple_pixels && Math.abs(measured.union / area - data.frame_fraction) < 1e-6 &&
    damages.every(name => measured.pixels[name] === data.classes[name]?.pixels &&
      Math.abs(measured.pixels[name] / area - data.classes[name].fraction) < 1e-6))
}

async function overlay(id, data, index) {
  const scope = viewer(index)
  const click = name => button(name, scope).click()
  const underlay = scope.locator('.bv-image > img')
  await underlay.evaluate(img => img.decode())
  check('authenticated underlay ' + index, await underlay.getAttribute('src') === inspection(id) + '/preview')
  check('SegFormer available ' + index, data && damages.every(name => data.classes[name]))
  await checkMasks(data, index)
  const layers = Object.entries(data.classes).filter(([, layer]) => layer.pixels > 0)
  if (!layers.length) {
    await scope.getByText(/No candidate layers available/).waitFor()
    return
  }
  const active = layers.filter(([, layer]) => layer.supported).map(([, layer]) => layer.mask).sort()
  const masks = scope.locator('.bv-masks img')
  const visible = () => masks.evaluateAll(async imgs => {
    await Promise.all(imgs.map(img => img.decode()))
    return imgs.filter(img => img.getBoundingClientRect().width > 0).map(img => img.src).sort()
  })
  check('only supported by default ' + index, same(await visible(), active))
  await click('Original')
  check('original ' + index, await masks.count() === 0 && await underlay.isVisible())
  if (index === 0) await shot('09-original-A')
  await click('Overlay')
  for (const [damage, layer] of layers) {
    const toggle = scope.locator('.bv-legend .bv-' + damage + ' input')
    check('initial ' + index + ' ' + damage, await toggle.isChecked() === layer.supported)
    await toggle.click()
    check('toggle ' + index + ' ' + damage, (await visible()).includes(layer.mask) !== layer.supported)
    await toggle.click()
  }
  if (!active.length) await scope.locator('.bv-legend input').first().click()
  const opacity = scope.getByLabel('Overlay opacity')
  const zoom = scope.getByLabel('Zoom', { exact: true })
  const before = await underlay.boundingBox()
  await opacity.press('ArrowLeft')
  await zoom.press('ArrowRight')
  check('opacity and zoom ' + index, await scope.locator('.bv-masks').evaluate(el => el.style.opacity) === '0.54' &&
    await zoom.inputValue() === '125' && (await underlay.boundingBox()).width > before.width)
  await click('Enlarge')
  const dialog = page.getByRole('dialog')
  await dialog.waitFor()
  try {
    await underlay.evaluate(img => img.decode())
    await visible()
    await shot('10-enlarged-' + 'AB'[index])
  } finally {
    await button('Close', dialog).click()
  }
  await click('Reset view')
  check('reset ' + index, await zoom.inputValue() === '100' && await opacity.inputValue() === '55' &&
    same(await visible(), active))
  await scope.locator('summary').filter({ hasText: /Diagnostic measurements/i }).click()
  const metrics = await scope.locator('.bv-metrics').innerText()
  check('diagnostic values ' + index, metrics.includes(data.union_pixels.toLocaleString('en-US') + ' px') &&
    metrics.includes((100 * data.frame_fraction).toFixed(3) + '%') && /Unavailable/i.test(metrics))
}

async function inspectForward(ids) {
  await attempt('Automated comparison AB', () => automated('AB', ids, 0))
  let infos
  await attempt('Provisional BVDI AB', async () => {
    infos = await provisional('AB', ids, 0)
  })
  await shot('08-comparison')
  await page.locator('.bv-order').scrollIntoViewIfNeeded()
  await page.locator('.bv-order').evaluate(el => el.scrollIntoView({block:'start',behavior:'instant'}))
  await page.screenshot({path: path.join(out,'08-review.png'), animations:'disabled'})
  results.screenshots.push('08-review.png')
  // Export the same comparison that the portal prints, without editing any observation.
  await attempt('Printable assessment', async () => {
    const download = page.waitForEvent('download')
    await button('Download comparison JSON').click()
    const file = await download
    const exported = JSON.parse(fs.readFileSync(await file.path(), 'utf8'))
    check('pair JSON matches both inspections', exported.requires_engineer_approval &&
      same(exported.inspections.map(r => r.inspection_id), ids) &&
      same(exported.assessment.preliminary, results.provisional.AB.result.preliminary))
    await file.saveAs(path.join(out, 'BridgeInspect_comparison.json'))
    const pdf = await page.pdf({ path: path.join(out,'BridgeInspect_Report.pdf'), format: 'A4',
      printBackground: true, displayHeaderFooter: true, headerTemplate: '<span></span>',
      footerTemplate: '<div style="width:100%;text-align:center;font-size:9px">BridgeInspect AI &nbsp; / &nbsp; Provisional &nbsp; / &nbsp; Engineer review required &nbsp; / &nbsp; <span class="pageNumber"></span></div>' })
    check('PDF generated', pdf.length > 10000 && pdf.subarray(0,4).toString() === '%PDF')
  })
  await attempt('Responsive preliminary comparison', async () => {
    const lines = page.locator('.bv-order li')
    const expected = results.provisional.AB.result.preliminary.explanation
    // Keep axe out of worker memory measurements. Audit the restored real view.
    if (config.replay) {
      const axe = require.resolve('axe-core/axe.min.js', { paths: [path.resolve('frontend')] })
      await page.evaluate(fs.readFileSync(axe, 'utf8'))
      results.accessibility = {}
    }
    try {
      for (const width of [390, 768, 1280]) {
        await page.setViewportSize({ width, height: width === 390 ? 844 : 900 })
        await page.evaluate(() => document.fonts.ready.then(() => undefined))
        await shot('08-comparison-' + width)
        check('comparison fits ' + width, await page.evaluate(() =>
          document.documentElement.scrollWidth <= innerWidth))
        check('same three sentences ' + width, expected.length === 3 &&
          same(await lines.allTextContents(), expected))
        if (config.replay) {
          results.accessibility[width] = await page.evaluate(async () =>
            (await window.axe.run()).violations.map(({ id, nodes }) => ({
              id, targets: nodes.map(node => node.target),
            })))
        }
      }
      if (config.replay) check('no axe violations on comparison',
        Object.values(results.accessibility).every(issues => issues.length === 0))
    } finally {
      await page.setViewportSize(desktop)
    }
  })
  if (infos) await attempt('Evidence to source mapping and draft', async () => {
    for (const [i, card] of results.provisional.AB.result.preliminary.cards.entries()) {
      const links = page.locator('.bv-links').nth(i)
      await links.locator('summary').click()
      check('linked sources ' + i, same(await links.locator('a').evaluateAll(as => as.map(a => a.href)),
        card.guidance.map(r => r.url)) && card.guidance.every(r => card.rows.some(row =>
          row.screened && row.damage === r.damage && row.cue)))
    }
    await shot('08-evidence')
    const task = results.provisional.AB.result.preliminary.field_check
    if (task) {
      await button('Verify or correct observations').click()
      check('field check focuses the correct bar observation', await page.evaluate(side =>
        document.activeElement.closest('[data-finding]')?.dataset.finding === side + '_exposed_reinforcement' &&
        document.activeElement.dataset.check === 'presence', task.side))
    }
    const count = results.provisional.AB.result.preliminary.cards.flatMap(c => c.rows).filter(r => r.screened && !r.conflict).length
    if (count) {
      check('draft has no confirmations', await page.locator('.bv-review input:checked:not(.bv-legend input)').count() === 0 &&
        await page.locator('.bv-finding button[aria-pressed=true]').filter({ hasText: /^Present$/ }).count() === count)
      await page.locator('.bv-order').waitFor()
    }
  })
  if (await viewer(0).count()) {
    if (!infos) infos = await Promise.all(ids.map(id => read(find('GET', inspection(id) + '/diagnostics'))))
    for (const [i, id] of ids.entries()) {
      await attempt('Overlay ' + 'AB'[i], () => overlay(id, infos[i].diagnostic, i))
    }
    await attempt('Diagnostic features and rubric', async () => {
      await page.locator('.bv-results summary').click()
      await page.locator('.bv-results').getByText(results.provisional.AB.result.version, { exact: false }).waitFor()
      await shot('11-diagnostics-and-rules')
    })
    await attempt('Mobile comparison', async () => {
      await page.setViewportSize({ width: 390, height: 844 })
      try {
        await shot('12-mobile')
        check('mobile no horizontal overflow', await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
      } finally {
        await page.setViewportSize(desktop)
      }
    })
  }
  await attempt('Automated evidence and RAG', () => references(results.automated.AB))
}

async function history(ids) {
  await navigate('Inspection history')
  await heading('Inspection history')
  await page.getByText('2 matching records').waitFor()
  await shot('14-history')
  for (const [i, id] of ids.entries()) {
    await page.locator('a.record-link[href="/inspections/' + id + '"]').click()
    await heading('Inspection report')
    await page.getByAltText('Saved bridge inspection photograph').evaluate(img => img.decode())
    const saved = await (await get(inspection(id))).json()
    check('unaltered saved report ' + i, same(results.reports[i], saved.report))
    const downloading = page.waitForEvent('download')
    await button('Download JSON report').click()
    const download = await downloading
    const exported = JSON.parse(fs.readFileSync(await download.path(), 'utf8'))
    delete exported.engineer_review
    check('authenticated JSON download ' + i, same(saved.report, exported))
    await shot('15-report-' + 'AB'[i])
    await navigate('Inspection history')
  }
}

async function selectPair(ids) {
  await navigate('Compare inspections')
  await heading('Compare inspections')
  for (const [i, id] of ids.entries()) {
    await page.getByLabel('Inspection ' + 'AB'[i], { exact: true }).selectOption(id)
  }
  const offset = events.length
  await button('Compare').click()
  return offset
}
async function reverse(ids) {
  const offset = await selectPair(ids)
  await attempt('Reverse saved automated reports', () => automated('BA', ids, offset))
  await attempt('Reverse saved BVDI preview', () => provisional('BA', ids, offset))
  await shot('16-reverse-saved-reports')
}

async function finish(ids) {
  await attempt('No reviewed assessment persisted', async () => {
    for (const [first_id, second_id] of [ids, ids.slice().reverse()]) {
      const response = await get('/api/bvdi?' + new URLSearchParams({ first_id, second_id }))
      check('empty saved review ' + first_id, response.status() === 200 && await response.json() === null)
    }
    check('expected upload count', uploads === (config.replay ? 0 : 2) && (await (await get('/api/inspections')).json()).total === 2)
  })
  await attempt('Logout and private access denial', async () => {
    await logout()
    for (const id of ids) {
      for (const suffix of ['', '/preview', '/diagnostics', '/report/json']) {
        check('signed out ' + id + suffix, (await get(inspection(id) + suffix)).status() === 401)
      }
    }
    await page.goto('/inspections')
    await heading('Sign in')
    await shot('17-signed-out')
  })
  check('no page errors or blocked requests', !results.pageErrors && !results.blockedRequests)
}

async function main() {
  stage('Headless browser setup')
  check('loopback', /^http:\/\/127\.0\.0\.1:\d+$/.test(origin))
  const { chromium } = require(require.resolve('playwright', {
    paths: [path.resolve('outputs/phase10-browser'), path.resolve('frontend'), process.cwd()],
  }))
  results.browser = path.basename(config.browser)
  const browser = await chromium.launch({
    executablePath: config.browser, headless: true, chromiumSandbox: true,
    args: ['--disable-background-networking', '--disable-extensions', '--disable-component-update',
      '--no-proxy-server', '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1'],
  })
  try {
    const context = await browser.newContext({ baseURL: origin, viewport: desktop, serviceWorkers: 'block' })
    page = await context.newPage()
    page.setDefaultTimeout(15000)
    await watch(context)
    if (config.replay) {
      results.scope = 'Saved genuine Qwen reports, fresh mask checks. No new uploads or Qwen inference.'
      results.reports = config.saved
      await page.goto('/login')
      await login(config.engineer, 'Inspection dashboard')
      await selectPair(results.reports.map(report => report.inspection_id))
    } else {
      await authenticate()
      await analyzePair(await prepare())
    }
    const ids = results.reports.map(report => report.inspection_id)
    await attempt('Forward inspection workspace', () => inspectForward(ids))
    await logout()
    await login(config.engineer, 'Inspection dashboard')
    await attempt('History and both saved reports', () => history(ids))
    await attempt('Reverse comparison', () => reverse(ids.slice().reverse()))
    await finish(ids)
  } catch (error) {
    if (page && analysisStart) await shot('interrupted').catch(() => {})
    throw error
  } finally {
    await browser.close()
  }
}
main().catch(fail).finally(() => {
  results.status = results.failures.length ? 'failed' : 'passed'
  write()
  console.log('Browser QA', results.status)
  process.exitCode = results.failures.length ? 1 : 0
})
