// Measure the real built frontend against the loopback diagnostic server.
const assert = require('node:assert/strict')
const path = require('node:path')
const fs = require('node:fs')
const { chromium } = require(path.resolve(__dirname, '../../../outputs/phase10-browser/node_modules/playwright'))

async function main() {
  const [origin, fixture, screenshots] = process.argv.slice(2)
  const users = JSON.parse(fs.readFileSync(0, 'utf-8'))
  if (new URL(origin).hostname !== '127.0.0.1') throw new Error('The audit uses loopback only.')
  const chrome = path.join(process.env.ProgramFiles, 'Google/Chrome/Application/chrome.exe')
  const browser = await chromium.launch({ headless: true, executablePath: chrome })
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
    if (screenshots) fs.mkdirSync(screenshots, { recursive: true })
    async function capture(name) {
      if (!screenshots) return
      await page.evaluate(() => {
        if (document.activeElement instanceof HTMLElement) document.activeElement.blur()
        window.scrollTo(0, 0)
      })
      await page.screenshot({ path: path.join(screenshots, name), fullPage: true, animations: 'disabled' })
    }
    const errors = []
    const calls = []
    page.on('pageerror', (error) => errors.push(error.name))
    page.on('request', (request) => {
      const url = new URL(request.url())
      if (url.origin === origin && url.pathname.startsWith('/api')) calls.push([request.method(), url.pathname])
    })
    const browserRequest = page.request
    const nav = page.getByRole('navigation', { name: 'Main navigation' })
    async function login(user, destination) {
      await page.getByRole('heading', { name: 'Sign in' }).waitFor()
      await page.getByLabel('Email').fill(user.email)
      await page.getByLabel('Passphrase').fill(user.password)
      await page.getByRole('button', { name: 'Sign in' }).click()
      await page.getByRole('heading', { name: destination }).waitFor()
    }
    async function logout() {
      await page.getByRole('button', { name: 'Sign out' }).click()
      await page.getByRole('heading', { name: 'Sign in' }).waitFor()
    }
    await page.goto(origin)
    await page.getByRole('link', { name: 'Enter workspace' }).waitFor()
    await capture('00-landing.png')
    await page.getByRole('link', { name: 'Request access' }).click()
    await page.getByLabel('Full name').waitFor()
    await capture('00-register.png')
    await page.goto(origin + '/inspections/new')
    const anonymous = await browserRequest.post(origin + '/api/inspections', {
      headers: { Origin: origin }, multipart: { file: fs.createReadStream(fixture) },
    })
    assert.equal(anonymous.status(), 401)
    await page.getByRole('heading', { name: 'Sign in' }).waitFor()
    await capture('01-sign-in.png')
    const signInStarted = Date.now()
    await login(users.engineer_a, 'Inspection dashboard')
    const browserLoginMs = Date.now() - signInStarted
    await page.getByText('3 synthetic · 0 model').waitFor()
    await capture('02-dashboard.png')
    await nav.getByRole('link', { name: 'New inspection' }).click()
    await page.getByText('Synthetic demonstration mode').waitFor()
    const input = page.getByLabel('Select bridge image')
    const selectionStart = await page.evaluate(() => performance.now())
    await input.setInputFiles(fixture)
    await page.getByRole('heading', { name: 'Uploaded image preview' }).waitFor()
    const selectionToPreview = await page.evaluate((start) => performance.now() - start, selectionStart)
    await capture('03-new-inspection.png')
    const clickStart = await page.evaluate(() => performance.now())
    const clickTraceStart = calls.length
    const created = page.waitForResponse((response) => response.url() === origin + '/api/inspections'
      && response.request().method() === 'POST', { timeout: 180_000 })
    await page.getByRole('button', { name: 'Analyze bridge' }).click()
    const response = await created
    assert.equal(response.status(), 201)
    const data = await response.json()
    assert.equal(data.report.run_kind, 'synthetic')
    await page.getByRole('heading', { name: 'Inspection summary' }).waitFor()
    const timings = await page.evaluate(({ selectionStart, clickStart, origin, id }) => {
      const resources = performance.getEntriesByType('resource')
      const upload = resources.find((item) => item.name === origin + '/api/inspections')
      const detail = resources.find((item) => item.name === origin + '/api/inspections/' + id)
      return {
        selection_to_preview_ms: clickStart - selectionStart,
        click_to_report_ms: performance.now() - clickStart,
        upload_request_ms: upload?.duration,
        report_detail_request_ms: detail?.duration,
        summary_visible_after_detail_response_ms: detail ? performance.now() - detail.responseEnd : undefined,
      }
    }, { selectionStart, clickStart, origin, id: data.report.inspection_id })
    timings.selection_to_preview_ms = selectionToPreview
    assert.equal(calls.slice(clickTraceStart).filter(([method, pathname]) => method === 'POST' && pathname === '/api/inspections').length, 1)
    assert.deepEqual(errors, [])
    assert.equal(calls.filter(([method, pathname]) => method === 'GET' && pathname === `/api/inspections/${data.report.inspection_id}`).length, 1)
    await page.getByText('Synthetic inspection result').waitFor()
    await page.getByRole('img', { name: 'Uploaded bridge image' }).waitFor()
    const technical = page.locator('details[data-print-expand]')
    assert.equal(await technical.count(), 7)
    assert.equal(await page.locator('details[data-print-expand][open]').count(), 0)
    await capture('04-concise-report.png')
    const evidence = page.locator('summary').filter({ hasText: 'Damage location and visual evidence' })
    await page.keyboard.press('Tab')
    await evidence.focus()
    assert.equal(await evidence.evaluate((element) => element.matches(':focus-visible')), true)
    await page.keyboard.press('Enter')
    await page.getByText('Visible evidence', { exact: true }).waitFor()
    await page.locator('summary').filter({ hasText: 'Engineering references' }).click()
    await page.locator('summary').filter({ hasText: 'Severity assessment and applied rubric' }).click()
    await capture('05-expanded-technical-evidence.png')
    const openSummaries = page.locator('details[data-print-expand][open] > summary')
    while (await openSummaries.count()) await openSummaries.first().click()
    const review = page.waitForResponse((response) => response.request().method() === 'PATCH'
      && response.url() === `${origin}/api/inspections/${data.report.inspection_id}/review`)
    await page.getByLabel('Review status').selectOption('reviewed')
    await page.getByLabel('Review notes').fill('Synthetic fixture reviewed for the local report workflow.')
    await page.getByRole('button', { name: 'Save review' }).click()
    assert.equal((await review).status(), 200)
    await page.getByText('Engineer review saved.').waitFor()
    await page.locator('summary').filter({ hasText: 'Review history' }).click()
    await page.locator('.review-history-list').getByText('Synthetic fixture reviewed for the local report workflow.').waitFor()
    await capture('06-engineer-review.png')
    await page.locator('summary').filter({ hasText: 'Review history' }).click()
    await page.setViewportSize({ width: 390, height: 844 })
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true)
    await capture('07-mobile-report.png')
    await page.setViewportSize({ width: 1440, height: 900 })
    if (screenshots) {
      await page.pdf({ path: path.join(screenshots, '08-print-report.pdf'), preferCSSPageSize: true, printBackground: true })
      await page.emulateMedia({ media: 'print' })
      await page.evaluate(() => window.dispatchEvent(new Event('beforeprint')))
      assert.equal(await page.locator('details[data-print-expand][open]').count(), 7)
      await capture('08-print-preview.png')
      await page.evaluate(() => window.dispatchEvent(new Event('afterprint')))
      await page.emulateMedia({ media: 'screen' })
      assert.equal(await page.locator('details[data-print-expand][open]').count(), 0)
    }
    for (const [format, extension] of [['JSON', 'json'], ['Markdown', 'md']]) {
      const download = page.waitForEvent('download')
      await page.getByRole('button', { name: `Download ${format} report` }).click()
      assert.equal((await download).suggestedFilename(), `inspection_${data.report.inspection_id}.${extension}`)
    }
    await nav.getByRole('link', { name: 'Inspection history' }).click()
    await page.getByRole('row', { name: /Reviewed/ }).waitFor()
    await capture('09-history.png')
    await nav.getByRole('link', { name: 'Compare inspections' }).click()
    await capture('10-comparison-selectors.png')
    const firstSelect = page.getByLabel('Inspection A', { exact: true })
    await firstSelect.locator('option').nth(2).waitFor({ state: 'attached' })
    await firstSelect.selectOption({ index: 2 })
    await page.getByLabel('Inspection B', { exact: true }).selectOption({ index: 3 })
    await page.getByRole('button', { name: 'Compare', exact: true }).click()
    await page.getByText('Human engineer review required.').waitFor()
    await capture('10-comparison.png')
    for (const [label, file] of [['Your account','11-profile'],['Knowledge base','12-knowledge'],['About project','13-about']]) {
      await nav.getByRole('link', { name: label }).click()
      await page.getByRole('heading', { name: label, exact: true }).waitFor()
      await capture(file + '.png')
    }
    await nav.getByRole('link', { name: 'Dashboard' }).click()
    await page.getByText('4 synthetic · 0 model').waitFor()
    timings.page_errors = errors.length
    assert.deepEqual(errors, [])
    timings.review_downloads_history_dashboard = true
    const previous = (await page.context().cookies(origin)).find((cookie) => cookie.name === 'bridge_session')
    assert.ok(previous && previous.httpOnly)
    await logout()
    assert.equal((await browserRequest.get(origin + '/api/auth/me', {
      headers: { Cookie: `${previous.name}=${previous.value}` },
    })).status(), 401)
    await login(users.engineer_b, 'Inspection dashboard')
    await page.getByText('0 synthetic · 0 model').waitFor()
    const privatePath = origin + '/api/inspections/' + data.report.inspection_id
    for (const suffix of ['', '/report/json', '/report/markdown', '/review/history']) {
      assert.equal((await browserRequest.get(privatePath + suffix)).status(), 404)
    }
    const bSession = await (await browserRequest.get(origin + '/api/auth/me')).json()
    assert.equal((await browserRequest.patch(privatePath + '/review', {
      headers: { Origin: origin, 'X-CSRF-Token': bSession.csrf_token }, data: { status: 'reviewed' },
    })).status(), 404)
    await nav.getByRole('link', { name: 'New inspection' }).click()
    await page.getByLabel('Select bridge image').setInputFiles(fixture)
    const second = page.waitForResponse((response) => response.url() === origin + '/api/inspections'
      && response.request().method() === 'POST')
    await page.getByRole('button', { name: 'Analyze bridge' }).click()
    const bReport = await second
    assert.equal(bReport.status(), 201)
    assert.notEqual((await bReport.json()).report.inspection_id, data.report.inspection_id)
    await page.getByRole('heading', { name: 'Inspection report' }).waitFor()
    await nav.getByRole('link', { name: 'Dashboard' }).click()
    await page.getByText('1 synthetic · 0 model').waitFor()
    await nav.getByRole('link', { name: 'Inspection history' }).click()
    await page.getByText('1 matching records').waitFor()
    await logout()
    await login(users.administrator, 'Administration')
    await page.getByText(users.engineer_a.email, { exact: false }).waitFor()
    assert.equal(await nav.getByRole('link', { name: 'New inspection' }).count(), 0)
    assert.equal((await browserRequest.get(privatePath)).status(), 403)
    await capture('14-administration.png')
    await page.getByRole('button', { name: 'Security events' }).click()
    await page.getByText(/Logout · Success/i).first().waitFor()
    assert.deepEqual(errors, [])
    timings.browser_login_to_workspace_ms = browserLoginMs
    timings.accounts_checked = 3
    timings.cross_user_access_denied = true
    timings.logout_revocation_verified = true
    timings.anonymous_upload_rejected = true
    timings.keyboard_and_mobile_verified = true
    console.log(JSON.stringify(timings))
  } finally {
    await browser.close()
  }
}

main().catch((error) => { console.error(error.message); process.exitCode = 1 })
