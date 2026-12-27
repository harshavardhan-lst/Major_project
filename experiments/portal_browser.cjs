// Run through python -m experiments.local_portal_check --browser.
const { chromium } = require(require.resolve('playwright', {
  paths: [process.cwd(), './frontend', './outputs/phase10-browser'],
}))
const assert = require('node:assert/strict')

async function run() {
  const credentials = JSON.parse(require('fs').readFileSync(0, 'utf8'))
  const browser = await chromium.launch({ headless: true })
  try {
    const page = await browser.newPage({ baseURL: 'http://127.0.0.1:5173' })
    page.setDefaultTimeout(15000)
    const button = name => page.getByRole('button', { name, exact: true })
    const fill = async account => {
      await page.locator('input[name=email]').fill(account + '@example.test')
      await page.locator('input[name=password]').fill(credentials[account])
    }
    const login = async account => {
      await fill(account)
      await button('Sign in').click()
    }
    await page.goto('/register')
    await page.getByLabel('Full name').fill('Browser QA Engineer')
    await fill('engineer')
    await button('Request account').click()
    await page.getByText(/administrator can approve access/).waitFor()
    await page.getByText('Back to sign in').click()
    const denied = page.waitForResponse(r => r.url().endsWith('/api/auth/login'))
    await login('engineer')
    assert.equal((await denied).status(), 401)
    await button('Sign in').waitFor()
    await login('admin')
    await button('Activate').click()
    await page.getByText('Account updated.').waitFor()
    await button('Sign out').click()
    await login('engineer')
    await page.getByRole('heading', { name: 'Inspection dashboard' }).waitFor()
    await page.reload()
    await page.getByRole('heading', { name: 'Inspection dashboard' }).waitFor()
    await page.goto('/inspections/new')
    await page.getByLabel('Choose image A').waitFor({ state: 'attached' })
    await button('Recheck RAM').click()
    const response = await page.request.get('/api/system/info')
    const info = await response.json()
    assert.equal(info.inference_mode, 'local_cpu_validation')
    assert.equal(typeof info.local_memory.commit_available_bytes, 'number')
    await button('Sign out').click()
    await button('Sign in').waitFor()
    assert.equal((await page.request.get('/api/auth/me')).status(), 401)
    console.log(JSON.stringify({ registration: true, pending_denied: true, approval: true,
      engineer_login: true, reload: true, local_upload_page: true, logout: true,
      memory: info.local_memory }))
  } finally {
    await browser.close()
  }
}
run().catch(error => { console.error(error.message); process.exitCode = 1 })
