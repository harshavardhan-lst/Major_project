import lighthouse from 'lighthouse'
import desktop from 'lighthouse/core/config/desktop-config.js'
import { launch } from 'chrome-launcher'
import { preview } from 'vite'

// Only the public landing page is benchmarked. Simulate a signed-out visitor.
const server = await preview({
  configFile: false,
  preview: { host: '127.0.0.1', port: 0 },
  plugins: [{
    name: 'anonymous-session',
    configurePreviewServer(app) {
      app.middlewares.use('/api/auth/me', (_, res) => {
        res.writeHead(401, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: { code: 'unauthenticated' } }))
      })
    },
  }],
})
let chrome
try {
  chrome = await launch({ chromeFlags: ['--headless=new', '--disable-extensions'] })
  for (const width of [390, 1280]) {
    const mobile = width === 390
    const screenEmulation = { mobile, width, height: mobile ? 844 : 900, deviceScaleFactor: 1, disabled: false }
    const { lhr } = await lighthouse(server.resolvedUrls.local[0], {
      port: chrome.port, onlyCategories: ['performance', 'accessibility', 'best-practices'],
      throttlingMethod: 'provided', screenEmulation, logLevel: 'error',
    }, mobile ? undefined : desktop)
    console.log(lhr.finalDisplayedUrl, lhr.lighthouseVersion, lhr.environment.hostUserAgent, lhr.configSettings.screenEmulation)
    console.table(Object.fromEntries(Object.entries(lhr.categories).map(([name, category]) => [name, category.score])))
    console.log(lhr.audits['errors-in-console'].details?.items.map(item => item.description))
    console.log(Object.values(lhr.audits).filter(audit => audit.score === 0).map(audit => audit.id))
  }
} finally {
  await server.close()
  await chrome?.kill()
}
