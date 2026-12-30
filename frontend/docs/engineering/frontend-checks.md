# Frontend verification

Run in `frontend/` with Chrome installed. Tested with Node 22.19.0 and npm 10.9.3 on Windows.

```powershell
npm ci
npm run lint
npm run typecheck
npm test
npm run build
npm run test:routes
npm run test:lighthouse
```

The two browser scripts start temporary loopback previews of the existing production build. Rebuild after source changes. The route checks intercept the API with fictional accounts and synthetic records. They do not contact an inference worker or write to a database. Rerunning them replaces the [15 screenshots](screenshots/) at 390, 768 and 1280 CSS pixels.

- Route checks cover 13 screens at 360, 390, 599, 600, 768, 899, 900, 1024, 1200, 1280 and 1440 px. They check document and table overflow and that chart assets stay off other routes.
- At 390 and 1280 px the suite runs axe and checks keyboard access to login controls, the file chooser, result review and comparison. It checks offline and reconnect behavior. At 390 px it also checks the navigation drawer and Escape.
- Lighthouse measures the anonymous landing page only. The session endpoint returns a fixture HTTP 401. The two device profiles use the host's network and CPU without simulated throttling.

## JavaScript build sizes

Approximate decimal kB from Vite, summing rounded per-file values. The entry row includes preloaded runtimes and excludes lazy routes.

| Build | Entry raw | Entry gzip | Largest raw | All raw | All gzip |
|---|---:|---:|---:|---:|---:|
| main 63d3405 | 389.49 | 118.85 | 416.86 | 806.35 | 237.56 |
| Responsive build | 290.73 | 94.02 | 218.22 | 820.07 | 252.33 |

The initial load shrank. The total across all routes grew. Dashboard-only chart state and utility dependencies stay grouped to avoid initializing selectors out of order.

## Recorded checks

Lint, type check and build passed. Vitest passed 55 tests across six files, including the original 49. Chrome passed 143 route and viewport combinations with no document or inspection-table overflow. Axe reported no violations in the 26 scanned pages. These checks cover fixture states and do not establish WCAG conformance.

Lighthouse 13.9.1 ran on Windows with Headless Chrome 159, an Intel Core i7-12650H with 16 logical processors and 16 GB installed memory. Single runs on the local production preview scored as follows.

| Viewport | Performance | Accessibility | Best practices |
|---|---:|---:|---:|
| 390 × 844 | 100 | 100 | 96 |
| 1280 × 900 | 100 | 100 | 96 |

The console audit flagged the expected 401 from the simulated signed-out session. The production API and sign-in behavior were left intact.

## Manual checks remaining

Verify iOS Safari and Android Chrome with real touch, camera and gallery selection, large text, screen readers, rotation, background suspension and reconnection. Live sign-in, server progress and persistence require a configured backend. Cancel wait aborts browser requests. Server work may continue. Reopening the upload page in the same tab checks recent reports for the signed-in account without matching by filename or silently retrying an upload.
