// Run only via bvdi_fixture_browser.py. No genuine inspections or engineer evidence.
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const { chromium } = require('../outputs/phase10-browser/node_modules/playwright')
const cfg = JSON.parse(fs.readFileSync(0,'utf8'))
async function run(browser) {
  const page = await browser.newPage({viewport:{width:1440,height:960}})
  page.setDefaultTimeout(9000)
  const api = page.request
  const response = await api.post(cfg.url+'/api/auth/login', {
    headers:{Origin:cfg.url},data:{email:cfg.email,password:cfg.password}
  })
  assert.equal(response.status(),200)
  const headers = {Origin:cfg.url,'X-CSRF-Token':(await response.json()).csrf_token}
  const ids = []
  for (const f of cfg.files) {
    const r = await api.post(cfg.url+'/api/inspections',{headers,multipart:{file:fs.createReadStream(f)}})
    assert.equal(r.status(),201)
    ids.push((await r.json()).report.inspection_id)
  }
  async function compare() {
    await page.goto(cfg.url+'/compare')
    await page.getByLabel('Inspection A',{exact:true}).selectOption(ids[0])
    await page.getByLabel('Inspection B',{exact:true}).selectOption(ids[1])
    await page.getByRole('button',{name:'Compare',exact:true}).click()
    await page.locator('.bv-review').waitFor()
    await page.addStyleTag({content:'.bv-review::before, [aria-label="Comparative recommendation"]::before {display:block; content:"SYNTHETIC SOFTWARE TEST • NO ENGINEERING ASSESSMENT"; background:#ffe2b8;color:#582900;padding:8px;font-weight:bold}'})
  }
  await compare()
  await page.addStyleTag({content:'.bv-order::before {display:block; content:"SYNTHETIC SOFTWARE TEST"; background:#ffe2b8}'})
  const result = page.locator('.bv-order')
  const records = []
  for (const [a,b,priority] of [[[3,2],[1,1],'A_FIRST'],[[1,1],[3,2],'B_FIRST'],[[2,1],[2,2],'EQUAL'],[[2,0],[0,2],'INSUFFICIENT']]) {
    for(const [i,pair] of [a,b].entries()){
      const box = page.locator('.bv-observations').nth(i)
      await box.locator('select').first().selectOption('adequate')
      await box.getByRole('button',{name:'Present',exact:true}).click()
      await box.getByLabel('Location in photo').fill('lower edge')
      const selects = box.locator('.bv-finding select')
      await selects.nth(0).selectOption(String(pair[0]))
      await selects.nth(1).selectOption(String(pair[1]))
      await box.locator('.bv-verify input').check()
    }
    const comparable = page.getByLabel('These views are comparable.')
    if (!await comparable.isChecked()) await comparable.check()
    const pending = page.waitForResponse(r=>r.url().endsWith('/api/bvdi') && r.request().method()==='POST' && r.request().postDataJSON().confirmed)
    await page.getByLabel('I confirm this assessment and its limitations.').check()
    const data = await (await pending).json()
    assert.equal(data.priority,priority)
    // The fixture has no field protocols. BVDI math must not override this gate.
    assert.equal(data.preliminary.outcome,'INSUFFICIENT')
    records.push([priority,data.photos.map(p=>p.grade),data.explanation])
    await result.getByText(data.preliminary.explanation[2],{exact:true}).waitFor()
    assert.equal(await result.locator('.priority-lines li').count(),3)
    await result.screenshot({path:path.join(cfg.out,'SYNTHETIC-'+priority+'.png')})
    await page.getByRole('button',{name:'Save reviewed assessment'}).click()
    await page.getByText('Reviewed assessment saved',{exact:true}).waitFor()
    await compare()
    await page.getByText('Reviewed assessment saved',{exact:true}).waitFor()
    await result.getByText(data.preliminary.explanation[2],{exact:true}).waitFor()
  }
  fs.writeFileSync(path.join(cfg.out,'synthetic.json'),JSON.stringify(records,null,2))
  console.log('Four BVDI fixture outcomes, source abstention, save and reload verified.')
}
chromium.launch({executablePath:cfg.browser,headless:true}).then(async b=>{try{await run(b)}finally{await b.close()}}).catch(e=>{console.error(e.message.replaceAll(cfg.password,'[hidden]'));process.exitCode=1})
