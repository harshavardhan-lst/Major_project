import { chromium } from 'playwright-core'
import { preview } from 'vite'
import { mkdirSync } from 'node:fs'
import assert from 'node:assert/strict'
import process from 'node:process'
import { createRequire } from 'node:module'

const out = 'docs/engineering/screenshots'
const ids = ['10000000-0000-4000-8000-000000000001','20000000-0000-4000-8000-000000000002']
const items = ids.map((inspection_id,i) => ({
  inspection_id, inspected_at_utc:'2026-12-09T09:30:00Z', inference_mode:'synthetic', review_status:'pending',
  image_filename:'fixture-'+(i+1)+'.jpg', run_kind:'synthetic', visual_severity:'Uncertain', damage_types:['uncertain']
}))
const knowledge = {status:'ready', source_count:1, record_count:1, embedding_dimensions:384, embedding_model:'Test fixture',
  index_state:'ready', embedding_state:'ready', categories:['guideline'], explanation:'Test fixture.'}
const model = {name:'Synthetic fixture',revision:'test'}
const user = {user_id:'fixture',email:'engineer@example.test',full_name:'Test engineer',status:'active',role:'engineer',created_at:0,updated_at:0,last_login_at:null}
const inspection = {
  report:{...items[0],schema_version:2,model,inference_provenance:'synthetic_fixture',
    image:{filename:'fixture-1.jpg',oriented_dimensions:[640,360],processed_dimensions:[640,360],color_mode:'RGB'},
    vision:{observation:{damage_types:['uncertain'],response_status:'fallback',uncertainty_reason:'Test fixture only.',raw_model_response:'Fixture'}, attempts:[]},
    visual_severity:{level:'Uncertain',justification:'No verified visual evidence.',rules_fired:[],rubric_version:'test'},
    limitations:['Synthetic test record.'],inspection_concerns:[],suggested_inspection_follow_up:'Verify the original image.',
    reference_status:'no_matches',retrieved_engineering_references:[],reasoning:{status:'insufficient_evidence',explanation:'No matching protocol.',links:[],cautions:[]},human_inspector_review_required:true},
  review:{status:'pending',notes:'',updated_at_utc:null}
}
const data = {
  '/health':{status:'ok'}, '/auth/google/availability':{enabled:false},
  '/system/info':{synthetic:true,model,knowledge,inference_mode:'synthetic',inference_status:'ready',
    upload_limits:{max_bytes:8388608,max_edge:8192,max_pixels:24000000},inspection_timeout_seconds:120,
    readiness:{status:'ready',database:'ready',knowledge:'ready',inference:'ready',accepts_inspections:true}},
  '/inspections/statistics':{total:2,reviewed:0,by_severity:{Uncertain:2},by_damage:{uncertain:2},by_run_kind:{synthetic:2,model:0},recent:items},
  '/inspections':{items,total:2,limit:20,offset:0}, ['/inspections/'+ids[0]]:inspection,
  '/inspections/compare':{status:'review_required',higher_review_priority:null,reason:'Synthetic reports only.',
    human_inspector_review_required:true,inspections:items.map(item=>({...item,level:'Uncertain',visual_rationale:'Test fixture.',limitations:['Test only.'],citations:[],reference_status:'synthetic'})),
    explanation:['Bridge 1 has a test record.','Bridge 2 has a test record.','Real evidence is needed to compare these bridges.']},
  '/knowledge/status':knowledge,'/admin/users':[user],'/inspection-progress':{stage:null}
}
const routes = {
  landing:['/','.portal'], login:['/login','input[name=email]'], register:['/register','input[name=name]'],
  dashboard:['/','.recharts-surface'],upload:['/inspections/new','.upload-footer'],history:['/inspections','.data-table'],
  result:['/inspections/'+ids[0],'.report-page'],compare:['/compare','select'],profile:['/account','input[type=password]'],
  knowledge:['/knowledge','.knowledge-summary'],about:['/about','main h1'],admin:['/admin','.admin-row'], missing:['/missing','main h1']
}
const server = await preview({configFile:false,preview:{host:'127.0.0.1',port:0}})
const origin = server.resolvedUrls.local[0].replace(/\/$/,'')
const browser = await chromium.launch({channel:'chrome'})
const failures = []
let count = 0
try {
  const page = await browser.newPage({reducedMotion:'reduce'})
  page.setDefaultTimeout(10000)
  // Enable Chromium file chooser interception before keyboard activation.
  page.on('filechooser', chooser => { assert.equal(chooser.isMultiple(), false) })
  let name
  page.on('pageerror',e=>failures.push([name,e.message]))
  await page.route('**/api/**',route=>{
    const req=route.request(), path=new URL(req.url()).pathname.slice(4)
    if (path==='/auth/me' && ['landing','register','login'].includes(name))
      return route.fulfill({status:401,json:{error:{code:'unauthenticated'}}})
    if (path==='/auth/me'||path==='/auth/login')
      return route.fulfill({json:{user:{...user,role:name==='admin'?'administrator':'engineer'},csrf_token:'test',expires_at:Math.floor(Date.now()/1000)+3600}})
    if (path==='/system/info' && name==='upload')
      return route.fulfill({json:{...data[path],inference_mode:'local_cpu_validation', synthetic:false}})
    if (path==='/inspections' && req.method()==='POST')return route.fulfill({json:inspection})
    if (!data[path]) return route.fulfill({status:404,json:{}})
    return route.fulfill({json:data[path]})
  })
  async function tabTo(selector) {
    for(let i=0;i<65;i++){
      await page.keyboard.press('Tab')
      if(await page.locator(selector+':focus').count())return
    }
    throw Error('Cannot tab to '+selector)
  }
  mkdirSync(out,{recursive:true})
  for(const width of [390,1280,768,360,599,600,899,900,1024,1200,1440]){
    await page.setViewportSize({width,height:width<600?844:900})
    for(name of Object.keys(routes)){
      const capture = ['landing','upload','result','history','compare'].includes(name)
      const scan = [390,1280].includes(width)
      try{
        const [path,selector]=routes[name]
        await page.goto(origin+path)
        await page.locator(selector).first().waitFor()
        if (name === 'dashboard') {
          await page.locator('.distribution-table').waitFor({ state: 'attached' })
        } else {
          assert(!await page.evaluate(() => performance.getEntriesByType('resource')
            .some(entry => new URL(entry.name).pathname.startsWith('/assets/chart'))))
        }
        if(name==='compare'){
          await tabTo('select[aria-label="Inspection A"]')
          await page.keyboard.press('ArrowDown')
          await page.keyboard.press('Tab')
          await page.keyboard.press('ArrowDown')
          await page.keyboard.press('Tab')
          await page.keyboard.press('Enter')
          await page.locator('.priority-lines').waitFor()
        }
        if(scan && name==='landing'){
          await page.context().setOffline(true)
          await page.locator('.offline').waitFor()
          await page.context().setOffline(false)
          await page.locator('.offline').waitFor({state:'hidden'})
        }
        if(width===390 && name==='dashboard'){
          await tabTo('.mobile-toggle')
          await page.keyboard.press('Enter')
          await page.locator('nav a:focus').waitFor()
          await page.keyboard.press('Escape')
          await page.locator('.mobile-toggle:focus').waitFor()
        }
        if(scan && name==='login'){
          await tabTo('input[name=email]')
          await page.keyboard.press('Tab')
          assert(await page.locator('input[type=password]:focus').count())
          await tabTo('button.btn-primary')
        }
        if(scan && name==='upload'){
          await tabTo('input[type=file]')
          const picker = page.waitForEvent('filechooser')
          await page.keyboard.press('Space')
          await (await picker).setFiles([])
          await page.keyboard.press('Tab')
          assert(await page.locator('input[aria-label="Choose image B"]:focus').count())
        }
        if(scan && name==='result') await tabTo('select')
        await page.evaluate(()=>window.scrollTo(0,0))
        const overflow=await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth)
        if(await page.evaluate(()=>[...document.querySelectorAll('.table-wrap')].some(el=>el.scrollWidth>el.clientWidth+1)))failures.push([width,name,'table overflow'])
        if(overflow>0)failures.push([width,name,'overflow',overflow,await page.evaluate(()=>[...document.querySelectorAll('main *')].filter(x=>x.getBoundingClientRect().right>innerWidth+1).slice(0,5).map(x=>x.className))])
        if(scan){
          await page.addScriptTag({path:createRequire(import.meta.url).resolve('axe-core/axe.min.js')})
          const issues=await page.evaluate(async()=> (await window.axe.run()).violations.map(v=>[v.id,v.nodes.slice(0,3).map(n=>n.target.join(' '))]))
          if(issues.length)failures.push([width,name,issues])
        }
        if(capture && [390,768,1280].includes(width))await page.screenshot({path:out+'/'+name+'-'+width+'.png',fullPage:true,animations:'disabled'})
        count++
      }catch(e){failures.push([width,name,e.message.slice(0,145)])}
    }
    if (failures.length) process.exitCode = 1
    console.log(width, count, JSON.stringify(failures.splice(0)))
  }
}finally{await browser.close();await server.close()}
