import { chromium, devices, webkit } from '@playwright/test'

const [input, option] = process.argv.slice(2)
if (!input || (option && option !== '--webkit')) {
  throw new Error('Usage: node scripts/check_deployment_runtime.mjs <site-url> [--webkit]')
}
const root = new URL(input.endsWith('/') ? input : `${input}/`)
const mobile = option === '--webkit'
const browser = await (mobile ? webkit : chromium).launch({ headless: true })
const page = await browser.newPage(mobile ? devices['iPhone 13'] : { viewport: { width: 1440, height: 900 } })
const failedResponses = []
const initialRequests = []

page.on('response', (response) => {
  const url = new URL(response.url())
  if (url.origin === root.origin && response.status() >= 400) {
    failedResponses.push(`${response.status()} ${url.pathname}`)
  }
})
page.on('request', (request) => initialRequests.push(new URL(request.url()).pathname))

async function assertLoadedImage(image, description) {
  await image.scrollIntoViewIfNeeded()
  await image.evaluate((element) => Promise.race([
    element.decode(),
    new Promise((_, reject) => window.setTimeout(() => reject(new Error('Image decoding timed out')), 10_000)),
  ]))
  if (!await image.evaluate((element) => element.naturalWidth > 0)) {
    throw new Error(`${description} failed to load`)
  }
}

try {
  await page.goto(root.toString(), { waitUntil: 'networkidle' })
  await assertLoadedImage(page.locator('.wordmark-wizard'), 'Wizard wordmark')
  const hero = page.locator('.research-hero-evidence')
  await hero.locator('img').evaluate((image) => image.decode())
  await hero.scrollIntoViewIfNeeded()
  await page.waitForFunction(() => document.querySelector('.hero-film-controls progress')?.value > 0)
  await hero.getByRole('button', { name: 'Pause overview' }).click()
  if (!await hero.locator('canvas').count() || initialRequests.some((path) => path.endsWith('evo-mapf-v17.mp4'))) {
    throw new Error('Expected the transparent animation to run without the fallback video')
  }
  if (initialRequests.some((path) => /\/data\/(?:evolution|results|episodes)\//.test(path))) {
    throw new Error('Below-the-fold evidence loaded during the initial viewport')
  }
  await page.locator('.site-header').getByRole('link', { name: /Dataset/ }).waitFor()

  await page.getByRole('link', { name: 'Explore results' }).click()
  await page.locator('#evaluation').getByRole('button', { name: 'Dense Warehouse', exact: true }).click()
  await page.getByRole('heading', { name: 'Dense Warehouse', exact: true }).waitFor()
  await assertLoadedImage(page.locator('.focused-map-preview img'), 'Focused result map')
  const families = page.getByRole('combobox', { name: 'Map family' })
  for (const map of ['Dense Warehouse', 'Empty Room', 'Dense Warehouse', 'Empty Room']) {
    await families.selectOption({ label: map })
    const focused = page.locator('.focused-results')
    await focused.getByRole('heading', { name: map, exact: true }).waitFor()
    if (await focused.locator('svg.result-chart').count() !== 3) {
      throw new Error('Selecting a map did not replace the earlier charts')
    }
  }
  await page.goto(new URL('?suite=extended#appendix', root).toString())
  await page.waitForURL((url) => url.hash === '#evaluation' && !url.searchParams.has('suite'))
  await page.locator('.paper-grid').waitFor()
  await page.getByRole('link', { name: 'Compare policies' }).click()
  const player = page.locator('.native-episode-player')
  await player.locator('canvas').first().waitFor()
  if (await player.getByLabel('Episode timestep').inputValue() !== '0') {
    throw new Error('The featured replay did not open at its first frame')
  }

  initialRequests.length = 0
  await page.goto(new URL('?program=81#evolution', root).toString())
  const program = page.locator('.program-detail.is-pinned')
  await assertLoadedImage(program.locator('.program-maps img').first(), 'Evolution map')
  await program.getByRole('tab', { name: 'Source & Memory' }).click()
  await program.getByText('Complete generator source').waitFor()
  if (initialRequests.some((path) => /\/data\/evolution\/rollouts\//.test(path))) {
    throw new Error('Removed evolution rollout path was requested')
  }

  await page.goto(new URL('?episode=berlin-1-256-512-s16#policy-evidence', root).toString())
  await player.locator('canvas').first().waitFor()
  if (await player.locator('canvas').count() !== 4 ||
      await player.getByLabel('Seed', { exact: true }).inputValue() !== 'berlin-1-256-512-s16') {
    throw new Error('The direct link did not restore the native paired episode')
  }

  const staticPage = await browser.newPage({ javaScriptEnabled: false })
  await staticPage.goto(root.toString())
  await staticPage.getByRole('heading', { name: 'Held-out benchmark' }).waitFor()
  await assertLoadedImage(staticPage.getByRole('img', { name: /Paper Figure 4/ }), 'Static results figure')
  await staticPage.close()

  if (failedResponses.length) throw new Error(`Failed requests:\n${failedResponses.join('\n')}`)
  console.log(JSON.stringify({ url: root.toString(), browser: mobile ? 'mobile WebKit' : 'Chromium', status: 'valid' }, null, 2))
} finally {
  await browser.close()
}
