import { expect, test } from '@playwright/test'

test('renders the narrative page without horizontal overflow', async ({ page }, testInfo) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/')

  await expect(page.locator('h1')).toContainText('Learning Where to Learn')
  const authorLinks = page.locator('.hero-authors a')
  await expect(authorLinks).toHaveCount(5)
  await expect(page.getByRole('link', { name: 'View Artem Pshenitsyn on Google Scholar' })).toHaveAttribute(
    'href',
    /user=tGfUmsoAAAAJ/,
  )
  await expect(page.getByRole('link', { name: 'View Alexey Skrynnik on Google Scholar' })).toHaveAttribute(
    'href',
    /user=ITgs9IMAAAAJ/,
  )
  await expect(authorLinks.first()).toHaveAttribute('target', '_blank')
  const hero = page.locator('.research-hero')
  const result = hero.locator('.hero-result')
  await expect(result).toContainText('40.6%')
  await expect(result).toContainText('96.9%')
  await expect(result).toContainText('Dense Warehouse · 128 agents')
  await expect(hero.locator('.hero-film-stage img')).toHaveAttribute('src', /evo-mapf-v17\.webp$/)
  await expect(hero.locator('.hero-film-stage img')).toBeVisible()
  await expect(hero.getByRole('button', { name: 'Play overview' })).toBeVisible()
  await expect(hero.getByRole('link', { name: 'Explore results' })).toHaveAttribute('href', '#evaluation')
  await expect(hero.getByRole('link', { name: 'Compare policies' })).toHaveAttribute(
    'href', '?episode=dense-warehouse-128-s0#policy-evidence',
  )
  await expect(page.locator('.wordmark-wizard')).toHaveAttribute('alt', '')
  await expect.poll(() => page.locator('.wordmark-wizard').evaluate((image: HTMLImageElement) => image.naturalWidth)).toBe(96)
  await expect(page.getByRole('heading', { name: 'Abstract', exact: true })).toBeVisible()
  await expect(page.locator('.abstract-copy')).toContainText('86.8% to 95.7%')
  await expect(page.locator('.site-nav a')).toHaveCount(5)
  await expect(page.getByRole('heading', { name: /What makes a good training environment/ })).toBeVisible()
  await expect(page.getByRole('tab', { name: /Rotate together/ })).toHaveAttribute('aria-selected', 'true')
  await expect(page.locator('.recorded-badge').getByText('Expert demonstration', { exact: true })).toBeVisible()
  await expect(page.getByText('What enters training.', { exact: true })).toBeVisible()
  await expect(page.getByRole('heading', { name: /How Evo-MAPF learns where to train/ })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'How the search improved the active policy' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'How well does the policy generalize?' })).toBeVisible()
  await expect(page.locator('#appendix, #discussion')).toHaveCount(0)
  await expect(page.locator('.site-header a[href="#appendix"], .site-header a[href="#discussion"]')).toHaveCount(0)
  await page.locator('#motivation summary').click()
  await expect(page.getByRole('link', { name: 'PRIMAL paper on arXiv (opens in a new tab)', exact: true })).toHaveAttribute('href', 'https://arxiv.org/abs/1809.03531')
  await expect(page.getByRole('link', { name: 'MAGAT paper on arXiv (opens in a new tab)', exact: true })).toHaveAttribute('href', 'https://arxiv.org/abs/2011.13219')
  await expect(page.getByRole('link', { name: 'DCC paper on arXiv (opens in a new tab)', exact: true })).toHaveAttribute('href', 'https://arxiv.org/abs/2109.05413')
  await expect(page.getByRole('link', { name: 'SCRIMP paper on arXiv (opens in a new tab)', exact: true })).toHaveAttribute('href', 'https://arxiv.org/abs/2303.00605')
  await expect(page.getByRole('link', { name: 'MAPF-GPT paper on arXiv (opens in a new tab)', exact: true })).toHaveAttribute('href', 'https://arxiv.org/abs/2409.00134')
  await expect(page.getByRole('link', { name: 'MAPF-GPT-DDG paper on arXiv (opens in a new tab)', exact: true })).toHaveAttribute('href', 'https://arxiv.org/abs/2506.23793')
  await expect(page.getByRole('link', { name: 'LaCAM3 paper on arXiv (opens in a new tab)', exact: true }).first()).toHaveAttribute('href', 'https://arxiv.org/abs/2308.04292')
  await expect(page.getByRole('link', { name: 'LC-MAPF paper on arXiv (opens in a new tab)', exact: true }).first()).toHaveAttribute('href', 'https://arxiv.org/abs/2605.07637')
  const method = page.locator('#method')
  const diagram = method.getByRole('figure', { name: 'Evo-MAPF method diagram' })
  const narrow = (page.viewportSize()?.width ?? 0) < 640
  await expect(diagram.locator('img:visible')).toHaveCount(narrow ? 5 : 1)
  await diagram.scrollIntoViewIfNeeded()
  await expect.poll(() => diagram.locator('img:visible').first().evaluate(
    (image: HTMLImageElement) => [image.naturalWidth, image.naturalHeight],
  )).toEqual([1000, 422])
  await expect(method.locator('figcaption, details')).toHaveCount(0)
  await page.evaluate(() => window.scrollTo(0, 0))
  await expect(page.locator('.secondary-interactions')).toHaveCount(0)
  await expect(page.locator('.result-reading')).toHaveCount(0)
  await expect(page.locator('#resources')).toHaveCount(1)
  await expect(page.locator('.interaction-bridge')).toHaveCount(0)
  await expect(page.locator('.code-figure')).toHaveCount(0)
  await expect(page.locator('.site-footer')).toHaveCount(1)
  await expect(page.locator('.site-header').getByRole('link', { name: /Dataset/ })).toBeVisible()

  const heroCopyBounds = await page.locator('.hero-copy').boundingBox()
  const heroMediaBounds = await page.locator('.research-hero-evidence').boundingBox()
  expect(heroCopyBounds).not.toBeNull()
  expect(heroMediaBounds).not.toBeNull()

  if ((heroMediaBounds?.x ?? 0) > (heroCopyBounds?.x ?? 0) + 40) {
    expect((heroCopyBounds?.x ?? 0) + (heroCopyBounds?.width ?? 0)).toBeLessThanOrEqual(heroMediaBounds?.x ?? 0)
  } else {
    expect((heroCopyBounds?.y ?? 0) + (heroCopyBounds?.height ?? 0)).toBeLessThanOrEqual(heroMediaBounds?.y ?? 0)
  }

  if (testInfo.project.name === 'wide-desktop' || testInfo.project.name === 'desktop') {
    const shellWidth = await page.locator('.page-shell').first().evaluate((element) => element.getBoundingClientRect().width)
    expect(Math.abs(shellWidth - 1180)).toBeLessThanOrEqual(1)
    const readingColumns = await page.locator('.reading-column').evaluateAll((elements) => elements.map((element) => {
      const bounds = element.getBoundingClientRect()
      return { left: bounds.left, width: bounds.width }
    }))
    expect(readingColumns.length).toBeGreaterThanOrEqual(5)
    expect(readingColumns.every(({ left, width }) => (
      Math.abs(width - 760) <= 1 && Math.abs(left - readingColumns[0].left) <= 1
    ))).toBe(true)
    expect((heroMediaBounds?.y ?? 0) + (heroMediaBounds?.height ?? 0)).toBeLessThanOrEqual(
      await page.evaluate(() => window.innerHeight),
    )
  }

  const narrativeAlignment = await page.locator('.abstract-copy').evaluateAll(
    (elements) => elements.map((element) => ({
      textAlign: window.getComputedStyle(element).textAlign,
      textAlignLast: window.getComputedStyle(element).textAlignLast,
    })),
  )
  if ((page.viewportSize()?.width ?? 0) > 760) {
    expect(narrativeAlignment.every(({ textAlign, textAlignLast }) => (
      textAlign === 'justify' && textAlignLast === 'left'
    ))).toBe(true)
  } else {
    expect(narrativeAlignment.every(({ textAlign }) => textAlign === 'left')).toBe(true)
  }
  const interactionImages = page.locator('.interaction-media img')
  await expect(interactionImages).toHaveCount(0)

  const storySource = await page.locator('.coordination-visual img').getAttribute('src')
  expect(storySource).toContain('/interactions/v4/story/compact-rotation-solution.svg')
  const storySvg = await page.evaluate(async (src) => fetch(src).then((response) => response.text()), storySource)
  expect(storySvg).toContain('class="context-agent"')
  expect(storySvg).toContain('class="focus-agent"')
  expect(storySvg).toContain('class="expert-action"')

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow).toBeLessThanOrEqual(1)

  await page.screenshot({
    path: testInfo.outputPath('full-page.png'),
    fullPage: true,
    animations: 'disabled',
  })
})

test('uses one complete responsive section navigation', async ({ page }) => {
  await page.goto('/')

  const expectedSections = [
    ['Abstract', '#abstract'],
    ['Motivation', '#motivation'],
    ['Method', '#method'],
    ['Evolution', '#evolution'],
    ['Results', '#evaluation'],
  ] as const
  const primaryNavigation = page.getByRole('navigation', { name: 'Primary navigation' })
  const sectionToggle = page.getByRole('button', { name: 'Sections' })
  const compactNavigation = page.getByRole('navigation', { name: 'Section navigation' })
  const viewport = page.viewportSize()

  await expect(page.locator('.research-path')).toHaveCount(0)
  await expect(page.locator('.site-nav a')).toHaveCount(expectedSections.length)
  for (const [label, href] of expectedSections) {
    await expect(page.locator(`.site-nav a[href="${href}"]`)).toHaveText(label)
    await expect(page.locator(href)).toHaveCount(1)
  }

  if ((viewport?.width ?? 0) > 1040) {
    await expect(primaryNavigation).toBeVisible()
    await expect(sectionToggle).toBeHidden()
    const wordmarkBounds = await page.locator('.wordmark').boundingBox()
    const navigationBounds = await primaryNavigation.boundingBox()
    const actionBounds = await page.locator('.header-actions').boundingBox()
    expect((wordmarkBounds?.x ?? 0) + (wordmarkBounds?.width ?? 0)).toBeLessThan(navigationBounds?.x ?? Infinity)
    expect((navigationBounds?.x ?? 0) + (navigationBounds?.width ?? 0)).toBeLessThan(actionBounds?.x ?? Infinity)
  } else {
    await expect(primaryNavigation).toBeHidden()
    await expect(sectionToggle).toBeVisible()
    await expect(sectionToggle).toHaveAttribute('aria-expanded', 'false')

    await sectionToggle.click()
    await expect(sectionToggle).toHaveAttribute('aria-expanded', 'true')
    await expect(compactNavigation).toBeVisible()
    await expect(compactNavigation.getByRole('link')).toHaveCount(expectedSections.length)

    await page.keyboard.press('Escape')
    await expect(compactNavigation).toBeHidden()
    await expect(sectionToggle).toBeFocused()

    await sectionToggle.click()
    await page.locator('.hero-copy').click({ position: { x: 4, y: 4 } })
    await expect(compactNavigation).toBeHidden()

    await sectionToggle.click()
    await compactNavigation.getByRole('link', { name: 'Method', exact: true }).click()
    await expect(page).toHaveURL(/#method$/)
    await expect(compactNavigation).toBeHidden()
    await expect(sectionToggle).toHaveAttribute('aria-expanded', 'false')
    await expect(page.locator('#method-title')).toBeFocused()
    await sectionToggle.click()
    await expect(compactNavigation.getByRole('link', { name: 'Method', exact: true })).toHaveAttribute('aria-current', 'location')
  }

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow).toBeLessThanOrEqual(1)
})

test('keeps primary interactive evidence within a laptop viewport', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'wide-desktop' && testInfo.project.name !== 'desktop')
  await page.emulateMedia({ reducedMotion: 'reduce' })

  const targets = [
    { hash: '#motivation', selector: '.coordination-explorer' },
    { hash: '#evolution', selector: '.evolution-chart-stage' },
    { hash: '#evaluation', selector: '.paper-grid' },
    { hash: '#policy-evidence', selector: '.native-episode-player' },
  ]

  for (const target of targets) {
    await page.goto(`/${target.hash}`)
    const element = page.locator(target.selector)
    await expect(element).toBeVisible()
    const bounds = await element.boundingBox()
    const headerBounds = await page.locator('.site-header').boundingBox()
    const viewport = page.viewportSize()
    expect(bounds).not.toBeNull()
    expect(headerBounds).not.toBeNull()
    expect(bounds?.height ?? Infinity).toBeLessThanOrEqual(
      (viewport?.height ?? 0) - (headerBounds?.height ?? 0) + 2,
    )
    if (target.selector === '.evolution-chart-stage') {
      const plotHeight = await page.locator('.evolution-plot').evaluate((element) => element.getBoundingClientRect().height)
      expect(plotHeight).toBeLessThanOrEqual(382)
    }
    if (target.selector === '.native-episode-player') {
      expect(bounds?.height ?? Infinity).toBeLessThanOrEqual(690)
    }
  }
})

test('defers heavy below-the-fold evidence on initial load', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'desktop')
  const requested: string[] = []
  page.on('request', (request) => requested.push(new URL(request.url()).pathname))

  await page.goto('/')
  await page.waitForTimeout(500)

  expect(requested.some((path) => /\/data\/(?:evolution|results|episodes)\//.test(path))).toBe(false)
  expect(requested.some((path) => /EvolutionPlot-.*\.js$/.test(path))).toBe(false)
  expect(requested.some((path) => /\/assets\/results\/(?:videos\/|main-benchmark)/.test(path))).toBe(false)
})

test('replays synchronized native policy episodes', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/#policy-evidence')
  const player = page.locator('.native-episode-player')
  await expect(player).toBeVisible()
  await expect(player.locator('canvas')).toHaveCount(4)
  await expect(player.locator('header').getByText('LC-MAPF', { exact: true })).toBeVisible()
  await expect(player.locator('header').getByText('Evo-MAPF', { exact: true })).toBeVisible()
  await expect(player.locator('.episode-policy header a')).toHaveCount(0)
  await expect(player.getByText(/Hover to preview|Tap a map to zoom/).filter({ visible: true })).toBeVisible()
  await expect(player.getByText('Running', { exact: true })).toHaveCount(0)
  await expect(page.getByRole('dialog')).toHaveCount(0)

  const mapSelector = player.locator('.episode-selectors label').filter({ hasText: 'Map' }).locator('select')
  const agentSelector = player.locator('.episode-selectors label').filter({ hasText: 'Agents' }).locator('select')
  const seedSelector = player.locator('.episode-selectors label').filter({ hasText: 'Seed' }).locator('select')
  await expect(mapSelector).toHaveValue('dense_warehouse')
  await expect(agentSelector).toHaveValue('128')
  await expect(seedSelector).toHaveValue('dense-warehouse-128-s0')
  await expect(player.locator('.episode-identity')).toContainText('Dense Warehouse')
  await expect(player.locator('.episode-identity')).toContainText('128 agents')

  const episodeIndex = await page.evaluate(async () => fetch('/data/episodes/index.json').then((response) => response.json()))
  expect(episodeIndex.episodeCount).toBe(123)
  expect(episodeIndex.episodes.filter((episode: { role: string }) => episode.role === 'held-out-test')).toHaveLength(120)
  expect(episodeIndex.provenance).toMatchObject({
    evidenceScope: 'qualitative-reproducible-rollouts',
    paperEpisodeMetricParityRequired: false,
  })
  const expectedScales: Record<string, number[]> = {
    empty_room: [32, 64, 96, 128, 160, 192, 224],
    dense_room: [32, 64, 96, 128],
    sparse_warehouse: [32, 64, 96, 128],
    dense_warehouse: [32, 64, 96, 128],
    sparse_maze: [32, 64, 96, 128, 160, 192, 224],
    dense_maze: [32, 64, 96, 128, 160],
    ost003d: [64, 96, 128, 160, 192, 256, 384, 512],
    lak303d: [64, 96, 128, 160, 192, 384, 512],
    paris_1_256: [64, 96, 128, 160, 192, 384, 512],
    berlin_1_256: [64, 96, 128, 160, 192, 384, 512],
  }
  for (const [familyId, scales] of Object.entries(expectedScales)) {
    const episodes = episodeIndex.episodes.filter((episode: { familyId: string }) => episode.familyId === familyId)
    expect([...new Set(episodes.map((episode: { agentCount: number }) => episode.agentCount))]).toEqual(scales)
    for (const scale of scales) {
      expect(episodes
        .filter((episode: { agentCount: number }) => episode.agentCount === scale)
        .map((episode: { scenarioIndex: number }) => episode.scenarioIndex))
        .toEqual([0, 16])
    }
  }

  const nonblankCanvases = await player.locator('canvas').evaluateAll((canvases) => canvases.map((canvas) => {
    const context = (canvas as HTMLCanvasElement).getContext('2d')
    if (!context) return false
    const pixels = context.getImageData(0, 0, (canvas as HTMLCanvasElement).width, (canvas as HTMLCanvasElement).height).data
    for (let index = 3; index < pixels.length; index += 4) if (pixels[index] > 0) return true
    return false
  }))
  expect(nonblankCanvases.every(Boolean)).toBe(true)

  await mapSelector.selectOption('ost003d')
  await expect(player.locator('.episode-identity')).toContainText('ost003d')
  await expect(agentSelector).toHaveValue('512')
  await expect(player.locator('.episode-identity')).toContainText('512 agents')
  await expect(seedSelector).toHaveValue('ost003d-512-s0')
  expect(await seedSelector.locator('option').allTextContents()).toEqual(['0', '16'])
  await seedSelector.selectOption('ost003d-512-s16')
  await expect(seedSelector).toHaveValue('ost003d-512-s16')
  await agentSelector.selectOption('384')
  await expect(seedSelector).toHaveValue('ost003d-384-s0')
  await agentSelector.selectOption('512')
  await expect(seedSelector).toHaveValue('ost003d-512-s0')
  await seedSelector.selectOption('ost003d-512-s16')

  const timeline = player.getByLabel('Episode timestep')
  const maximum = Number(await timeline.getAttribute('max'))
  expect(maximum).toBeGreaterThan(10)
  await timeline.fill('10')
  await expect(timeline).toHaveAttribute('aria-valuetext', `Step 10 of ${maximum}`)
  await expect(player.locator('.episode-policy-base .episode-metrics dd').nth(2)).toHaveText('30')
  await expect(player.locator('.episode-policy-evolved .episode-metrics dd').nth(2)).toHaveText('11')

  const map = player.locator('.episode-canvas-wrap').first()
  const touch = await page.evaluate(() => !window.matchMedia('(any-hover: hover)').matches)
  if (touch) await map.tap()
  else await map.hover()
  await page.waitForTimeout(220)
  const transientCrops = await player.locator('.episode-canvas').evaluateAll((canvases) => canvases.map((canvas) => ({
    x: canvas.getAttribute('data-crop-x'),
    y: canvas.getAttribute('data-crop-y'),
    side: canvas.getAttribute('data-crop-side'),
  })))
  expect(transientCrops[0]).toEqual(transientCrops[1])
  expect(Number(transientCrops[0].side)).toBe(97)

  if (!touch) await map.click()
  await page.mouse.move(2, 2)
  const fullMapButtons = player.getByRole('button', { name: 'Show full map' })
  const zoomInButtons = player.getByRole('button', { name: 'Zoom both maps in' })
  const zoomOutButtons = player.getByRole('button', { name: 'Zoom both maps out' })
  await expect(fullMapButtons).toHaveCount(2)
  await expect(zoomInButtons).toHaveCount(2)
  await expect(zoomOutButtons).toHaveCount(2)
  await expect(zoomInButtons.first()).toBeEnabled()
  await expect(zoomOutButtons.first()).toBeDisabled()
  const lockedCrops = await player.locator('.episode-canvas').evaluateAll((canvases) => canvases.map((canvas) => ({
    x: canvas.getAttribute('data-crop-x'),
    y: canvas.getAttribute('data-crop-y'),
    side: canvas.getAttribute('data-crop-side'),
  })))
  expect(lockedCrops).toEqual(transientCrops)

  await zoomInButtons.first().focus()
  await page.keyboard.press('Enter')
  const zoomedCrops = await player.locator('.episode-canvas').evaluateAll((canvases) => canvases.map((canvas) => ({
    x: Number(canvas.getAttribute('data-crop-x')),
    y: Number(canvas.getAttribute('data-crop-y')),
    side: Number(canvas.getAttribute('data-crop-side')),
  })))
  expect(zoomedCrops[0]).toEqual(zoomedCrops[1])
  expect(zoomedCrops[0].side).toBe(Math.round(Number(lockedCrops[0].side) / 1.5))
  expect(Math.abs(
    zoomedCrops[0].x + zoomedCrops[0].side / 2
    - (Number(lockedCrops[0].x) + Number(lockedCrops[0].side) / 2),
  )).toBeLessThanOrEqual(1)
  expect(Math.abs(
    zoomedCrops[0].y + zoomedCrops[0].side / 2
    - (Number(lockedCrops[0].y) + Number(lockedCrops[0].side) / 2),
  )).toBeLessThanOrEqual(1)
  await expect(zoomOutButtons.first()).toBeEnabled()
  await zoomOutButtons.first().click()
  await expect(player.locator('.episode-canvas').first()).toHaveAttribute('data-crop-side', lockedCrops[0].side ?? '')
  await expect(zoomOutButtons.first()).toBeDisabled()

  const mapBounds = await map.boundingBox()
  expect(mapBounds).not.toBeNull()
  const panStartX = (mapBounds?.x ?? 0) + (mapBounds?.width ?? 0) * 0.55
  const panStartY = (mapBounds?.y ?? 0) + (mapBounds?.height ?? 0) * 0.5
  await page.mouse.move(panStartX, panStartY)
  await page.mouse.down()
  await page.mouse.move(panStartX + 44, panStartY + 24, { steps: 6 })
  await expect(player.locator('.episode-canvas-wrap.is-panning')).toHaveCount(2)
  await expect(player.locator('.episode-selection-status')).toHaveCount(0)
  await expect(player.getByText(/Drag to move ·/).filter({ visible: true })).toBeVisible()
  await page.mouse.up()
  const pannedCrops = await player.locator('.episode-canvas').evaluateAll((canvases) => canvases.map((canvas) => ({
    x: canvas.getAttribute('data-crop-x'),
    y: canvas.getAttribute('data-crop-y'),
    side: canvas.getAttribute('data-crop-side'),
  })))
  expect(pannedCrops[0]).toEqual(pannedCrops[1])
  expect(pannedCrops[0].side).toBe(lockedCrops[0].side)
  expect([pannedCrops[0].x, pannedCrops[0].y]).not.toEqual([lockedCrops[0].x, lockedCrops[0].y])

  await map.dblclick()
  await expect(fullMapButtons).toHaveCount(0)
  await expect(player.locator('.episode-canvas').first()).not.toHaveAttribute('data-crop-side', /.+/)

  await map.click()
  await expect(fullMapButtons).toHaveCount(2)
  await fullMapButtons.first().click()
  await expect(fullMapButtons).toHaveCount(0)
  await expect(player.locator('.episode-canvas').first()).not.toHaveAttribute('data-crop-side', /.+/)

  await map.click()
  await expect(fullMapButtons).toHaveCount(2)
  await seedSelector.selectOption('ost003d-512-s0')
  await expect(fullMapButtons).toHaveCount(0)
  await expect(player.locator('.episode-canvas').first()).not.toHaveAttribute('data-crop-side', /.+/)

  await player.getByLabel('Playback speed').selectOption('4')
  await expect(player.getByLabel('Playback speed')).toHaveValue('4')
  await player.getByRole('button', { name: 'Reset episode' }).click()
  await expect(timeline).toHaveValue('0')

  await mapSelector.selectOption('berlin_1_256')
  await expect(agentSelector).toHaveValue('512')
  await expect(seedSelector).toHaveValue('berlin-1-256-512-s0')
  await seedSelector.selectOption('berlin-1-256-512-s16')
  await expect(player.locator('.episode-identity')).toContainText('Berlin')
  await expect(player.locator('.episode-identity')).toContainText('512 agents')
  await expect(seedSelector).toHaveValue('berlin-1-256-512-s16')
  await expect(player.locator('canvas')).toHaveCount(4)

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow).toBeLessThanOrEqual(1)
})

test('selects the largest scale and seed zero for every episode family', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'desktop')
  await page.goto('/?episode=berlin-1-256-512-s16#policy-evidence')

  const player = page.locator('.native-episode-player')
  const mapSelector = player.locator('.episode-selectors label').filter({ hasText: 'Map' }).locator('select')
  const agentSelector = player.locator('.episode-selectors label').filter({ hasText: 'Agents' }).locator('select')
  const seedSelector = player.locator('.episode-selectors label').filter({ hasText: 'Seed' }).locator('select')
  await expect(seedSelector).toHaveValue('berlin-1-256-512-s16')

  const episodeIndex = await page.evaluate(async () => fetch('/data/episodes/index.json').then((response) => response.json()))
  const familyIds = [...new Set(episodeIndex.episodes.map((episode: { familyId: string }) => episode.familyId))] as string[]
  for (const familyId of familyIds) {
    const familyItems = episodeIndex.episodes.filter((episode: { familyId: string }) => episode.familyId === familyId)
    const largestAgentCount = Math.max(...familyItems.map((episode: { agentCount: number }) => episode.agentCount))
    const largestItems = familyItems.filter((episode: { agentCount: number }) => episode.agentCount === largestAgentCount)
    const expected = largestItems.find((episode: { scenarioIndex: number | null }) => episode.scenarioIndex === 0)
      ?? largestItems[0]

    await mapSelector.selectOption(familyId)
    await expect(agentSelector).toHaveValue(String(largestAgentCount))
    await expect(seedSelector).toHaveValue(expected.id)
  }
})

test('uses dragging to move only the synchronized 2x lens while playback continues', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'desktop')
  await page.goto('/?episode=ost003d-512-s0#policy-evidence')
  const player = page.locator('.native-episode-player')
  await player.scrollIntoViewIfNeeded()
  const map = player.locator('.episode-canvas-wrap').first()
  const bounds = await map.boundingBox()
  expect(bounds).not.toBeNull()
  const timeline = player.getByLabel('Episode timestep')
  await player.getByRole('button', { name: 'Play episode' }).click()
  await expect.poll(async () => Number(await timeline.inputValue())).toBeGreaterThan(0)
  const beforeDrag = Number(await timeline.inputValue())

  await page.mouse.move((bounds?.x ?? 0) + 90, (bounds?.y ?? 0) + 100)
  await page.waitForTimeout(220)
  const previewCrops = await player.locator('.episode-canvas').evaluateAll((canvases) => canvases.map((canvas) => ({
    x: canvas.getAttribute('data-crop-x'),
    y: canvas.getAttribute('data-crop-y'),
    side: canvas.getAttribute('data-crop-side'),
  })))
  expect(previewCrops[0]).toEqual(previewCrops[1])
  expect(Number(previewCrops[0].side)).toBeGreaterThan(0)

  await page.mouse.down()
  await page.mouse.move((bounds?.x ?? 0) + 250, (bounds?.y ?? 0) + 165, { steps: 8 })
  await expect(player.locator('.episode-selection-status')).toHaveCount(0)
  await expect(player.getByText(/Drag to move ·/).filter({ visible: true })).toBeVisible()
  await page.screenshot({
    path: testInfo.outputPath('lens-pan.png'),
    animations: 'disabled',
  })
  await page.mouse.up()

  const crops = await player.locator('.episode-canvas').evaluateAll((canvases) => canvases.map((canvas) => ({
    x: canvas.getAttribute('data-crop-x'),
    y: canvas.getAttribute('data-crop-y'),
    side: canvas.getAttribute('data-crop-side'),
  })))
  expect(crops[0]).toEqual(crops[1])
  expect(crops[0].side).toBe(previewCrops[0].side)
  expect([crops[0].x, crops[0].y]).not.toEqual([previewCrops[0].x, previewCrops[0].y])
  const fullMapButtons = player.getByRole('button', { name: 'Show full map' })
  await expect(fullMapButtons).toHaveCount(2)
  const zoomIn = player.getByRole('button', { name: 'Zoom both maps in' }).first()
  await zoomIn.dblclick()
  await expect(fullMapButtons).toHaveCount(2)
  const doubleZoomCrops = await player.locator('.episode-canvas').evaluateAll((canvases) => canvases.map((canvas) => ({
    x: canvas.getAttribute('data-crop-x'),
    y: canvas.getAttribute('data-crop-y'),
    side: canvas.getAttribute('data-crop-side'),
  })))
  expect(doubleZoomCrops[0]).toEqual(doubleZoomCrops[1])
  expect(Number(doubleZoomCrops[0].side)).toBeLessThan(Number(crops[0].side))
  for (let step = 0; step < 8 && await zoomIn.isEnabled(); step += 1) await zoomIn.click()
  await expect(zoomIn).toBeDisabled()
  const zoomOut = player.getByRole('button', { name: 'Zoom both maps out' }).first()
  await expect(zoomOut).toBeEnabled()
  const sideBeforeZoomOut = Number(await player.locator('.episode-canvas').first().getAttribute('data-crop-side'))
  await zoomOut.dblclick()
  await expect(fullMapButtons).toHaveCount(2)
  const sideAfterZoomOut = Number(await player.locator('.episode-canvas').first().getAttribute('data-crop-side'))
  expect(sideAfterZoomOut).toBeGreaterThan(sideBeforeZoomOut)
  await expect.poll(async () => Number(await timeline.inputValue())).toBeGreaterThan(beforeDrag)
})

test('locks and resets the synchronized 2x lens on touch', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'mobile')
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/#policy-evidence')
  const player = page.locator('.native-episode-player')
  await player.scrollIntoViewIfNeeded()
  const map = player.locator('.episode-canvas-wrap').first()
  const bounds = await map.boundingBox()
  expect(bounds).not.toBeNull()

  await page.touchscreen.tap(
    (bounds?.x ?? 0) + (bounds?.width ?? 0) * 0.62,
    (bounds?.y ?? 0) + (bounds?.height ?? 0) * 0.42,
  )
  const fullMapButtons = player.getByRole('button', { name: 'Show full map' })
  await expect(fullMapButtons).toHaveCount(2)
  const mobileControlBounds = await player.getByRole('button', { name: 'Zoom both maps in' }).first().boundingBox()
  expect(mobileControlBounds?.width ?? 0).toBeGreaterThanOrEqual(44)
  expect(mobileControlBounds?.height ?? 0).toBeGreaterThanOrEqual(44)
  const cropSides = await player.locator('.episode-canvas').evaluateAll((canvases) =>
    canvases.map((canvas) => canvas.getAttribute('data-crop-side')),
  )
  expect(cropSides[0]).toBe(cropSides[1])

  await fullMapButtons.first().click()
  await expect(fullMapButtons).toHaveCount(0)
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow).toBeLessThanOrEqual(1)
})

test('opens the featured replay paused and restores selections through history', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'desktop' && testInfo.project.name !== 'mobile')
  await page.goto('/')
  await page.getByRole('link', { name: 'Compare policies' }).click()
  await expect(page).toHaveURL(/episode=dense-warehouse-128-s0#policy-evidence$/)

  const player = page.locator('.native-episode-player')
  const timeline = player.getByLabel('Episode timestep')
  await expect(timeline).toHaveValue('0')
  await expect(player.getByRole('button', { name: 'Play episode' })).toBeEnabled()
  await player.getByRole('button', { name: 'Play episode' }).click()
  await expect.poll(async () => Number(await timeline.inputValue())).toBeGreaterThan(0)
  await player.getByRole('button', { name: 'Pause episode' }).click()

  await player.getByLabel('Seed', { exact: true }).selectOption('dense-warehouse-128-s16')
  await expect(timeline).toHaveValue('0')
  await page.goBack()
  await expect(player.getByLabel('Seed', { exact: true })).toHaveValue('dense-warehouse-128-s0')
  await page.goForward()
  await expect(player.getByLabel('Seed', { exact: true })).toHaveValue('dense-warehouse-128-s16')
  await expect(timeline).toHaveValue('0')

  await page.getByRole('link', { name: 'Compare policies' }).click()
  await expect(player.getByLabel('Seed', { exact: true })).toHaveValue('dense-warehouse-128-s0')
  await expect(timeline).toHaveValue('0')
})

test('explores accepted and other evolution programs by keyboard and deep link', async ({ page }, testInfo) => {
  await page.goto('/#evolution')
  const trajectory = page.getByRole('region', { name: 'Evolution trajectory chart' })
  const chart = trajectory.locator('.evolution-plot')
  const updates = page.getByRole('group', { name: 'Accepted checkpoint updates' })
  const picker = page.getByLabel('Select a program')
  await expect(chart).toBeVisible()
  await expect.poll(() => chart.locator('.scatterlayer .point').count()).toBeGreaterThan(70)
  await expect(updates.getByRole('button')).toHaveCount(3)

  const first = updates.getByRole('button').first()
  await first.focus()
  await first.press('Enter')
  await expect(page).toHaveURL(/program=3#evolution$/)
  await expect(picker).toHaveValue('3')

  await picker.selectOption('81')
  const detail = page.locator('.program-detail.is-pinned')
  await expect(page).toHaveURL(/program=81#evolution$/)
  await expect(detail.getByText('Program #81', { exact: true })).toBeVisible()
  await expect(detail.locator('.program-maps img')).toHaveCount(2)

  await page.goBack()
  await expect(picker).toHaveValue('3')
  await page.goForward()
  await expect(picker).toHaveValue('81')
  await page.reload()
  await expect(detail.getByText('Program #81', { exact: true })).toBeVisible()
  await detail.getByRole('tab', { name: 'Source & Memory' }).click()
  await expect(detail.getByText('Complete generator source')).toBeVisible()
  await detail.getByText('Complete generator source').click()
  await expect(detail.locator('.highlighted-code.language-python')).toBeVisible()
  await detail.getByRole('button', { name: 'Close program details' }).click()
  await expect(picker).toBeFocused()
  await expect(detail).toHaveCount(0)

  const rooms = page.getByRole('button', { name: 'Rooms', exact: true })
  await rooms.click()
  await expect(rooms).toHaveAttribute('aria-pressed', 'true')
  await rooms.click()
  await expect(rooms).toHaveAttribute('aria-pressed', 'false')
  await chart.screenshot({ path: testInfo.outputPath('evolution-explorer.png') })
})

test('explains two recorded coordination stories with manual controls', async ({ page }, testInfo) => {
  await page.goto('/#motivation')

  const rotationTab = page.getByRole('tab', { name: /Rotate together/ })
  const corridorTab = page.getByRole('tab', { name: /Reorder through bottlenecks/ })
  await expect(rotationTab).toHaveAttribute('aria-selected', 'true')

  const animation = page.locator('.coordination-animation')
  await expect(animation).toHaveCount(0)
  await page.getByRole('button', { name: 'Play animation' }).click()
  await expect(animation).toHaveAttribute('data', /interactions\/v4\/animated\/compact-rotation\.svg/)
  const rotationSource = await animation.getAttribute('data')
  const rotationSvg = await page.evaluate(async (src) => fetch(src).then((response) => response.text()), rotationSource)
  expect(rotationSvg).toContain('<animate')
  expect(rotationSvg).toContain('class="expert-action"')
  expect((rotationSvg.match(/class="expert-(?:action|wait)"/g) ?? []).length).toBe(28)
  expect(rotationSvg).not.toContain('Shared maneuver space')
  await page.locator('.coordination-explorer').screenshot({
    path: testInfo.outputPath('rotation-story.png'),
  })

  await page.getByRole('button', { name: 'Pause animation' }).click()
  await expect(page.getByRole('button', { name: 'Play animation' })).toBeVisible()
  await page.getByRole('button', { name: 'Restart story' }).click()
  await expect(page.getByRole('button', { name: 'Pause animation' })).toBeVisible()

  await corridorTab.click()
  await expect(corridorTab).toHaveAttribute('aria-selected', 'true')
  await expect(animation).toHaveCount(0)
  await page.getByRole('button', { name: 'Play animation' }).click()
  await expect(page.getByText(/single-lane passage prevents overtaking/)).toBeVisible()
  await expect(page.locator('.coordination-copy').getByText(/open areas for coordinated waits/)).toBeVisible()
  await expect(animation).toHaveAttribute('data', /interactions\/v4\/animated\/corridor-reorder\.svg/)
  const corridorSource = await animation.getAttribute('data')
  const corridorSvg = await page.evaluate(async (src) => fetch(src).then((response) => response.text()), corridorSource)
  expect(corridorSvg).toContain('<animate')
  expect(corridorSvg).toContain('dur="7.00s"')
  expect(corridorSvg).toContain('class="focus-label animated-agent"')
  expect((corridorSvg.match(/class="focus-label animated-agent"/g) ?? []).length).toBe(14)
  expect((corridorSvg.match(/class="expert-(?:action|wait)"/g) ?? []).length).toBe(238)
  expect(corridorSvg).not.toContain('Room to reorder')
  expect(corridorSvg).not.toContain('No overtaking')
  const corridorHighlights = await page.evaluate((svg) => {
    const document = new DOMParser().parseFromString(svg, 'image/svg+xml')
    return [...document.querySelectorAll('rect')]
      .filter((rect) => rect.getAttribute('stroke') === '#00A6B8')
      .map((rect) => Number(rect.getAttribute('height')))
  }, corridorSvg)
  expect(corridorHighlights).toHaveLength(3)
  expect(corridorHighlights[0]).toBeGreaterThan(120)
  await expect(page.getByText('Order through the shared passage')).toBeVisible()
  await expect(page.locator('.order-token')).toHaveCount(28)
  await expect(page.locator('.story-steps')).toHaveCount(0)
  await expect(page.locator('.map-key > span')).toHaveCount(5)
  await expect(page.getByText('Joint maneuver space', { exact: true })).toBeVisible()
  await expect(page.getByText('Single-file passage', { exact: true })).toBeVisible()

  const tabNumbers = page.locator('.coordination-tabs button > span')
  const tabNumberTops = await tabNumbers.evaluateAll((numbers) =>
    numbers.map((number) => Math.round(number.getBoundingClientRect().top)),
  )
  expect(Math.max(...tabNumberTops) - Math.min(...tabNumberTops)).toBeLessThanOrEqual(1)

  const visualBounds = await page.locator('.coordination-visual').boundingBox()
  const controlsBounds = await page.locator('.story-controls').boundingBox()
  expect(visualBounds).not.toBeNull()
  expect(controlsBounds).not.toBeNull()
  const controlsBottom = (controlsBounds?.y ?? 0) + (controlsBounds?.height ?? 0)
  const visualBottom = (visualBounds?.y ?? 0) + (visualBounds?.height ?? 0)
  expect(controlsBottom).toBeLessThanOrEqual(visualBottom + 8)

  const firstOrderRow = page.locator('.order-guide-row').first().locator('.order-token')
  const tokenRows = await firstOrderRow.evaluateAll((tokens) =>
    [...new Set(tokens.map((token) => Math.round(token.getBoundingClientRect().top)))],
  )
  if (testInfo.project.name === 'wide-desktop' || testInfo.project.name === 'desktop') {
    expect(tokenRows).toHaveLength(1)
  } else {
    expect(tokenRows).toHaveLength(2)
  }
  await page.locator('.coordination-explorer').screenshot({
    path: testInfo.outputPath('corridor-story.png'),
  })

  await corridorTab.press('ArrowLeft')
  await expect(rotationTab).toHaveAttribute('aria-selected', 'true')
})

test('explores exact final results across overview and focused views', async ({ page }, testInfo) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/#evaluation')

  const bundle = await page.evaluate(async () => fetch('/data/results/main-benchmark.json').then((response) => response.json()))
  expect(bundle.families.map((family: { id: string }) => family.id)).toEqual([
    'empty_room',
    'dense_room',
    'ost003d',
    'dense_warehouse',
    'sparse_maze',
    'dense_maze',
  ])
  expect(bundle.methods.map((method: { label: string }) => method.label)).toEqual([
    'LaCAM3',
    'MAGAT+',
    'HMAGAT',
    'MAPF-GPT-DDG',
    'LC-MAPF',
    'Evo-MAPF',
  ])
  expect(bundle.protocol).toMatchObject({ familyCount: 6, settingCount: 35, scenariosPerSetting: 32 })
  expect(bundle.protocol.relativeSocMinimumJointSuccesses).toBe(1)
  expect(Object.fromEntries(bundle.families.map((family: { id: string; relativeSocDomain: [number, number] }) => (
    [family.id, family.relativeSocDomain]
  )))).toEqual({
    empty_room: [0.9, 18],
    dense_room: [0.9, 11],
    dense_warehouse: [0.9, 12],
    sparse_maze: [0.9, 13],
    dense_maze: [0.9, 14],
    ost003d: [0.99, 2],
  })
  expect(bundle.families.every((family: { mapPreview: { src: string } }) => family.mapPreview.src.endsWith('.svg'))).toBe(true)
  const denseRoom = bundle.families.find((family: { id: string }) => family.id === 'dense_room')
  expect(denseRoom.mapPreview).toMatchObject({ width: 23, height: 23, obstacleCount: 203 })
  const denseRoomMagat = denseRoom.series.find(
    (series: { methodId: string }) => series.methodId === 'magat_unshielded',
  )
  expect(denseRoomMagat.points.map((point: { success: { value: number } }) => point.success.value)).toEqual([
    1,
    1,
    0.84375,
    0.28125,
  ])
  const denseRoomEvo = denseRoom.series.find((series: { methodId: string }) => series.methodId === 'evolved2')
  expect(denseRoomEvo.points.map((point: { success: { value: number } }) => point.success.value)).toEqual([
    1,
    1,
    1,
    1,
  ])
  expect(
    denseRoomEvo.points.map((point: { relativeSoc: { value: number } }) => point.relativeSoc.value.toFixed(3)),
  ).toEqual(['1.315', '1.708', '2.117', '2.551'])
  expect(
    denseRoomEvo.points.map((point: { collisions: { value: number } }) => point.collisions.value),
  ).toEqual([18.28125, 188.125, 940.03125, 4530.84375])
  for (const family of bundle.families) {
    const lacam = family.series.find((series: { methodId: string }) => series.methodId === 'lacam3_30s_seed0')
    expect(lacam.points.every((point: { collisions: unknown }) => point.collisions === null)).toBe(true)
    expect(family.series
      .filter((series: { methodId: string }) => series.methodId !== 'lacam3_30s_seed0')
      .every((series: { points: Array<{ collisions: unknown }> }) => series.points.every((point) => point.collisions !== null)))
      .toBe(true)
  }

  const results = page.locator('.results-explorer')
  await results.scrollIntoViewIfNeeded()
  await expect(results).toBeVisible()
  await expect(page.getByRole('heading', { name: 'How well does the policy generalize?' })).toBeVisible()
  await expect(page.getByText(/^Every method is evaluated/)).toHaveCount(0)
  await expect(page.getByText(/Relative SoC is displayed whenever/)).toHaveCount(0)
  const viewport = page.viewportSize()

  if ((viewport?.width ?? 0) > 760) {
    const fullFamilies = page.locator('.paper-family')
    await expect(fullFamilies).toHaveCount(bundle.families.length)
    await expect(fullFamilies.locator('.result-chart')).toHaveCount(bundle.families.length * 3)
    await expect(page.locator('.focused-map-preview')).toHaveCount(0)
    await expect(page.locator('.results-legend a')).toHaveCount(0)

    const magatLegend = page.getByRole('button', { name: /MAGAT\+/ }).first()
    await magatLegend.click()
    await expect(magatLegend).toHaveAttribute('aria-pressed', 'true')
    const denseRoomSuccess = fullFamilies.filter({ hasText: 'Dense Room' }).locator('.result-chart-wrap').first()
    await denseRoomSuccess.scrollIntoViewIfNeeded()
    const magat64 = denseRoomSuccess.getByRole('button', { name: 'MAGAT+, 64 agents, 100%' })
    const magat64Bounds = await magat64.boundingBox()
    expect(magat64Bounds).not.toBeNull()
    await page.mouse.move(
      (magat64Bounds?.x ?? 0) + (magat64Bounds?.width ?? 0) / 2,
      (magat64Bounds?.y ?? 0) + (magat64Bounds?.height ?? 0) / 2,
    )
    await expect(denseRoomSuccess.locator('.result-tooltip strong')).toHaveText('MAGAT+ · 64 agents')
    await magatLegend.click()
    await expect(magatLegend).toHaveAttribute('aria-pressed', 'false')

    await fullFamilies.filter({ hasText: 'Dense Room' }).locator('.paper-map').click()
    await expect(page.locator('.focused-results')).toBeVisible()
    await expect(page.locator('.focused-results .result-chart')).toHaveCount(3)
    await expect(page.locator('.focused-results .result-x-label')).toHaveCount(3)
    await expect(page.getByRole('heading', { name: 'Dense Room', exact: true })).toBeVisible()
    await expect(page.locator('.focused-map-preview img')).toHaveAttribute('src', /dense_room\.svg/)
    const mapBounds = await page.locator('.focused-map-preview').boundingBox()
    expect(mapBounds?.width ?? 0).toBeGreaterThan(35)
    expect(mapBounds?.width ?? Infinity).toBeLessThanOrEqual(84)
    const focusedCaptionSizes = await page.locator('.focused-metric figcaption').evaluateAll((captions) =>
      captions.map((caption) => Number.parseFloat(getComputedStyle(caption).fontSize)),
    )
    expect(focusedCaptionSizes.every((fontSize) => fontSize >= 13)).toBe(true)
    await expect(page.getByRole('img', { name: 'Dense Room test map showing obstacles only' })).toBeVisible()
    await expect(page.getByText('Focused test family', { exact: true })).toHaveCount(0)
    await expect(page.getByText(/test graph/)).toHaveCount(0)

    const lacamLegend = page.getByRole('button', { name: 'LaCAM3', exact: true })
    const evoLegend = page.getByRole('button', { name: 'Evo-MAPF', exact: true })
    const focusedSuccess = page.locator('.focused-metric-success')
    await lacamLegend.click()
    const lacam64 = focusedSuccess.getByRole('button', { name: 'LaCAM3, 64 agents, 100%' })
    const lacam64Bounds = await lacam64.boundingBox()
    expect(lacam64Bounds).not.toBeNull()
    await page.mouse.move(
      (lacam64Bounds?.x ?? 0) + (lacam64Bounds?.width ?? 0) / 2,
      (lacam64Bounds?.y ?? 0) + (lacam64Bounds?.height ?? 0) / 2,
    )
    await expect(focusedSuccess.locator('.result-tooltip strong')).toHaveText('LaCAM3 · 64 agents')

    await evoLegend.click()
    const evo64 = focusedSuccess.getByRole('button', { name: 'Evo-MAPF, 64 agents, 100%' })
    const evo64Bounds = await evo64.boundingBox()
    expect(evo64Bounds).not.toBeNull()
    await page.mouse.move(
      (evo64Bounds?.x ?? 0) + (evo64Bounds?.width ?? 0) / 2,
      (evo64Bounds?.y ?? 0) + (evo64Bounds?.height ?? 0) / 2,
    )
    await expect(focusedSuccess.locator('.result-tooltip strong')).toHaveText('Evo-MAPF · 64 agents')
    await evoLegend.click()

    await page.getByRole('combobox', { name: 'Map family' }).selectOption('')
    await expect(page.locator('.paper-grid')).toBeVisible()
  } else {
    await page.getByRole('button', { name: 'Dense Room', exact: true }).click()
    await expect(page.getByRole('combobox', { name: 'Map family' }).locator('option')).toHaveCount(7)
    await expect(page.locator('.focused-results .result-chart')).toHaveCount(3)
    await expect(page.locator('.focused-results .result-x-label')).toHaveCount(3)
    await expect(page.locator('.focused-map-preview img')).toBeVisible()
    await expect(page.getByRole('img', { name: 'Dense Room test map showing obstacles only' })).toBeVisible()
    await expect(page.getByText('Focused test family', { exact: true })).toHaveCount(0)
    await expect(page.getByText(/test graph/)).toHaveCount(0)
    await expect(page.getByRole('combobox', { name: 'Map family' })).toHaveValue('dense_room')
    await expect(page.getByRole('heading', { name: 'Dense Room', exact: true })).toBeVisible()
  }

  const evoLegend = page.getByRole('button', { name: 'Evo-MAPF', exact: true })
  const magatLegend = page.getByRole('button', { name: 'MAGAT+', exact: true })
  await evoLegend.click()
  await expect(evoLegend).toHaveAttribute('aria-pressed', 'true')
  await page.mouse.move(0, 0)
  await expect(evoLegend).toHaveAttribute('aria-pressed', 'true')
  const magatLegendBounds = await magatLegend.boundingBox()
  expect(magatLegendBounds).not.toBeNull()
  await page.mouse.move(
    (magatLegendBounds?.x ?? 0) + (magatLegendBounds?.width ?? 0) / 2,
    (magatLegendBounds?.y ?? 0) + (magatLegendBounds?.height ?? 0) / 2,
  )
  await expect(evoLegend).toHaveClass(/is-active/)
  await expect(magatLegend).not.toHaveClass(/is-active/)
  await evoLegend.click()
  await expect(evoLegend).toHaveAttribute('aria-pressed', 'false')
  const point = (viewport?.width ?? 0) > 760
    ? page.locator('.paper-family .result-point[role="button"]').first()
    : page.locator('.focused-results .result-point[role="button"]').first()
  await point.focus()
  await expect(page.locator('.result-tooltip')).toBeVisible()
  await expect(point).toHaveAccessibleName(/agents/)
  await expect(page.getByRole('button', { name: /View the recorded policy comparison/ })).toHaveCount(0)
  const expectedBandReveals = (viewport?.width ?? 0) > 760
    ? bundle.families.length * 3
    : 3
  await expect(page.locator('.result-band-reveal')).toHaveCount(expectedBandReveals)

  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  await page.locator('.results-explorer').screenshot({
    path: testInfo.outputPath('interactive-results.png'),
    animations: 'disabled',
  })
})

test('opens the main benchmark and shows exact values', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('link', { name: 'Explore results' }).click()
  const results = page.locator('#evaluation')
  await expect(page).toHaveURL(/#evaluation$/)
  await results.getByRole('button', { name: 'Dense Warehouse', exact: true }).click()
  await expect(results.getByRole('heading', { name: 'Dense Warehouse', exact: true })).toBeVisible()
  await expect(results.locator('.benchmark-context')).toContainText('14 improvements and 21 ties')
  await expect(results.locator('.benchmark-context')).toContainText('1,120 held-out scenarios per method')
  const families = results.getByRole('combobox', { name: 'Map family' })
  await expect(families.locator('option')).toHaveCount(7)
  await results.getByText('Exact values', { exact: false }).first().click()
  const points = results.getByRole('table')
  await expect(points.getByText(/13\/32/).first()).toBeVisible()
  await expect(points.getByText(/31\/32/).first()).toBeVisible()
  await expect(results.locator('.result-chart.is-animated')).toHaveCount(0)
})

test('opens legacy appendix links at the main results', async ({ page }) => {
  await page.goto('/?ref=legacy#appendix')
  await expect(page).toHaveURL(/ref=legacy#evaluation$/)
  await expect(page.locator('.paper-grid')).toBeVisible()
  await expect(page.locator('#appendix, #discussion')).toHaveCount(0)
})

test('shows one focused panel and three compact plots across repeated map selections', async ({ page }) => {
  const warnings: string[] = []
  page.on('console', (message) => {
    if (/same key|unique.*key/i.test(message.text())) warnings.push(message.text())
  })
  const viewport = page.viewportSize()!
  const results = page.locator('#evaluation')
  const controls = results.getByRole('combobox', { name: 'Map family' })
  const focused = results.locator('.focused-results')

  await page.goto('/#evaluation')
  await results.getByRole('button', { name: 'Dense Warehouse', exact: true }).click()
  for (const family of ['Dense Warehouse', 'Empty Room', 'Dense Warehouse', 'Empty Room']) {
    await controls.selectOption({ label: family })
    await expect(focused).toHaveCount(1)
    await expect(focused.getByRole('heading')).toHaveText(family)
    await expect(focused.locator('svg.result-chart')).toHaveCount(3)
    await expect(focused.locator('details.exact-results')).toHaveCount(1)
    await expect(results.locator('.paper-grid')).toHaveCount(0)
  }

  await focused.getByText('Exact values', { exact: false }).first().click()
  const table = focused.locator('details.exact-results')
  await expect(table).toHaveAttribute('open', '')
  await controls.focus()
  const scrollY = await page.evaluate(() => window.scrollY)
  await controls.selectOption('empty_room')
  await controls.selectOption('empty_room')
  await expect(controls).toBeFocused()
  await expect(table).toHaveAttribute('open', '')
  expect(await page.evaluate(() => window.scrollY)).toBe(scrollY)
  await expect(focused.locator('svg.result-chart')).toHaveCount(3)

  const geometry = await focused.locator('.focused-metric').evaluateAll((metrics) => metrics.map(metric => {
    const bounds = metric.getBoundingClientRect()
    const chart = metric.querySelector('svg.result-chart')!.getBoundingClientRect()
    return { left: bounds.left, top: bounds.top, chartHeight: chart.height }
  }))
  expect(geometry.every(({ chartHeight }) => chartHeight >= 158 && chartHeight <= 201)).toBe(true)
  const rows = new Set(geometry.map(({ top }) => Math.round(top)))
  expect(rows.size).toBe(viewport.width >= 1024 ? 1 : viewport.width > 760 ? 2 : 3)

  await controls.selectOption('')
  const grid = results.locator('.paper-grid')
  await expect(grid).toBeVisible()
  await expect(focused).toHaveCount(0)
  await grid.getByRole('button', { name: 'Empty Room', exact: true }).click()
  await expect(focused.getByRole('heading')).toHaveText('Empty Room')
  await expect(focused.locator('svg.result-chart')).toHaveCount(3)
  await expect(focused.locator('details.exact-results')).toHaveCount(1)
  expect(warnings).toEqual([])
})

for (const viewport of [{ width: 1126, height: 758 }, { width: 1366, height: 768 }]) {
  test(`fits the active evolution workspace at ${viewport.width} × ${viewport.height}`, async ({ page }, testInfo) => {
    test.skip(testInfo.project.name !== 'desktop')
    await page.setViewportSize(viewport)
    await page.goto('/?program=39#evolution')
    const chart = page.locator('.evolution-chart-stage')
    const inspector = page.locator('.program-detail.is-pinned')
    await expect(page.locator('.evolution-plot .scatterlayer')).toBeVisible()
    await expect(inspector.getByText('Program #39', { exact: true })).toBeVisible()
    await expect.poll(async () => {
      const [plot, program, header] = await Promise.all([
        chart.boundingBox(), inspector.boundingBox(), page.locator('.site-header').boundingBox(),
      ])
      return plot && program && header &&
        plot.y >= header.y + header.height - 1 &&
        Math.abs(program.y - plot.y) <= 2 &&
        program.x >= plot.x + plot.width &&
        program.width >= 299 && program.width <= 361 &&
        plot.y + plot.height <= viewport.height &&
        program.y + program.height <= viewport.height &&
        Math.abs(plot.height - program.height) <= 2
    }).toBe(true)
    const source = inspector.getByRole('tab', { name: 'Source & Memory' })
    await source.click()
    const scrollable = inspector.getByRole('tabpanel')
    await scrollable.getByText('Complete generator source').click()
    await expect.poll(() => scrollable.evaluate((el) => el.scrollHeight - el.clientHeight)).toBeGreaterThan(0)
    await expect(source).toBeInViewport()
    await expect(inspector.getByText('Program #39', { exact: true })).toBeInViewport()
  })
}

test('switches evolution views by touch while preserving the linked program', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'mobile')
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/?program=39#evolution')
  const views = page.getByRole('group', { name: 'Evolution view' })
  const trajectory = views.getByRole('button', { name: 'Trajectory', exact: true })
  const program = views.getByRole('button', { name: 'Program', exact: true })
  const chart = page.getByRole('region', { name: 'Evolution trajectory chart' })
  const inspector = page.locator('.program-detail.is-pinned')

  await expect(program).toHaveAttribute('aria-pressed', 'true')
  await expect(inspector.getByText('Program #39', { exact: true })).toBeVisible()
  await expect(chart).toBeHidden()
  await trajectory.tap()
  await expect(trajectory).toHaveAttribute('aria-pressed', 'true')
  await expect(chart.locator('.evolution-plot .scatterlayer')).toBeVisible()
  await expect(inspector).toBeHidden()
  await expect(page.getByLabel('Select a program')).toHaveValue('39')
  await expect(page).toHaveURL(/program=39#evolution$/)
  expect(await chart.evaluate((element) => element.scrollWidth - element.clientWidth)).toBeLessThanOrEqual(1)
  await program.tap()
  await expect(inspector.getByText('Program #39', { exact: true })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1)
})

test('renders a transparent overview and preserves a deliberate pause', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  const downloads: string[] = []
  page.on('request', request => {
    if (request.url().includes('evo-mapf-v17.mp4')) downloads.push(request.url())
  })
  await page.goto('/')
  const hero = page.locator('.research-hero-evidence')
  const show = () => hero.evaluate(element => element.scrollIntoView({ block: 'center', behavior: 'instant' }))
  const progress = () => hero.locator('progress').evaluate((element: HTMLProgressElement) => element.value)
  await show()
  await expect.poll(progress).toBeGreaterThan(0)
  await hero.getByRole('button', { name: 'Pause overview' }).click()
  const play = hero.getByRole('button', { name: 'Play overview' })
  await expect(play).toBeVisible()
  const paused = await progress()
  await expect(hero.locator('img')).toBeHidden()
  expect(await hero.locator('canvas').evaluate(canvas =>
    canvas.getContext('2d')?.getImageData(0, 0, 1, 1).data[3],
  )).toBe(0)
  await page.locator('#method').scrollIntoViewIfNeeded()
  await expect(hero).not.toBeInViewport()
  await show()
  await expect(hero).toBeInViewport({ ratio: 0.5 })
  await expect(play).toBeVisible()
  expect(await progress()).toBe(paused)
  await play.press('Enter')
  await expect.poll(progress).toBeGreaterThan(paused)
  expect(downloads).toEqual([])
})

test('loads the overview on demand with reduced motion', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  const downloads: string[] = []
  page.on('request', request => {
    if (/hero\/overview\.ts|evo-mapf-v17\.mp4/.test(request.url())) downloads.push(request.url())
  })
  await page.goto('/')
  const hero = page.locator('.research-hero-evidence')
  await hero.scrollIntoViewIfNeeded()
  await expect(hero.locator('img')).toBeVisible()
  await expect(hero.locator('progress')).toHaveJSProperty('value', 0)
  expect(downloads).toEqual([])
  await hero.getByRole('button', { name: 'Play overview' }).click()
  await expect(hero.locator('img')).toBeHidden()
  await expect(hero.getByRole('button', { name: 'Pause overview' })).toBeVisible()
})
