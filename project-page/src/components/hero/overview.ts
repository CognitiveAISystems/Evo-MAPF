// Adapted from coordination-v17's square composition. The page supplies the background.
import '@fontsource/inter/latin-800.css'
import filmData from './overview-data.json'
import { blue, orange, ink, secondary, violet, paper, createDrawing } from './drawing'

const { opening, expert, finish, results, validation } = filmData

export function createOverview(ctx: CanvasRenderingContext2D) {
  const W = 1080,
    H = 1080
  const {
    clamp,
    lerp,
    phase,
    alpha,
    box,
    circle,
    stroke,
    line,
    label,
    title,
    camera,
    floor,
    warehouse,
    target,
    piece,
    position,
    trail,
    obstaclePath,
    blockMap,
  } = createDrawing(ctx)
  // Orthographic relief of the generator outputs. The same grid and tracks are
  // used in the overhead replay, so the cut into the junction is continuous.
  function reliefGeometry(grid: string[]) {
    const edges = []
    for (const [y, row] of grid.entries()) {
      for (let x = 0; x < row.length; x++) {
        if (row[x] !== '#') continue
        if (grid[y + 1]?.[x] !== '#') edges.push([x - 0.5, y + 0.5, x + 0.5, y + 0.5, 0])
        if (row[x + 1] !== '#') edges.push([x + 0.5, y - 0.5, x + 0.5, y + 0.5, 1])
      }
    }
    return { path: obstaclePath(grid), edges, n: grid.length }
  }

  const reliefs = [filmData.search[0].grid, expert.grid, filmData.search[2].grid].map(reliefGeometry)
  const team = expert.frames[0].map((_, id) => ([0, 20, 23, 7, 3].includes(id) ? orange : blue))

  function drawBoard(
    form: ReturnType<typeof reliefGeometry>,
    scale: number,
    angle: number,
    squash: number,
    relief: number,
    foreground: boolean,
  ) {
    const { path, edges, n } = form
    const sine = Math.sin(angle),
      cosine = Math.cos(angle)
    const height = 0.47 * relief
    const base = 0.3 * relief
    const shift = (amount: number) => ctx.translate((amount * sine) / squash, (amount * cosine) / squash)
    const slab = new Path2D()
    slab.roundRect(-0.56, -0.56, n + 0.12, n + 0.12, 0.18)

    // The board and the obstacles cast shadows onto separate planes.
    ctx.save()
    shift(base)
    ctx.shadowOffsetY = scale * 0.69 * relief
    ctx.shadowOffsetX = scale * 0.1 * relief
    ctx.shadowBlur = scale * 1.12 * relief
    ctx.shadowColor = 'rgba(36,51,59,0.28)'
    ctx.fillStyle = '#b7b9b3'
    ctx.fill(slab)
    ctx.restore()
    ctx.fillStyle = foreground ? '#faf9f3' : '#f4f3eb'
    ctx.fill(slab)
    floor(0, 0, n, n, scale)
    ctx.save()
    ctx.shadowOffsetY = scale * 0.14 * relief
    ctx.shadowOffsetX = scale * 0.17 * relief
    ctx.shadowBlur = scale * 0.24 * relief
    ctx.shadowColor = 'rgba(29,48,57,.35)'
    ctx.fillStyle = '#526974'
    ctx.fill(path)
    ctx.restore()

    const dx = (-height * sine) / squash,
      dy = (-height * cosine) / squash
    const faces = [new Path2D(), new Path2D()]
    for (const [x0, y0, x1, y1, side] of edges) {
      const face = faces[side]
      face.moveTo(x0, y0)
      face.lineTo(x1, y1)
      face.lineTo(x1 + dx, y1 + dy)
      face.lineTo(x0 + dx, y0 + dy)
      face.closePath()
    }
    faces.forEach((plane, side) => {
      const color = side ? '#4f6875' : '#657f89'
      ctx.fillStyle = color
      ctx.fill(plane)
      stroke(plane, color, 0.018)
    })
    ctx.save()
    shift(-height)
    const top = ctx.createLinearGradient(0, 0, n, n)
    top.addColorStop(0, foreground ? '#a4b9bf' : '#b7c5c7')
    top.addColorStop(1, foreground ? '#73929e' : '#91a8af')
    ctx.fillStyle = top
    ctx.fill(path)
    if (foreground) {
      ctx.save()
      ctx.clip(path)
      const hatch = new Path2D()
      for (let x = -24; x < 24; x += 0.28) {
        hatch.moveTo(x, 24)
        hatch.lineTo(x + 25, -1)
      }
      stroke(hatch, 'rgba(255,255,255,.15)', 0.036)
      ctx.restore()
    }
    // A thin highlight only on the leading edges of solid ground.
    const highlights = new Path2D()
    for (const [x0, y0, x1, y1] of edges) {
      highlights.moveTo(x0, y0)
      highlights.lineTo(x1, y1)
    }
    stroke(highlights, '#c2d0d1', 0.038)
    ctx.restore()
  }

  function reliefShot(t: number) {
    const zoom = phase(t, 1.66, 3.2)
    const level = phase(t, 1.45, 2.92)
    const angle = (0.54 - 0.045 * t) * (1 - level)
    const squash = lerp(0.64, 1, level)
    const initialScale = 25.9
    const scale = lerp(initialScale, 121, zoom * zoom)
    const y = lerp(714, 639, zoom)
    // Interpolate the offset on the screen. In world units the zoom would
    // push the group into the heading halfway through the camera move.
    const follow = 1 - ((1 - zoom) * initialScale) / scale
    const focusX = lerp(11.5, 10.02, follow)
    const focusY = lerp(11.5, 1.95, follow)
    const margin = 333
    ctx.save()
    ctx.beginPath()
    ctx.rect(0, margin, W, H - margin)
    ctx.clip()
    const turn = (x: number, y: number, size: number, cx: number, cy: number) => {
      ctx.translate(x, y)
      ctx.scale(size, size * squash)
      ctx.rotate(angle)
      ctx.translate(-cx, -cy)
    }
    // The two flanking maps move away on the same axis as the centre map.
    const spread = phase(t, 1.24, 2.55)
    const offset = 687 + 23 * t + spread * W * 0.61
    if (spread < 1) {
      for (const side of [-1, 1]) {
        ctx.save()
        const sideSize = 18
        turn(center + side * offset, y + side * 79, sideSize, 15.5, 15.5)
        drawBoard(reliefs[1 + side], sideSize, angle, squash, 1, false)
        ctx.restore()
      }
    }

    ctx.save()
    turn(center, y, scale, focusX, focusY)
    const beforeEdit = phase(t, 2.57, 3.13)
    alpha(1 - beforeEdit, () => drawBoard(reliefs[1], scale, angle, squash, 1 - level, true))
    // Strip back the finished example to the program state just before its
    // pillar loop. It reappears one cell at a time in the following shot.
    alpha(beforeEdit, () => {
      ctx.save()
      ctx.beginPath()
      ctx.rect(-0.5, -0.5, 24, lerp(24, 5, phase(t, 2.44, 3.2)))
      ctx.clip()
      floor(0, 0, 24, 24, scale)
      blockMap(preEdit)
      ctx.restore()
    })
    const tick = t * 2.18
    alpha(1 - phase(t, 2.32, 2.8), () => {
      team.forEach((c, i) => trail(expert.frames, i, tick, c, 0.9))
      team.forEach((c, i) => {
        const [x, y] = position(expert.frames, i, tick)
        ctx.save()
        ctx.translate(x, y)
        ctx.rotate(-angle)
        ctx.scale(1, 1 / squash)
        piece(0, -0.14 * (1 - level), c, scale, 0.39)
        ctx.restore()
      })
    })
    ctx.restore()
    ctx.restore()
    alpha(1 - phase(t, 3.01, 3.2), () => {
      title('An LLM designed', center, 189, 91)
      title('these training maps.', center, 289, 91, violet)
    })
  }

  // The generated sample stays on the right. The scenes on the left are
  // reserved for held-out validation layouts, then the path cost on that set.
  const heldOut = [validation.city, validation.warehouse]
  const scoreSeries = validation.costs
  const heldOutPaths = heldOut.map(obstaclePath)
  const generatedPaths = filmData.search.map((e) => obstaclePath(e.grid))
  const updatedAt = [12.26, 12.74, 13.18]
  const mapX = 818,
    mapY = 617,
    mapSide = 392

  function showLayout(path: Path2D, rows: number, columns: number, x: number, y: number, width: number) {
    const scale = width / columns
    const height = rows * scale
    ctx.save()
    ctx.shadowColor = 'rgba(36,35,49,.15)'
    ctx.shadowBlur = 22
    ctx.shadowOffsetY = 10
    box(x - width / 2, y - height / 2, width, height, 0, '#FEFDF9')
    ctx.restore()
    camera(x, y, scale, (columns - 1) / 2, (rows - 1) / 2, () => {
      blockMap(path, 0.13)
    })
    ctx.strokeStyle = '#798F99'
    ctx.lineWidth = 2
    ctx.strokeRect(x - width / 2, y - height / 2, width, height)
  }

  function showGeneratorEdit(t: number) {
    // Programs 3 and 81 are parent and child. Both outputs use the same seed.
    const scan = phase(t, 11.1, 11.66)
    const x = mapX - mapSide / 2,
      y = mapY - mapSide / 2
    if (scan < 1) showLayout(generatedPaths[0], 32, 32, mapX, mapY, mapSide)
    if (scan > 0) {
      ctx.save()
      if (scan < 1) {
        ctx.beginPath()
        ctx.rect(x - 48, y - 48, mapSide * scan + 48, mapSide + 96)
        ctx.clip()
      }
      showLayout(generatedPaths[2], 32, 32, mapX, mapY, mapSide)
      ctx.restore()
      if (scan < 1) line(x + mapSide * scan, y, x + mapSide * scan, y + mapSide, violet, 4)
    }
    label('Training map', mapX, 905, 44, ink, 'center')
  }

  function feedback(t: number) {
    title('Validation scores guided', center, 193, 74)
    title('the LLM’s next edit.', center, 276, 74)
    const x = 259
    showLayout(heldOutPaths[0], 64, 64, x, 513, 306)
    showLayout(heldOutPaths[1], 20, 53, x, 760, 318)
    label('Validation maps', x, 905, 44, ink, 'center')
    const p = phase(t, 10.43, 11.06)
    const tip = lerp(450, 573, p)
    alpha(phase(t, 10.43, 10.64), () => {
      ctx.save()
      ctx.lineJoin = 'round'
      ctx.lineCap = 'round'
      const hint = new Path2D()
      hint.moveTo(450, mapY)
      hint.lineTo(tip, mapY)
      hint.moveTo(tip - 27 * p, mapY - 23 * p)
      hint.lineTo(tip, mapY)
      hint.lineTo(tip - 27 * p, mapY + 23 * p)
      stroke(hint, violet, 10)
      ctx.restore()
    })
  }

  function pathCost(t: number) {
    const start = scoreSeries[0]
    const end = scoreSeries[3]
    const xs = [83, 228, 372, 515]
    const y = (value: number) => 453 + (301 * (start - value)) / (start - end)
    const number = (n: number) => Math.round(n).toLocaleString('en-US')
    title('Validation path cost', center, 194, 74)
    label(number(start), 69, 406, 46, violet, 'left', 600)
    line(83, 453, 529, 453, '#D7D1E2', 3)
    line(83, 754, 529, 754, '#D7D1E2', 3)
    const curve = new Path2D()
    curve.moveTo(xs[0], y(start))
    const points = []
    let tipX = xs[0],
      tipY = y(start)
    for (let i = 0; i < 3; i++) {
      // Each horizontal interval represents one accepted policy update.
      // These are not uniformly spaced attempts in the underlying search.
      const a = updatedAt[i]
      if (t < a) break
      tipX = lerp(xs[i], xs[i + 1], phase(t, a, a + 0.19))
      curve.lineTo(tipX, tipY)
      tipY = lerp(y(scoreSeries[i]), y(scoreSeries[i + 1]), phase(t, a + 0.19, a + 0.39))
      curve.lineTo(tipX, tipY)
      if (t >= a + 0.39) points.push([tipX, tipY])
    }
    ctx.save()
    ctx.lineJoin = 'round'
    stroke(curve, violet, 10)
    ctx.restore()
    circle(xs[0], 453, 13, paper)
    circle(xs[0], 453, 8, violet)
    for (const [px, py] of points) {
      circle(px, py, 18, paper)
      circle(px, py, 13, violet)
    }
    if (t < 13.57) circle(tipX, tipY, 12, violet)
    alpha(phase(t, 13.57, 13.73), () => label(number(end), 535, 684, 46, violet, 'right', 700))
    // The result can only appear after the final vertical segment lands.
    alpha(phase(t, 13.73, 13.97), () => {
      const result = (100 * (1 - end / start)).toFixed(1) + '% lower'
      const qualifier = 'than at the start'
      function measure(text: string, weight: number, size: number) {
        ctx.save()
        ctx.font = weight + ' ' + size + 'px Inter'
        ctx.letterSpacing = -size * 0.044 + 'px'
        const width = ctx.measureText(text).width
        ctx.restore()
        return width
      }
      const a = measure(result, 800, 78),
        b = measure(qualifier, 600, 56)
      const offset = (W - a - b - 18) / 2
      label(result, offset, 292, 78, violet, 'left', 800, -0.044)
      label(qualifier, offset + a + 18, 292, 56, ink, 'left', 600, -0.044)
    })
  }

  function validationScene(t: number) {
    showGeneratorEdit(t)
    alpha(1 - phase(t, 11.92, 12.1), () => feedback(t))
    alpha(phase(t, 12.1, 12.26), () => pathCost(t))
  }

  const preEdit = obstaclePath(expert.prePillars)
  const center = W / 2

  function headline(t: number, start: number, end: number, lines: string[], size: number) {
    const enter = start === 0 ? 1 : phase(t, start, start + 0.21)
    const leave = phase(t, end - 0.16, end)
    alpha(enter * (1 - leave), () => {
      const y = 188
      lines.forEach((text, i) => title(text, center, y + i * size * 1.1, size))
    })
  }
  function timeAt(t: number, times: number[]) {
    for (let i = 1; i < times.length; i++) {
      if (t <= times[i]) return i - 1 + clamp((t - times[i - 1]) / (times[i] - times[i - 1]))
    }
    return times.length - 1
  }

  // Each moment is a source step. Hold in the passing bay long enough to see
  // Orange occupy the crossing before the two pieces separate.
  const steps = [0.3, 0.66, 0.99, 1.34, 1.92, 2.23, 2.54, 2.89, 3.25]
  function passingScene(t: number) {
    const step = timeAt(t, steps)
    const size = 103
    const midY = 665
    camera(center, midY, size, 12, 9, () => {
      warehouse(opening.grid, size, true)
      const [ox, oy] = position(opening.frames, 8, step)
      const [bx, by] = position(opening.frames, 17, step)
      if (ox < 15) {
        ctx.save()
        ctx.setLineDash([0.088, 0.135])
        ctx.lineCap = 'round'
        line(ox + 0.45, 9, 15.36, 9, '#ce874d', 0.035)
        ctx.restore()
      }
      target(opening.goals[8][0], opening.goals[8][1], orange)
      target(opening.goals[17][0], opening.goals[17][1], blue)
      alpha(1 - phase(t, 3.2, 3.58), () => {
        trail(opening.frames, 17, step, blue, 1.38)
        trail(opening.frames, 8, step, orange, 1.05)
      })
      piece(ox, oy, orange, size)
      piece(bx, by, blue, size)
    })
    headline(t, 0, 4, ['In a narrow aisle,', 'one agent makes room.'], 77)
  }

  function pillar(x: number, y: number, progress: number, highlight: number) {
    if (!progress) return
    const r = 0.478 * progress
    ctx.save()
    ctx.translate(x, y)
    ctx.shadowColor = 'rgba(45,59,61,.19)'
    ctx.shadowOffsetY = 4
    ctx.shadowBlur = 8
    box(-r, -r + 0.052, r * 2, r * 2, 0.075 * progress, '#47606a')
    ctx.restore()
    box(x - r, y - r - 0.017, r * 2, r * 2, 0.075 * progress, '#8098a1')
    alpha(highlight, () => {
      const edge = new Path2D()
      edge.roundRect(x - r + 0.045, y - r + 0.028, 2 * r - 0.09, 2 * r - 0.09, 0.05)
      stroke(edge, '#ffd297', 0.034)
    })
  }

  function trainingScene(t: number) {
    const pull = phase(t, 7.83, 9.42)
    const nearSize = 121
    const farSize = 28.7
    const size = Math.exp(lerp(Math.log(nearSize), Math.log(farSize), pull))
    const midY = 639
    // Pin the top of the map so the pullback reveals everything below the gate.
    const top = lerp(midY - 2.45 * nearSize, 321, pull)
    const focusY = (midY - top) / size - 0.5
    const x = lerp(10.02, 11.5, pull)
    const step = lerp(0, 16, clamp((t - 6.17) / 3.38))
    const arriving = phase(t, 5.91, 6.22)
    const visibleHeight = lerp(5, 24, pull)
    ctx.save()
    ctx.beginPath()
    ctx.rect(0, top, W, Math.min(visibleHeight * size, H - top - 32))
    ctx.clip()
    camera(center, midY, size, x, focusY, () => {
      floor(0, 0, 24, 24, size)
      blockMap(preEdit)
      expert.pillarWrites.forEach(([px, py], index) => {
        const start = 3.97 + Math.min(index, 6) * 0.152
        const progress = phase(t, start, start + 0.32)
        const outline = phase(t, start + 0.12, start + 0.32) * (1 - phase(t, 5.4, 5.95))
        pillar(px, py, progress, outline)
      })
      alpha(arriving, () => {
        team.forEach((c, id) => trail(expert.frames, id, step, c, 0.78))
        team.forEach((c, id) => piece(...position(expert.frames, id, step), c, size, 0.325))
      })
    })
    ctx.restore()
    if (t < 6) {
      headline(t, 3.2, 6, ['It rewrote the code', 'to create bottlenecks.'], 77)
    } else {
      headline(t, 6, 10, ['We trained a pathfinding model', 'on expert trajectories for 32 agents.'], 62)
    }
  }

  // Keep the v11 shot clock for both recorded runs.
  function researchResult(t: number) {
    const step = 4 * clamp((t - 18.16) / 1.42)
    const pull = phase(t, 19.03, 20.86)
    const settle = phase(t, 20.87, 21.64)
    const wide = 40.2
    const size = Math.exp(lerp(Math.log(111), Math.log(wide), pull)) * lerp(1, 0.72, settle)
    const x = center
    const y = lerp(626, 460, settle) + 12 * phase(t, 21, 21.64)
    // Keep the last moving trio on screen throughout the pullback.
    const focusX = lerp(4.5, 11, pull)
    const focusY = lerp(3, 7.5, pull)
    ctx.save()
    ctx.beginPath()
    const halfField = lerp(111 * 2.5, wide * 8 + 4, pull)
    ctx.rect(0, y - halfField, W, halfField * 2)
    ctx.clip()
    camera(x, y, size, focusX, focusY, () => {
      warehouse(finish.grid, size, false)
      const focus = [3, 51, 83]
      for (const id of focus) target(finish.goals[id][0], finish.goals[id][1], orange, 0.43)
      alpha(1 - phase(t, 19.56, 20), () => {
        for (const id of focus) trail(finish.frames, id, step, orange, 0.96)
      })
      for (let id = 0; id < 128; id++) {
        const highlight = focus.includes(id)
        const p = position(finish.frames, id, step)
        piece(...p, highlight ? orange : blue, size, 0.31)
      }
    })
    ctx.restore()
    if (t < 21) {
      headline(t, 18, 21, ['Now test 128 agents', 'in a dense warehouse.'], 78)
      return
    }
    const opacity = phase(t, 21.04, 21.42)
    alpha(opacity, () => {
      label('Dense Warehouse', W - 55, 76, 35, secondary, 'right')
      title('Team success rate', center, 157, 68)
      label('All 128 agents must reach their goals', center, 210, 41, secondary, 'center')
    })
    alpha(phase(t, 21.31, 21.69), () => {
      const columns = [293, 787]
      for (let i = 0; i < 2; i++) {
        const name = i ? 'Evo-MAPF' : 'Original model'
        const solved = i ? results.evolved : results.base
        const rate = solved / results.total
        const value = (100 * rate).toFixed(1) + '%'
        const color = i ? violet : secondary
        label(name, columns[i], 765, 47, i ? violet : ink, 'center', 700)
        title(value, columns[i], 890, 119, color, i ? 800 : 700)
        // The unrounded rate sets the length on a common 0–100% scale.
        const width = 386,
          left = columns[i] - width / 2
        box(left, 924, width, 23, 11.5, '#DDD9E6')
        box(left, 924, width * rate, 23, 11.5, i ? violet : '#787586')
      }
      line(center, 741, center, 946, '#D2CCDC', 2)
      title('Learning Where to Learn', center, 1031, 45, ink, 600)
    })
  }

  // The final comparison is static after the last label fades in.
  let holdingResult = false
  return function paintFilm(t: number) {
    if (holdingResult && t >= 23.69) return
    holdingResult = t >= 23.69
    ctx.clearRect(0, 0, W, H)
    if (t < 3.2) reliefShot(t)
    else if (t < 10) trainingScene(t)
    else if (t < 16) validationScene(t)
    else if (t < 20) passingScene(t - 16)
    else researchResult(t - 2)
  }
}
