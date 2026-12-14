// v17 map coordinates refer to cell centres. All drawing uses the original 1080-unit square.
export const ink = '#242331',
  paper = '#F7F6F1',
  secondary = '#514F61',
  violet = '#5B25BD'
export const blue = { top: '#589ae0', face: '#357bc0', side: '#184a83', ring: '#2264a6' }
export const orange = { top: '#ffb65d', face: '#ec8a34', side: '#a95019', ring: '#d26a1b' }

export function createDrawing(ctx: CanvasRenderingContext2D) {
  const tau = Math.PI * 2
  const clamp = (x: number) => Math.max(0, Math.min(1, x))
  const lerp = (a: number, b: number, t: number) => a + (b - a) * t
  function smooth(x: number) {
    const t = clamp(x)
    return t * t * (3 - 2 * t)
  }
  function phase(t: number, a: number, b: number) {
    return smooth((t - a) / (b - a))
  }
  function alpha(amount: number, draw: () => void) {
    if (amount <= 0) return
    ctx.save()
    ctx.globalAlpha *= clamp(amount)
    draw()
    ctx.restore()
  }

  function box(x: number, y: number, w: number, h: number, r: number, color: string | CanvasGradient) {
    ctx.fillStyle = color
    ctx.beginPath()
    ctx.roundRect(x, y, w, h, r)
    ctx.fill()
  }
  function circle(x: number, y: number, radius: number, color: string | CanvasGradient) {
    ctx.fillStyle = color
    ctx.beginPath()
    ctx.arc(x, y, radius, 0, tau)
    ctx.fill()
  }
  function stroke(path: Path2D, color: string, width: number) {
    ctx.strokeStyle = color
    ctx.lineWidth = width
    ctx.stroke(path)
  }
  function line(x1: number, y1: number, x2: number, y2: number, color: string, width: number) {
    const path = new Path2D()
    path.moveTo(x1, y1)
    path.lineTo(x2, y2)
    stroke(path, color, width)
  }
  function label(
    text: string,
    x: number,
    y: number,
    size: number,
    color = ink,
    align: CanvasTextAlign = 'left',
    weight = 600,
    spacing = -0.026,
  ) {
    ctx.save()
    ctx.font = weight + ' ' + size + 'px Inter'
    ctx.letterSpacing = size * spacing + 'px'
    ctx.fillStyle = color
    ctx.textAlign = align
    ctx.fillText(text, x, y, 1010)
    ctx.restore()
  }
  function title(text: string, x: number, y: number, size: number, color = ink, weight = 700) {
    label(text, x, y, size, color, 'center', weight, -0.044)
  }

  function camera(
    screenX: number,
    screenY: number,
    size: number,
    mapX: number,
    mapY: number,
    draw: () => void,
  ) {
    ctx.save()
    ctx.translate(screenX, screenY)
    ctx.scale(size, size)
    ctx.translate(-mapX, -mapY)
    draw()
    ctx.restore()
  }
  function floor(x: number, y: number, cols: number, rows: number, size: number) {
    ctx.save()
    ctx.beginPath()
    ctx.rect(x - 0.5, y - 0.5, cols, rows)
    ctx.clip()
    const grid = new Path2D()
    for (let i = x; i <= x + cols; i++) {
      grid.moveTo(i - 0.5, y - 0.5)
      grid.lineTo(i - 0.5, y + rows - 0.5)
    }
    for (let i = y; i <= y + rows; i++) {
      grid.moveTo(x - 0.5, i - 0.5)
      grid.lineTo(x + cols - 0.5, i - 0.5)
    }
    stroke(grid, 'rgba(60,79,79,.16)', Math.max(0.012, 1.15 / size))
    ctx.restore()
  }

  // Two rows of warehouse racks. The low front lip and recessed ends keep the
  // blocked area distinct from the navigable squares at both camera scales.
  function rack(x: number, y: number, cols: number, size: number) {
    const left = x - 0.475,
      top = y - 0.495,
      width = cols - 0.05
    ctx.save()
    ctx.shadowColor = 'rgba(31,53,60,.19)'
    ctx.shadowOffsetY = size * 0.052
    ctx.shadowBlur = size * 0.092
    box(left, top + 0.065, width, 1.92, 0.115, '#4e646d')
    ctx.restore()
    const surface = ctx.createLinearGradient(x, top, x, top + 1.88)
    surface.addColorStop(0, '#93a7ae')
    surface.addColorStop(1, '#798f98')
    box(left, top, width, 1.88, 0.115, surface)
    line(left + 0.115, top + 0.019, left + width - 0.115, top + 0.019, '#afc0c3', 0.024)
    for (let bay = 0; bay < cols; bay += 2) {
      const start = left + bay
      const tray = new Path2D()
      tray.roundRect(start + 0.095, top + 0.096, 1.76, 1.685, 0.07)
      stroke(tray, 'rgba(37,60,67,.29)', 0.018)
      line(start + 0.17, top + 1.793, start + 1.78, top + 1.793, '#a9babe', 0.016)
      if (bay > 0) line(start - 0.025, top, start - 0.025, top + 1.96, '#607984', 0.018)
      if (size > 38) {
        for (const dx of [0.19, 1.76]) {
          for (const dy of [0.19, 1.69]) {
            circle(start + dx, top + dy + 0.012, 0.028, '#a9babe')
            circle(start + dx, top + dy, 0.025, '#5e7680')
          }
        }
      }
    }
  }
  function warehouse(grid: string[], size: number, closeUp: boolean) {
    if (closeUp) floor(6, 7, 12, 5, size)
    else floor(0, 0, grid[0].length, grid.length, size)
    grid.forEach((row, y) => {
      if (closeUp && y !== 7 && y !== 10) return
      if (y && grid[y - 1] === row) return
      for (const run of row.matchAll(/#+/g)) rack(run.index, y, run[0].length, size)
    })
  }

  function target(x: number, y: number, color: typeof blue, radius = 0.45) {
    const path = new Path2D()
    path.arc(x, y, radius, 0, tau)
    stroke(path, color.ring, 0.052)
    circle(x, y, 0.065, color.ring)
  }
  function piece(x: number, y: number, color: typeof blue, size: number, radius = 0.334) {
    const top = y - radius * 0.105
    if (size > 25) {
      ctx.save()
      ctx.shadowColor = 'rgba(35,42,45,.32)'
      ctx.shadowOffsetY = size * radius * 0.16
      ctx.shadowBlur = size * radius * 0.28
      circle(x, y + radius * 0.06, radius, color.side)
      ctx.restore()
    }
    circle(x, y + 0.032, radius, color.side)
    const face = ctx.createRadialGradient(x - radius * 0.38, top - radius * 0.65, 0, x, top, radius * 1.24)
    face.addColorStop(0, color.top)
    face.addColorStop(0.84, color.face)
    face.addColorStop(1, color.side)
    circle(x, top, radius, face)
    const rim = new Path2D()
    rim.arc(x, top, radius * 0.95, 3.48, 5.85)
    stroke(rim, 'rgba(255,255,255,.5)', radius * 0.045)
  }

  function position(frames: number[][][], agent: number, step: number): [number, number] {
    const clock = clamp(step / (frames.length - 1)) * (frames.length - 1)
    const index = Math.min(frames.length - 2, Math.floor(clock))
    const a = frames[index][agent],
      b = frames[index + 1][agent]
    const f = clock - index
    const u = lerp(f, smooth(f), 0.58)
    return [lerp(a[0], b[0], u), lerp(a[1], b[1], u)]
  }
  function trail(frames: number[][][], agent: number, step: number, color: typeof blue, length: number) {
    const path = new Path2D()
    const start = Math.max(0, step - length)
    path.moveTo(...position(frames, agent, start))
    for (let s = Math.floor(start) + 1; s < step; s++) path.lineTo(frames[s][agent][0], frames[s][agent][1])
    path.lineTo(...position(frames, agent, step))
    ctx.save()
    ctx.lineJoin = 'round'
    ctx.lineCap = 'round'
    ctx.globalAlpha *= 0.36
    stroke(path, color.ring, 0.115)
    ctx.restore()
  }

  // Merge continuous blocked regions into silhouettes. Only the newly written
  // pillars are separate pieces during the generator edit.
  function obstaclePath(grid: string[]) {
    const regions = new Path2D()
    grid.forEach((row, y) => {
      for (const run of row.matchAll(/#+/g)) regions.rect(run.index - 0.5, y - 0.5, run[0].length, 1)
    })
    return regions
  }
  const hatch = new Path2D()
  for (let x = -26; x < 25; x += 0.125) {
    hatch.moveTo(x, 24)
    hatch.lineTo(x + 25, -1)
  }

  function blockMap(path: Path2D, depth = 0.06) {
    ctx.save()
    ctx.translate(0, depth)
    ctx.fillStyle = '#526974'
    ctx.fill(path)
    ctx.restore()
    const satin = ctx.createLinearGradient(0, -0.5, 1, 7)
    satin.addColorStop(0, '#94a9b0')
    satin.addColorStop(1, '#7d939c')
    ctx.fillStyle = satin
    ctx.fill(path)
    if (depth < 0.08) {
      ctx.save()
      ctx.clip(path)
      // Fine engraved hatching on the cut surface of the training terrain.

      stroke(hatch, 'rgba(255,255,255,0.12)', 0.011)
      ctx.restore()
    }
  }

  return {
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
  }
}
