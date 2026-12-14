import { useEffect, useMemo, useRef, useState } from 'react'
import { episodeMapGeometry } from './geometry'
import type { EpisodeMapCrop } from './geometry'
import type { EpisodePolicy, EpisodeTrace } from './types'

const AGENT_COLORS = ['#277EB6', '#DF4F98', '#D99A13', '#00A6B8', '#B86B65', '#6D28D9']

type Geometry = {
  width: number
  height: number
  scale: number
  originX: number
  originY: number
  viewportX: number
  viewportY: number
  viewportWidth: number
  viewportHeight: number
  dpr: number
}

function agentColor(index: number) {
  return AGENT_COLORS[index % AGENT_COLORS.length]
}

function prepareCanvas(canvas: HTMLCanvasElement, width: number, height: number): Geometry {
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  const pixelWidth = Math.max(1, Math.round(width * dpr))
  const pixelHeight = Math.max(1, Math.round(height * dpr))
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth
    canvas.height = pixelHeight
  }
  canvas.style.width = `${width}px`
  canvas.style.height = `${height}px`
  return {
    width,
    height,
    scale: 1,
    originX: 0,
    originY: 0,
    viewportX: 0,
    viewportY: 0,
    viewportWidth: width,
    viewportHeight: height,
    dpr,
  }
}

function mapGeometry(
  base: Geometry,
  mapWidth: number,
  mapHeight: number,
  crop: EpisodeMapCrop | null,
): Geometry {
  return { ...episodeMapGeometry(base.width, base.height, mapWidth, mapHeight, crop), dpr: base.dpr }
}

function clipToViewport(context: CanvasRenderingContext2D, geometry: Geometry) {
  context.beginPath()
  context.rect(geometry.viewportX, geometry.viewportY, geometry.viewportWidth, geometry.viewportHeight)
  context.clip()
}

function drawStatic(
  canvas: HTMLCanvasElement,
  trace: EpisodeTrace,
  size: { width: number; height: number },
  crop: EpisodeMapCrop | null,
) {
  const context = canvas.getContext('2d')
  if (!context) return
  const geometry = mapGeometry(
    prepareCanvas(canvas, size.width, size.height),
    trace.scenario.width,
    trace.scenario.height,
    crop,
  )
  context.setTransform(geometry.dpr, 0, 0, geometry.dpr, 0, 0)
  context.clearRect(0, 0, geometry.width, geometry.height)
  context.save()
  clipToViewport(context, geometry)
  context.fillStyle = '#F8FBFC'
  context.fillRect(geometry.viewportX, geometry.viewportY, geometry.viewportWidth, geometry.viewportHeight)

  const gap = geometry.scale >= 7 ? Math.max(0.7, geometry.scale * 0.1) : 0
  context.fillStyle = '#8FA4AD'
  trace.scenario.graph.forEach((row, y) => {
    for (let x = 0; x < row.length; x += 1) {
      if (row[x] !== '#') continue
      const px = geometry.originX + x * geometry.scale + gap / 2
      const py = geometry.originY + y * geometry.scale + gap / 2
      const side = Math.max(0.7, geometry.scale - gap)
      if (geometry.scale >= 7) {
        context.beginPath()
        context.roundRect(px, py, side, side, Math.min(2.2, side * 0.16))
        context.fill()
      } else {
        context.fillRect(px, py, side, side)
      }
    }
  })

  if (geometry.scale >= 10) {
    context.strokeStyle = 'rgba(143, 164, 173, 0.18)'
    context.lineWidth = 0.7
    for (let x = 0; x <= trace.scenario.width; x += 1) {
      const px = geometry.originX + x * geometry.scale
      context.beginPath()
      context.moveTo(px, geometry.originY)
      context.lineTo(px, geometry.originY + trace.scenario.height * geometry.scale)
      context.stroke()
    }
    for (let y = 0; y <= trace.scenario.height; y += 1) {
      const py = geometry.originY + y * geometry.scale
      context.beginPath()
      context.moveTo(geometry.originX, py)
      context.lineTo(geometry.originX + trace.scenario.width * geometry.scale, py)
      context.stroke()
    }
  }

  const goalRadius = Math.max(1.1, geometry.scale * 0.31)
  trace.scenario.goals.forEach(([y, x], index) => {
    context.beginPath()
    context.arc(
      geometry.originX + (x + 0.5) * geometry.scale,
      geometry.originY + (y + 0.5) * geometry.scale,
      goalRadius,
      0,
      Math.PI * 2,
    )
    context.strokeStyle = agentColor(index)
    context.globalAlpha = geometry.scale < 3 ? 0.28 : 0.48
    context.lineWidth = Math.max(0.65, geometry.scale * 0.11)
    context.stroke()
  })
  context.globalAlpha = 1

  context.strokeStyle = '#A9BAC1'
  context.lineWidth = 1
  context.strokeRect(
    geometry.originX,
    geometry.originY,
    trace.scenario.width * geometry.scale,
    trace.scenario.height * geometry.scale,
  )
  context.restore()
}

function drawDynamic(
  canvas: HTMLCanvasElement,
  trace: EpisodeTrace,
  policy: EpisodePolicy,
  size: { width: number; height: number },
  frame: number,
  progress: number,
  rejected: Set<number>,
  crop: EpisodeMapCrop | null,
) {
  const context = canvas.getContext('2d')
  if (!context) return
  const geometry = mapGeometry(
    prepareCanvas(canvas, size.width, size.height),
    trace.scenario.width,
    trace.scenario.height,
    crop,
  )
  context.setTransform(geometry.dpr, 0, 0, geometry.dpr, 0, 0)
  context.clearRect(0, 0, geometry.width, geometry.height)
  context.save()
  clipToViewport(context, geometry)
  const current = policy.positions[Math.min(frame, policy.positions.length - 1)] ?? []
  const following = policy.positions[Math.min(frame + 1, policy.positions.length - 1)] ?? current
  const radius = Math.max(1.25, Math.min(geometry.scale * 0.33, 7.2))

  current.forEach(([currentY, currentX], index) => {
    const [followingY, followingX] = following[index] ?? [currentY, currentX]
    const y = currentY + (followingY - currentY) * progress
    const x = currentX + (followingX - currentX) * progress
    const cx = geometry.originX + (x + 0.5) * geometry.scale
    const cy = geometry.originY + (y + 0.5) * geometry.scale
    if (rejected.has(index)) {
      context.beginPath()
      context.arc(cx, cy, radius * 1.75, 0, Math.PI * 2)
      context.strokeStyle = '#E45858'
      context.globalAlpha = 0.78
      context.lineWidth = Math.max(1.2, radius * 0.32)
      context.stroke()
      context.globalAlpha = 1
    }
    context.beginPath()
    context.arc(cx, cy, radius, 0, Math.PI * 2)
    context.fillStyle = agentColor(index)
    context.fill()
    context.strokeStyle = '#FFFFFF'
    context.lineWidth = Math.max(0.65, radius * 0.2)
    context.stroke()
  })

  context.restore()
}

export function EpisodeCanvas({
  trace,
  policy,
  frame,
  progress,
  rejected,
  crop = null,
}: {
  trace: EpisodeTrace
  policy: EpisodePolicy
  frame: number
  progress: number
  rejected: Set<number>
  crop?: EpisodeMapCrop | null
}) {
  const shellRef = useRef<HTMLDivElement>(null)
  const staticRef = useRef<HTMLCanvasElement>(null)
  const dynamicRef = useRef<HTMLCanvasElement>(null)
  const [size, setSize] = useState({ width: 1, height: 1 })
  const aspectRatio = useMemo(() => trace.scenario.width / trace.scenario.height, [trace])

  useEffect(() => {
    const shell = shellRef.current
    if (!shell) return
    const update = () => {
      const bounds = shell.getBoundingClientRect()
      setSize({ width: Math.max(1, bounds.width), height: Math.max(1, bounds.height) })
    }
    update()
    const observer = new ResizeObserver(update)
    observer.observe(shell)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    if (staticRef.current) drawStatic(staticRef.current, trace, size, crop)
  }, [crop, size, trace])

  useEffect(() => {
    if (dynamicRef.current) {
      drawDynamic(dynamicRef.current, trace, policy, size, frame, progress, rejected, crop)
    }
  }, [crop, frame, policy, progress, rejected, size, trace])

  return (
    <div
      ref={shellRef}
      className={`episode-canvas${crop ? ' is-cropped' : ''}`}
      style={{ aspectRatio: `${aspectRatio}` }}
      role="img"
      aria-label={`${policy.label} at timestep ${frame}`}
      data-crop-x={crop ? crop.x : undefined}
      data-crop-y={crop ? crop.y : undefined}
      data-crop-side={crop ? crop.side : undefined}
    >
      <canvas ref={staticRef} aria-hidden="true" />
      <canvas ref={dynamicRef} aria-hidden="true" />
    </div>
  )
}
