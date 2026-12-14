import {
  memo,
  useEffect,
  useId,
  useState,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
} from 'react'
import { publicUrl } from '../../lib/publicUrl'
import type {
  ResultFamily,
  ResultHover,
  ResultMarker,
  ResultMethod,
  ResultMetricKey,
  ResultPoint,
  ResultsBundle,
} from './types'

type ChartProps = {
  bundle: ResultsBundle
  family: ResultFamily
  metric: ResultMetricKey
  layout?: 'focused' | 'paper'
  animate: boolean
  highlightedMethod: string | null
  pinnedMethod: string | null
  onMethodHover?: (methodId: string | null) => void
  selectedAgents?: number
  onSelectAgents?: (agents: number) => void
}

type Geometry = {
  width: number
  height: number
  left: number
  right: number
  top: number
  bottom: number
}

function starPoints(cx: number, cy: number, outer: number, inner: number) {
  return Array.from({ length: 10 }, (_, index) => {
    const radius = index % 2 === 0 ? outer : inner
    const angle = -Math.PI / 2 + (index * Math.PI) / 5
    return `${cx + Math.cos(angle) * radius},${cy + Math.sin(angle) * radius}`
  }).join(' ')
}

function Marker({ marker, x, y, color, highlight, compact }: {
  marker: ResultMarker
  x: number
  y: number
  color: string
  highlight?: string
  compact: boolean
}) {
  const size = (compact ? 4.2 : 5.5) * (highlight ? 1 : 0.85)
  if (marker === 'star') {
    return (
      <g>
        <polygon points={starPoints(x, y, size * 1.55, size * 0.72)} fill={color} stroke="#fff" strokeWidth="0.8" />
        <polyline points={`${x - size},${y} ${x + size},${y}`} stroke={highlight} strokeWidth="1" />
      </g>
    )
  }
  if (marker === 'diamond') {
    return <polygon points={`${x},${y - size} ${x + size},${y} ${x},${y + size} ${x - size},${y}`} fill={color} />
  }
  if (marker === 'plus') {
    const s = size
    const q = size * 0.38
    return <path d={`M${x - q},${y - s}H${x + q}V${y - q}H${x + s}V${y + q}H${x + q}V${y + s}H${x - q}V${y + q}H${x - s}V${y - q}H${x - q}Z`} fill={color} />
  }
  if (marker === 'x') {
    return (
      <g stroke={color} strokeWidth={size * 0.5} strokeLinecap="square">
        <line x1={x - size} x2={x + size} y1={y - size} y2={y + size} />
        <line x1={x + size} x2={x - size} y1={y - size} y2={y + size} />
      </g>
    )
  }
  if (marker === 'triangle-down') {
    return <polygon points={`${x - size},${y - size * 0.65} ${x + size},${y - size * 0.65} ${x},${y + size}`} fill={color} />
  }
  return <circle cx={x} cy={y} r={size * 0.82} fill={color} />
}

function linear(value: number, domain: [number, number], range: [number, number]) {
  if (domain[0] === domain[1]) return (range[0] + range[1]) / 2
  return range[0] + ((value - domain[0]) * (range[1] - range[0])) / (domain[1] - domain[0])
}

function logarithmic(value: number, domain: [number, number], range: [number, number]) {
  return linear(Math.log10(value), [Math.log10(domain[0]), Math.log10(domain[1])], range)
}

function distanceToSegment(
  px: number,
  py: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
) {
  const dx = x2 - x1
  const dy = y2 - y1
  if (dx === 0 && dy === 0) return Math.hypot(px - x1, py - y1)
  const projection = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
  return Math.hypot(px - (x1 + projection * dx), py - (y1 + projection * dy))
}

function metricFor(point: ResultPoint, metric: ResultMetricKey) {
  if (metric === 'success') return point.success
  if (metric === 'relativeSoc') return point.relativeSoc
  return point.collisions
}

function contiguousSegments(points: ResultPoint[], metric: ResultMetricKey) {
  const segments: ResultPoint[][] = []
  let current: ResultPoint[] = []
  for (const point of points) {
    if (metricFor(point, metric)?.value !== null && metricFor(point, metric)?.value !== undefined) {
      current.push(point)
    } else if (current.length) {
      segments.push(current)
      current = []
    }
  }
  if (current.length) segments.push(current)
  return segments
}

function chartTicks(metric: ResultMetricKey, [min, max]: [number, number], paper: boolean) {
  if (metric === 'collisions') {
    const start = Math.ceil(Math.log10(min))
    return Array.from({ length: Math.floor(Math.log10(max)) - start + 1 }, (_, i) => 10 ** (start + i))
  }
  if (!paper) return [min, (min + max) / 2, max]
  if (metric === 'success') return [0, 0.25, 0.5, 0.75, 1]
  if (max === 2) return [1, 1.2, 1.4, 1.6, 1.8, 2]
  return [1, ...[0.25, 0.5, 0.75, 1].map(f => Math.round(f * max))]
}

function formatTick(value: number, metric: ResultMetricKey, domain: [number, number]) {
  if (metric === 'success') return `${Math.round(value * 100)}%`
  if (metric === 'collisions') {
    if (value >= 1_000_000) return `${value / 1_000_000}m`
    if (value >= 1_000) return `${value / 1_000}k`
    return value.toFixed(0)
  }
  if (domain[1] - domain[0] <= 0.25) return value.toFixed(2)
  return value >= 10 || Number.isInteger(value) ? value.toFixed(0) : value.toFixed(1)
}

function formatValue(value: number, metric: ResultMetricKey) {
  if (metric === 'success') return `${Math.round(value * 1000) / 10}%`
  if (metric === 'collisions') return value < 100 ? value.toFixed(1) : Math.round(value).toLocaleString('en-US')
  return value.toFixed(2)
}

function metricLabel(metric: ResultMetricKey) {
  if (metric === 'success') return 'Success ↑'
  if (metric === 'relativeSoc') return 'Relative SoC ↓'
  return 'Rejected moves ↓'
}

// Figure 4 compares the rightmost point to the best learned baseline for each metric.
function endpointComparison(family: ResultFamily, metric: ResultMetricKey) {
  const baselines: number[] = []
  let evo: number | undefined
  for (const series of family.series) {
    const point = series.points.at(-1)
    if (!point || point.agentCount !== family.agentCounts.at(-1)) continue
    const value = metricFor(point, metric)?.value
    if (value == null) continue
    if (series.methodId === 'evolved2') evo = value
    else if (series.methodId !== 'lacam3_30s_seed0') baselines.push(value)
  }
  if (evo === undefined || !baselines.length) return null
  const success = metric === 'success'
  const difference = success ? evo - Math.max(...baselines) : evo / Math.min(...baselines) - 1
  const rounded = Math.round(difference * 100)
  return { value: evo, label: `${rounded > 0 ? '+' : ''}${rounded}${success ? 'pp' : '%'}` }
}

function ResultChartComponent({
  bundle,
  family,
  metric,
  layout = 'focused',
  animate,
  highlightedMethod: sharedHighlight,
  pinnedMethod,
  onMethodHover: onSharedHover,
  selectedAgents,
  onSelectAgents,
}: ChartProps) {
  const clipId = useId().replace(/:/g, '')
  const bandClipId = useId().replace(/:/g, '')
  const [hover, setHover] = useState<ResultHover | null>(null)
  // In the overview only the legend changes all 18 plots at once.
  const [localMethod, setLocalMethod] = useState<string | null>(null)
  const highlightedMethod = sharedHighlight ?? localMethod
  const onMethodHover = onSharedHover ?? setLocalMethod

  useEffect(() => {
    if (hover && highlightedMethod !== null && highlightedMethod !== hover.methodId) setHover(null)
  }, [hover, highlightedMethod])
  const paper = layout === 'paper'
  const geometry: Geometry = paper
    ? { width: 194, height: 150, left: 32, right: 6, top: 5, bottom: 26 }
    : { width: 340, height: 200, left: 44, right: 14, top: 14, bottom: 42 }
  const plotWidth = geometry.width - geometry.left - geometry.right
  const plotHeight = geometry.height - geometry.top - geometry.bottom
  const xDomain: [number, number] = [family.agentCounts[0], family.agentCounts[family.agentCounts.length - 1]]
  const yDomain: [number, number] = metric === 'success'
    ? [0, 1]
    : metric === 'relativeSoc'
      ? family.relativeSocDomain
      : family.collisionDomain
  // Keep the entire marker inside the rounded plot, including at 0% and 100%.
  const inset = paper ? 7 : 10
  const xRange: [number, number] = [geometry.left + inset, geometry.left + plotWidth - inset]
  const yRange: [number, number] = [geometry.top + plotHeight - inset, geometry.top + inset]
  const x = (value: number) => linear(value, xDomain, xRange)
  const y = (value: number) => metric === 'collisions'
    ? logarithmic(value, yDomain, yRange)
    : linear(value, yDomain, yRange)
  const comparison = paper ? endpointComparison(family, metric) : null
  const endpointY = comparison ? y(comparison.value) : 0
  // Leave room for the label below rising curves and above the SoC reference line.
  const labelY = metric === 'success' ? endpointY + 15
    : metric === 'collisions' ? endpointY + 27
    : endpointY > yRange[0] - 22 ? endpointY - 26 : Math.min(endpointY + 40, yRange[0] - 6)
  const mapWidth = Math.min(60, plotHeight * 0.48 * family.mapPreview.width / family.mapPreview.height)
  const mapHeight = mapWidth * family.mapPreview.height / family.mapPreview.width
  const yTicks = chartTicks(metric, yDomain, paper)
  const xStep = Math.ceil(family.agentCounts.length / 6)
  const xTicks = family.agentCounts.filter((count, index, counts) => {
    if (index === 0 || index === counts.length - 1) return true
    if (paper) return index % 2 === 0 || x(count) - x(counts[index - 1]) >= 18
    return index % xStep === 0
  })
  const methods = new Map(bundle.methods.map((method) => [method.id, method]))

  const seriesWithData = family.series.filter(series =>
    (!pinnedMethod || pinnedMethod === series.methodId) && series.points.some(point => metricFor(point, metric)),
  )
  const firstPoint = seriesWithData[0]?.points.find(point => metricFor(point, metric))

  function linePath(points: ResultPoint[]) {
    return points.map((point, index) => {
      const value = metricFor(point, metric)?.value as number
      return `${index === 0 ? 'M' : 'L'}${x(point.agentCount)},${y(value)}`
    }).join(' ')
  }

  function bandPath(points: ResultPoint[]) {
    const bounded = points.filter((point) => {
      const value = metricFor(point, metric)
      return value?.low !== null && value?.high !== null
    })
    if (!bounded.length) return ''
    const upper = bounded.map((point, index) => {
      const value = metricFor(point, metric)
      return `${index === 0 ? 'M' : 'L'}${x(point.agentCount)},${y(value?.high as number)}`
    }).join(' ')
    const lower = [...bounded].reverse().map((point) => {
      const value = metricFor(point, metric)
      return `L${x(point.agentCount)},${y(value?.low as number)}`
    }).join(' ')
    return `${upper} ${lower} Z`
  }

  function showPoint(method: ResultMethod, point: ResultPoint) {
    const value = metricFor(point, metric)
    if (!value) return
    setHover((current) => {
      if (current?.methodId === method.id && current.point.agentCount === point.agentCount && current.metric === metric) {
        return current
      }
      return { familyId: family.id, methodId: method.id, metric, point, x: x(point.agentCount), y: y(value.value) }
    })
    onMethodHover(method.id)
  }

  function clearPointerInteraction() {
    setHover(null)
    onMethodHover(null)
  }

  function handlePointerInteraction(event: ReactPointerEvent<SVGRectElement>) {
    const svg = event.currentTarget.ownerSVGElement
    if (!svg) return
    const bounds = svg.getBoundingClientRect()
    const pointerX = ((event.clientX - bounds.left) * geometry.width) / bounds.width
    const pointerY = ((event.clientY - bounds.top) * geometry.height) / bounds.height
    const eligibleSeries = pinnedMethod
      ? family.series.filter((series) => series.methodId === pinnedMethod)
      : family.series

    let nearestPoint: { method: ResultMethod; point: ResultPoint; distance: number } | null = null
    let nearestLine: { method: ResultMethod; distance: number } | null = null

    // When points overlap, hit the topmost visible marker first.
    for (let i = eligibleSeries.length - 1; i >= 0; i--) {
      const series = eligibleSeries[i]
      const method = methods.get(series.methodId)
      if (!method) continue
      for (const point of series.points) {
        const value = metricFor(point, metric)
        if (!value) continue
        const distance = Math.hypot(pointerX - x(point.agentCount), pointerY - y(value.value))
        const replacesNearest = !nearestPoint
          || distance < nearestPoint.distance - 0.25
          || (Math.abs(distance - nearestPoint.distance) <= 0.25 && method.id === highlightedMethod)
        if (replacesNearest) nearestPoint = { method, point, distance }
      }

      for (const segment of contiguousSegments(series.points, metric)) {
        for (let index = 1; index < segment.length; index += 1) {
          const from = segment[index - 1]
          const to = segment[index]
          const fromValue = metricFor(from, metric)
          const toValue = metricFor(to, metric)
          if (!fromValue || !toValue) continue
          const distance = distanceToSegment(
            pointerX,
            pointerY,
            x(from.agentCount),
            y(fromValue.value),
            x(to.agentCount),
            y(toValue.value),
          )
          const replacesNearest = !nearestLine
            || distance < nearestLine.distance - 0.25
            || (Math.abs(distance - nearestLine.distance) <= 0.25 && method.id === highlightedMethod)
          if (replacesNearest) nearestLine = { method, distance }
        }
      }
    }

    if (nearestPoint && nearestPoint.distance <= (paper ? 12 : 17)) {
      showPoint(nearestPoint.method, nearestPoint.point)
      return
    }

    setHover(null)
    if (nearestLine && nearestLine.distance <= (paper ? 7 : 9)) {
      onMethodHover(nearestLine.method.id)
    } else {
      onMethodHover(null)
    }
  }

  return (
    <div className={`result-chart-wrap${paper ? ' is-compact' : ' is-focused'}`}>
      <svg
        className={`result-chart${animate ? ' is-animated' : ''}`}
        viewBox={`0 0 ${geometry.width} ${geometry.height}`}
        role="group"
        aria-label={`${family.label} ${metricLabel(metric)} by number of agents`}
      >
        <defs>
          <clipPath id={clipId}>
            <rect x={geometry.left} y={geometry.top} width={plotWidth} height={plotHeight} rx={paper ? 8 : 12} />
          </clipPath>
          <clipPath id={bandClipId}>
            <rect
              className="result-band-reveal"
              x={geometry.left}
              y={geometry.top}
              width={plotWidth}
              height={plotHeight}
            />
          </clipPath>
        </defs>
        <rect
          className="result-chart-background"
          x={geometry.left}
          y={geometry.top}
          width={plotWidth}
          height={plotHeight}
          rx={paper ? 8 : 12}
          fill={bundle.style.axesBackground}
          stroke={bundle.style.border}
        />
        <g className="result-grid" clipPath={`url(#${clipId})`}>
          {yTicks.map((tick) => (
            <line key={`y-${tick}`} x1={geometry.left} x2={geometry.left + plotWidth} y1={y(tick)} y2={y(tick)} stroke={bundle.style.grid} />
          ))}
          {(paper ? family.agentCounts : xTicks).map((tick) => (
            <line key={`x-${tick}`} y1={geometry.top} y2={geometry.top + plotHeight} x1={x(tick)} x2={x(tick)} stroke={bundle.style.grid} />
          ))}
          {metric === 'relativeSoc' && <line className="soc-reference" x1={geometry.left} x2={geometry.left + plotWidth} y1={y(1)} y2={y(1)} />}
        </g>
        <g className="result-ticks" aria-hidden="true">
          {yTicks.map((tick) => (
            <text className="result-y-tick" key={`yl-${tick}`} x={geometry.left - (paper ? 5 : 7)} y={y(tick) + 3} textAnchor="end">{formatTick(tick, metric, yDomain)}</text>
          ))}
          {xTicks.map((tick) => paper ? (
            <text key={tick} transform={`translate(${x(tick) + 3} ${geometry.top + plotHeight + 9}) rotate(-42)`} textAnchor="end">{tick}</text>
          ) : (
            <text key={tick} x={x(tick)} y={geometry.top + plotHeight + 17} textAnchor="middle">{tick}</text>
          ))}
          {!paper && <text className="result-x-label" x={geometry.left + plotWidth / 2} y={geometry.height - 8} textAnchor="middle">Number of Agents</text>}
        </g>
        <g clipPath={`url(#${clipId})`}>
          {paper && metric === 'relativeSoc' && (
            <image href={publicUrl(family.mapPreview.src)} x={geometry.left + 1} y={geometry.top + 1}
              width={mapWidth} height={mapHeight} aria-hidden="true" />
          )}
          {selectedAgents && (
            <line x1={x(selectedAgents)} x2={x(selectedAgents)} y1={geometry.top} y2={geometry.top + plotHeight}
              stroke="var(--purple)" strokeDasharray="3 3" opacity=".55" />
          )}
          {family.series.map((series, seriesIndex) => {
            const method = methods.get(series.methodId)
            if (!method) return null
            const segments = contiguousSegments(series.points, metric)
            const muted = highlightedMethod !== null && highlightedMethod !== method.id
            const emphasized = highlightedMethod === method.id
            return (
              <g
                className={`result-series${muted ? ' is-muted' : ''}${emphasized ? ' is-emphasized' : ''}`}
                key={method.id}
                style={{
                  '--series-index': seriesIndex,
                  '--band-opacity': method.highlight ? 0.09 : 0.065,
                } as CSSProperties}
              >
                <g clipPath={`url(#${bandClipId})`}>
                  {segments.map((segment, index) => (
                    <path
                      className="result-band"
                      key={`band-${index}`}
                      d={bandPath(segment)}
                      fill={method.band ?? method.color}
                    />
                  ))}
                </g>
                {segments.map((segment, index) => (
                  <g key={`line-${index}`}>
                    {method.highlight && <path className="result-line result-line-core" pathLength={1} d={linePath(segment)} stroke={method.color} />}
                    <path
                      className={`result-line${method.highlight ? ' result-line-highlight' : ''}`}
                      pathLength={1}
                      d={linePath(segment)}
                      stroke={method.highlight ?? method.color}
                    />
                  </g>
                ))}
                {series.points.map((point, pointIndex) => {
                  const value = metricFor(point, metric)
                  if (!value) return null
                  return (
                    <g
                      className="result-point"
                      key={point.agentCount}
                      role="button"
                      tabIndex={point === firstPoint ? 0 : -1}
                      data-method={method.id}
                      data-agents={point.agentCount}
                      aria-label={`${method.label}, ${point.agentCount} agents, ${formatValue(value.value, metric)}. Arrow keys move between points. Enter selects.`}
                      style={{ '--point-index': pointIndex } as CSSProperties}
                      onFocus={() => showPoint(method, point)}
                      onBlur={() => {
                        setHover(null)
                        onMethodHover(null)
                      }}
                      onKeyDown={(event) => {
                        if (event.key === 'Enter' || event.key === ' ') {
                          event.preventDefault()
                          onSelectAgents?.(point.agentCount)
                          return
                        }
                        if (!event.key.startsWith('Arrow')) return
                        event.stopPropagation()
                        event.preventDefault()
                        const horizontal = event.key === 'ArrowRight' || event.key === 'ArrowLeft'
                        const delta = event.key === 'ArrowRight' || event.key === 'ArrowDown' ? 1 : -1
                        const axis = horizontal ? 'method' : 'agents'
                        const current = event.currentTarget
                        const points = Array.from(current.ownerSVGElement!.querySelectorAll<SVGGElement>(
                          `[data-${axis}="${current.dataset[axis]}"]`,
                        )).filter(item => !pinnedMethod || item.dataset.method === pinnedMethod)
                        points[points.indexOf(current) + delta]?.focus({ preventScroll: true })
                      }}
                    >
                      <circle className="result-point-hit" cx={x(point.agentCount)} cy={y(value.value)} r={paper ? 9 : 12} />
                      <Marker
                        marker={method.marker}
                        x={x(point.agentCount)}
                        y={y(value.value)}
                        color={method.color}
                        highlight={method.highlight}
                        compact={paper}
                      />
                    </g>
                  )
                })}
              </g>
            )
          })}
        </g>
        {comparison && !highlightedMethod && (
          <text className="paper-comparison" textAnchor="end" x={geometry.left + plotWidth - 4}
            y={labelY}>
            {comparison.label}
          </text>
        )}
        <rect
          className="result-interaction-surface"
          x={geometry.left}
          y={geometry.top}
          width={plotWidth}
          height={plotHeight}
          rx={paper ? 8 : 12}
          aria-hidden="true"
          onPointerMove={handlePointerInteraction}
          onPointerDown={handlePointerInteraction}
          onPointerLeave={clearPointerInteraction}
          onClick={event => {
            const bounds = event.currentTarget.ownerSVGElement!.getBoundingClientRect()
            const pos = (event.clientX - bounds.left) * geometry.width / bounds.width
            const closest = family.agentCounts.reduce((a, b) => Math.abs(x(a) - pos) <= Math.abs(x(b) - pos) ? a : b)
            onSelectAgents?.(closest)
          }}
        />
      </svg>
      {hover && (() => {
        const method = methods.get(hover.methodId)
        const value = metricFor(hover.point, metric)
        if (!method || !value) return null
        const interval = value.low !== null && value.high !== null
          ? `${formatValue(value.low, metric)}–${formatValue(value.high, metric)}`
          : 'not available'
        const count = metric === 'success'
          ? `${hover.point.success.successCount}/${hover.point.scenarioCount} solved`
          : metric === 'relativeSoc'
            ? `${hover.point.relativeSoc?.jointSuccessCount ?? 0} joint successes`
            : `${hover.point.collisions?.episodeCount ?? 0} evaluated episodes`
        return (
          <div
            className={`result-tooltip${hover.x / geometry.width < 0.28 ? ' is-left' : hover.x / geometry.width > 0.72 ? ' is-right' : ''}`}
            style={{ left: `${(hover.x / geometry.width) * 100}%`, top: `${(hover.y / geometry.height) * 100}%` }}
            role="status"
          >
            <strong>{method.label} · {hover.point.agentCount} agents</strong>
            <span>{formatValue(value.value, metric)} <small>{interval}</small></span>
            <em>{count}</em>
          </div>
        )
      })()}
    </div>
  )
}

function chartPropsAreEqual(previous: ChartProps, next: ChartProps) {
  return previous.bundle === next.bundle
    && previous.family === next.family
    && previous.metric === next.metric
    && previous.selectedAgents === next.selectedAgents
    && previous.onSelectAgents === next.onSelectAgents
    && previous.layout === next.layout
    && previous.animate === next.animate
    && previous.highlightedMethod === next.highlightedMethod
    && previous.pinnedMethod === next.pinnedMethod
    && previous.onMethodHover === next.onMethodHover
}

export const ResultChart = memo(ResultChartComponent, chartPropsAreEqual)
