import { Link2, Maximize2, Minimize2, Minus, Pause, Play, Plus, RotateCcw } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { PointerEvent as ReactPointerEvent } from 'react'
import { gunzipSync } from 'fflate'
import { useFullscreen, useInViewOnce } from '../../hooks/useViewportMotion'
import { evidenceNavigationEvent, setEvidenceParameter, useEvidenceLocation } from '../../lib/evidenceLocation'
import { publicUrl } from '../../lib/publicUrl'
import { EpisodeCanvas } from './EpisodeCanvas'
import { canvasPointToMap } from './geometry'
import type { EpisodeMapCrop } from './geometry'
import type { EpisodeIndex, EpisodeIndexItem, EpisodePolicy, EpisodeRole, EpisodeTrace } from './types'
import './replay.css'

const urlFor = publicUrl
const defaultEpisodeId = 'dense-warehouse-128-s0'
const replayAnchor = '#policy-evidence'
const initialTransport = { playhead: 0, playing: false }
const episodeRoles: EpisodeRole[] = ['held-out-test', 'evolved-training']
type PolicyKey = 'base' | 'evolved'

function roleLabel(role: EpisodeRole) {
  return role === 'held-out-test' ? 'Held-out test' : 'Evolved training map'
}

function statusLabel(policy: EpisodePolicy, frame: number) {
  if (frame < policy.positions.length - 1) return null
  if (policy.summary.success) return 'Success'
  if (policy.summary.wallTimeout) return 'Timed out'
  if (policy.summary.horizonExhausted) return 'Horizon reached'
  return 'Incomplete'
}

function formatInteger(value: number) {
  return new Intl.NumberFormat('en-US').format(value)
}

function MetricStrip({ policy, frame, agents }: { policy: EpisodePolicy; frame: number; agents: number }) {
  const index = Math.min(frame, policy.timeline.atGoal.length - 1)
  return (
    <dl className="episode-metrics">
      <div>
        <dt>At goal</dt>
        <dd>{policy.timeline.atGoal[index]}<span>/{agents}</span></dd>
      </div>
      <div>
        <dt>SoC accrued</dt>
        <dd>{formatInteger(policy.timeline.socAccrued[index])}</dd>
      </div>
      <div>
        <dt>Rejected proposals</dt>
        <dd>{formatInteger(policy.timeline.rejectedConflicts[index])}</dd>
      </div>
    </dl>
  )
}

function PolicyPanel({
  trace,
  policy,
  frame,
  progress,
  tone,
  crop,
  panning,
  showZoomControls,
  canZoomIn,
  canZoomOut,
  onPointerDown,
  onPointerMove,
  onPointerUp,
  onPointerCancel,
  onPointerLeave,
  onDoubleClick,
  onResetView,
  onZoomIn,
  onZoomOut,
}: {
  trace: EpisodeTrace
  policy: EpisodePolicy
  frame: number
  progress: number
  tone: PolicyKey
  crop: EpisodeMapCrop | null
  panning: boolean
  showZoomControls: boolean
  canZoomIn: boolean
  canZoomOut: boolean
  onPointerDown: (event: ReactPointerEvent<HTMLDivElement>) => void
  onPointerMove: (event: ReactPointerEvent<HTMLDivElement>) => void
  onPointerUp: (event: ReactPointerEvent<HTMLDivElement>) => void
  onPointerCancel: (event: ReactPointerEvent<HTMLDivElement>) => void
  onPointerLeave: (event: ReactPointerEvent<HTMLDivElement>) => void
  onDoubleClick: () => void
  onResetView: () => void
  onZoomIn: () => void
  onZoomOut: () => void
}) {
  const policyFrame = Math.min(frame, policy.positions.length - 1)
  const rejectedByFrame = useMemo(
    () => new Map(policy.timeline.rejectedEvents),
    [policy.timeline.rejectedEvents],
  )
  const rejected = useMemo(
    () => new Set(rejectedByFrame.get(policyFrame) ?? []),
    [policyFrame, rejectedByFrame],
  )
  const status = statusLabel(policy, policyFrame)
  return (
    <article className={`episode-policy episode-policy-${tone}`}>
      <header>
        <div>
          <span className="episode-policy-mark" aria-hidden="true" />
          <strong>{policy.label}</strong>
        </div>
        {status ? (
          <span className={`episode-status is-${status.toLowerCase().replaceAll(' ', '-')}`}>
            {status} · Step {formatInteger(policy.summary.executedSteps)}
          </span>
        ) : null}
      </header>
      <div
        className={`episode-canvas-wrap${crop ? ' is-zoomed' : ''}${panning ? ' is-panning' : ''}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerCancel}
        onPointerLeave={onPointerLeave}
        onDoubleClick={(event) => {
          event.preventDefault()
          event.stopPropagation()
          onDoubleClick()
        }}
        title={crop ? 'Double-click to reset the map view' : 'Hover for a 2× preview; click or tap to pin it'}
      >
        <EpisodeCanvas
          trace={trace}
          policy={policy}
          frame={policyFrame}
          progress={policyFrame === policy.positions.length - 1 ? 0 : progress}
          rejected={rejected}
          crop={crop}
        />
        {showZoomControls ? (
          <div
            className="episode-map-controls"
            role="group"
            aria-label={`${policy.label} map zoom controls`}
            onPointerDown={(event) => event.stopPropagation()}
            onClick={(event) => event.stopPropagation()}
            onDoubleClick={(event) => event.stopPropagation()}
          >
            <button
              type="button"
              onClick={onResetView}
              aria-label="Show full map"
              title="Show full map"
            >
              <Maximize2 size={17} aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={onZoomIn}
              disabled={!canZoomIn}
              aria-label="Zoom both maps in"
              title="Zoom both maps in"
            >
              <Plus size={18} aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={onZoomOut}
              disabled={!canZoomOut}
              aria-label="Zoom both maps out"
              title="Zoom both maps out"
            >
              <Minus size={18} aria-hidden="true" />
            </button>
          </div>
        ) : null}
      </div>
      <MetricStrip policy={policy} frame={policyFrame} agents={trace.scenario.agentCount} />
    </article>
  )
}

function clamp(value: number, minimum: number, maximum: number) {
  return Math.min(maximum, Math.max(minimum, value))
}

function cropSideLimits(mapWidth: number, mapHeight: number) {
  const maximum = Math.max(mapWidth, mapHeight)
  return {
    minimum: Math.max(4, Math.ceil(maximum / 16)),
    pinnedMaximum: Math.ceil(maximum / 2),
  }
}

function normalizedCrop(
  centerX: number,
  centerY: number,
  requestedSide: number,
  mapWidth: number,
  mapHeight: number,
) {
  const maximum = Math.max(mapWidth, mapHeight)
  const { minimum } = cropSideLimits(mapWidth, mapHeight)
  const side = clamp(Math.ceil(requestedSide), minimum, maximum)
  const x = mapWidth >= side
    ? clamp(Math.round(centerX - side / 2), 0, mapWidth - side)
    : Math.floor((mapWidth - side) / 2)
  const y = mapHeight >= side
    ? clamp(Math.round(centerY - side / 2), 0, mapHeight - side)
    : Math.floor((mapHeight - side) / 2)
  return { x, y, side }
}

function positionedCrop(
  x: number,
  y: number,
  side: number,
  mapWidth: number,
  mapHeight: number,
) {
  return {
    x: mapWidth >= side ? clamp(x, 0, mapWidth - side) : (mapWidth - side) / 2,
    y: mapHeight >= side ? clamp(y, 0, mapHeight - side) : (mapHeight - side) / 2,
    side,
  }
}

async function loadIndex(signal: AbortSignal): Promise<EpisodeIndex> {
  const response = await fetch(urlFor('data/episodes/index.json'), { signal })
  if (!response.ok) throw new Error(`Episode index returned ${response.status}`)
  const value = (await response.json()) as EpisodeIndex
  if (value.schemaVersion !== 1 || !Array.isArray(value.episodes) || value.episodes.length === 0) {
    throw new Error('Unsupported episode index')
  }
  return value
}

async function loadTrace(item: EpisodeIndexItem, signal: AbortSignal): Promise<EpisodeTrace> {
  const response = await fetch(urlFor(item.tracePath), { signal })
  if (!response.ok) throw new Error(`Episode trace returned ${response.status}`)
  const payload = new Uint8Array(await response.arrayBuffer())
  const isGzip = payload[0] === 0x1f && payload[1] === 0x8b
  const decoded = isGzip ? gunzipSync(payload) : payload
  const value = JSON.parse(new TextDecoder().decode(decoded)) as EpisodeTrace
  if (value.schemaVersion !== 1 || value.id !== item.id) throw new Error('Episode trace does not match its index')
  return value
}

function uniqueValues<T>(values: T[]) {
  return [...new Set(values)]
}

function preferSeedZero(items: EpisodeIndexItem[]) {
  return items.find((episode) => episode.scenarioIndex === 0) ?? items[0] ?? null
}

function preferredEpisodeForAgent(items: EpisodeIndexItem[], agentCount: number) {
  return preferSeedZero(items.filter((episode) => episode.agentCount === agentCount))
}

function preferredEpisodeForFamily(episodes: EpisodeIndexItem[], familyId: string) {
  const familyItems = episodes.filter((episode) => episode.familyId === familyId)
  if (!familyItems.length) return null
  const largestAgentCount = Math.max(...familyItems.map((episode) => episode.agentCount))
  return preferredEpisodeForAgent(familyItems, largestAgentCount)
}

function defaultEpisode(episodes: EpisodeIndexItem[]) {
  return episodes.find((episode) => (
    episode.id === defaultEpisodeId
    || (episode.familyId === 'dense_warehouse' && episode.agentCount === 128 && episode.scenarioIndex === 0)
  )) ?? preferredEpisodeForFamily(episodes, 'dense_warehouse') ?? episodes[0] ?? null
}

type ShareStatus = { id: string; status: 'copied' | 'manual' }

function EpisodeFallback({ episode }: { episode: EpisodeIndexItem }) {
  return (
    <div className="episode-media-fallback">
      {episode.fallbackVideo ? (
        <video controls playsInline preload="none" poster={urlFor(episode.fallbackPoster)}>
          <source src={urlFor(episode.fallbackVideo)} type="video/mp4" />
        </video>
      ) : (
        <img src={urlFor(episode.fallbackPoster)} alt="Static aggregate Evo-MAPF evaluation results" />
      )}
    </div>
  )
}

export function EpisodePlayer() {
  const location = useEvidenceLocation()
  const [canvasSupported] = useState(() => Boolean(document.createElement('canvas').getContext('2d')))
  const [index, setIndex] = useState<EpisodeIndex | null>(null)
  const [indexFailed, setIndexFailed] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const [speed, setSpeed] = useState(1)
  const [share, setShare] = useState<ShareStatus | null>(null)
  const cache = useRef(new Map<string, EpisodeTrace>())

  useEffect(() => {
    const controller = new AbortController()
    loadIndex(controller.signal)
      .then((value) => {
        if (!controller.signal.aborted) setIndex(value)
      })
      .catch(() => {
        if (!controller.signal.aborted) setIndexFailed(true)
      })
    return () => controller.abort()
  }, [attempt])

  const requestedId = location.searchParams.get('episode')
  const requested = index?.episodes.find((episode) => episode.id === requestedId)
  const selected = requested ?? (index ? defaultEpisode(index.episodes) : null)

  if (!index || !selected) {
    return (
      <div className="native-episode-player is-loading">
        <p role="status">
          {indexFailed ? 'The replay catalogue could not be loaded.' : 'Loading recorded policy evidence…'}
        </p>
        {indexFailed ? (
          <button
            className="episode-secondary-button"
            type="button"
            onClick={() => {
              setIndexFailed(false)
              setAttempt((value) => value + 1)
            }}
          >
            Retry
          </button>
        ) : null}
      </div>
    )
  }

  const familyItems = index.episodes.filter((episode) => episode.familyId === selected.familyId)
  const agentCounts = uniqueValues(familyItems.map((episode) => episode.agentCount))
  const scenarioItems = familyItems.filter((episode) => episode.agentCount === selected.agentCount)
  const replayUrl = new URL(location.pathname, location.origin)
  replayUrl.searchParams.set('episode', selected.id)
  replayUrl.hash = replayAnchor
  const currentShare = share?.id === selected.id ? share.status : null

  function selectEpisode(episode: EpisodeIndexItem) {
    setShare(null)
    setEvidenceParameter('episode', episode.id, { hash: replayAnchor })
  }

  async function copyReplayLink(id: string) {
    try {
      await navigator.clipboard.writeText(replayUrl.href)
      setShare({ id, status: 'copied' })
    } catch {
      setShare({ id, status: 'manual' })
    }
  }

  return (
    <div className="native-episode-player">
      <div className="episode-toolbar">
        <div className="episode-identity">
          <span className={`episode-role is-${selected.role}`}>{roleLabel(selected.role)}</span>
          <strong>{selected.label}</strong>
          <small>{selected.agentCount} agents · {selected.width} × {selected.height} grid</small>
        </div>

        <div className="episode-selectors" role="group" aria-label="Recorded episode selection">
          <label>
            <span>Map</span>
            <select
              aria-label="Map"
              value={selected.familyId}
              onChange={(event) => {
                const next = preferredEpisodeForFamily(index.episodes, event.target.value)
                if (next) selectEpisode(next)
              }}
            >
              {episodeRoles.map((role) => (
                <optgroup key={role} label={role === 'held-out-test' ? 'Held-out tests' : 'Evolved training'}>
                  {uniqueValues(
                    index.episodes.filter((episode) => episode.role === role).map((episode) => episode.familyId),
                  ).map((familyId) => {
                    const family = index.episodes.find((episode) => episode.familyId === familyId)!
                    return <option key={familyId} value={familyId}>{family.label}</option>
                  })}
                </optgroup>
              ))}
            </select>
          </label>
          <label>
            <span>Agents</span>
            <select
              aria-label="Agents"
              value={selected.agentCount}
              onChange={(event) => {
                const next = preferredEpisodeForAgent(familyItems, Number(event.target.value))
                if (next) selectEpisode(next)
              }}
            >
              {agentCounts.map((count) => <option key={count} value={count}>{count}</option>)}
            </select>
          </label>
          <label>
            <span>Seed</span>
            <select
              aria-label="Seed"
              value={selected.id}
              onChange={(event) => {
                const next = scenarioItems.find((episode) => episode.id === event.target.value)
                if (next) selectEpisode(next)
              }}
            >
              {scenarioItems.map((episode) => (
                <option key={episode.id} value={episode.id}>{episode.scenarioIndex ?? 0}</option>
              ))}
            </select>
          </label>
        </div>

        <button
          type="button"
          className="episode-secondary-button episode-share"
          onClick={() => { void copyReplayLink(selected.id) }}
        >
          <Link2 size={17} aria-hidden="true" />
          Copy replay link
        </button>
      </div>

      {requestedId && !requested ? (
        <p className="episode-message" role="status">This replay link is unavailable. Showing the default comparison.</p>
      ) : null}
      <div className={currentShare ? 'episode-share-feedback' : 'sr-only'} role="status">
        {currentShare === 'copied' ? 'Replay link copied.' : null}
        {currentShare === 'manual' ? 'Select and copy the replay link below.' : null}
      </div>
      {currentShare === 'manual' ? (
        <input
          className="episode-share-url"
          aria-label="Replay link"
          value={replayUrl.href}
          readOnly
          onFocus={(event) => event.currentTarget.select()}
        />
      ) : null}

      {canvasSupported ? (
        <EpisodeComparison
          key={selected.id}
          episode={selected}
          cache={cache.current}
          speed={speed}
          onSpeedChange={setSpeed}
        />
      ) : (
        <EpisodeFallback episode={selected} />
      )}

      <p className="episode-note">
        This replay shows one recorded scenario. An outline marks an agent whose move was rejected at that step.
      </p>
    </div>
  )
}

function EpisodeComparison({
  episode,
  cache,
  speed,
  onSpeedChange,
}: {
  episode: EpisodeIndexItem
  cache: Map<string, EpisodeTrace>
  speed: number
  onSpeedChange: (value: number) => void
}) {
  const { ref, isVisible, reducedMotion } = useInViewOnce<HTMLDivElement>({ rootMargin: '0px' })
  const { fullscreen, toggleFullscreen } = useFullscreen(ref)
  const [trace, setTrace] = useState(() => cache.get(episode.id) ?? null)
  const [traceFailed, setTraceFailed] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const [{ playhead, playing }, setTransport] = useState(initialTransport)
  const [hoverCrop, setHoverCrop] = useState<EpisodeMapCrop | null>(null)
  const [lockedCrop, setLockedCrop] = useState<EpisodeMapCrop | null>(null)
  const [panning, setPanning] = useState(false)
  const hoverTimer = useRef<number | null>(null)
  const hoverFrame = useRef<number | null>(null)
  const hoverPoint = useRef<{ element: HTMLDivElement; clientX: number; clientY: number } | null>(null)
  const drag = useRef<{
    pointerId: number
    startClientX: number
    startClientY: number
    startMapX: number
    startMapY: number
    baseCrop: EpisodeMapCrop
    selectOnRelease: boolean
    dragging: boolean
  } | null>(null)

  const clearTransientCrop = useCallback(() => {
    if (hoverTimer.current !== null) window.clearTimeout(hoverTimer.current)
    if (hoverFrame.current !== null) window.cancelAnimationFrame(hoverFrame.current)
    hoverTimer.current = null
    hoverFrame.current = null
    hoverPoint.current = null
    setHoverCrop(null)
  }, [])

  useEffect(() => () => clearTransientCrop(), [clearTransientCrop])

  useEffect(() => {
    if (cache.has(episode.id)) return
    const controller = new AbortController()
    loadTrace(episode, controller.signal)
      .then((value) => {
        if (controller.signal.aborted) return
        cache.set(episode.id, value)
        setTrace(value)
      })
      .catch(() => {
        if (!controller.signal.aborted) setTraceFailed(true)
      })
    return () => controller.abort()
  }, [attempt, cache, episode])

  const maxFrame = trace
    ? Math.max(trace.policies.base.positions.length, trace.policies.evolved.positions.length) - 1
    : 0
  const stepsPerSecond = Math.max(15, maxFrame / 18)

  useEffect(() => {
    if (!isVisible) {
      setTransport((current) => current.playing ? { ...current, playing: false } : current)
    }
  }, [isVisible])

  useEffect(() => {
    if (!playing) return
    let handle = 0
    let previous = performance.now()
    const tick = (now: number) => {
      const delta = Math.min(100, now - previous)
      previous = now
      setTransport((current) => {
        if (!current.playing) return current
        const next = Math.min(maxFrame, current.playhead + delta * stepsPerSecond * speed / 1000)
        return { playhead: next, playing: next < maxFrame }
      })
      handle = window.requestAnimationFrame(tick)
    }
    handle = window.requestAnimationFrame(tick)
    return () => window.cancelAnimationFrame(handle)
  }, [maxFrame, playing, speed, stepsPerSecond])

  const frame = Math.min(maxFrame, Math.floor(playhead))
  const progress = reducedMotion ? 0 : playhead - frame
  const activeCrop = lockedCrop ?? hoverCrop
  const cropLimits = trace ? cropSideLimits(trace.scenario.width, trace.scenario.height) : null
  const canZoomIn = Boolean(lockedCrop && cropLimits && lockedCrop.side > cropLimits.minimum)
  const canZoomOut = Boolean(lockedCrop && cropLimits && lockedCrop.side < cropLimits.pinnedMaximum)

  const mapPointFor = useCallback((
    element: HTMLDivElement,
    clientX: number,
    clientY: number,
    baseCrop: EpisodeMapCrop | null,
  ) => {
    if (!trace) return null
    const bounds = element.getBoundingClientRect()
    return canvasPointToMap(
      clientX - bounds.left,
      clientY - bounds.top,
      bounds.width,
      bounds.height,
      trace.scenario.width,
      trace.scenario.height,
      baseCrop,
    )
  }, [trace])

  const cropAt = useCallback((x: number, y: number, side: number) => {
    if (!trace) return null
    return normalizedCrop(x, y, side, trace.scenario.width, trace.scenario.height)
  }, [trace])

  const applyHoverPoint = useCallback(() => {
    hoverFrame.current = null
    const pending = hoverPoint.current
    if (!pending || !trace || lockedCrop) return
    const point = mapPointFor(pending.element, pending.clientX, pending.clientY, null)
    if (!point) return
    setHoverCrop(normalizedCrop(
      point.x,
      point.y,
      cropSideLimits(trace.scenario.width, trace.scenario.height).pinnedMaximum,
      trace.scenario.width,
      trace.scenario.height,
    ))
  }, [lockedCrop, mapPointFor, trace])

  const scheduleHover = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.pointerType === 'touch' || lockedCrop || !window.matchMedia('(any-hover: hover)').matches) return
    hoverPoint.current = {
      element: event.currentTarget,
      clientX: event.clientX,
      clientY: event.clientY,
    }
    if (!hoverCrop) {
      if (hoverTimer.current !== null) return
      hoverTimer.current = window.setTimeout(() => {
        hoverTimer.current = null
        applyHoverPoint()
      }, 160)
      return
    }
    if (hoverFrame.current === null) hoverFrame.current = window.requestAnimationFrame(applyHoverPoint)
  }, [applyHoverPoint, hoverCrop, lockedCrop])

  const handlePointerDown = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || !trace) return
    const selectOnRelease = event.pointerType === 'touch' && !lockedCrop
    if (!selectOnRelease) event.preventDefault()
    let baseCrop = lockedCrop ?? hoverCrop
    if (!baseCrop) {
      const fullMapPoint = mapPointFor(event.currentTarget, event.clientX, event.clientY, null)
      if (!fullMapPoint) return
      baseCrop = cropAt(
        fullMapPoint.x,
        fullMapPoint.y,
        cropSideLimits(trace.scenario.width, trace.scenario.height).pinnedMaximum,
      )
    }
    if (!baseCrop) return
    const point = mapPointFor(event.currentTarget, event.clientX, event.clientY, baseCrop)
    if (!point) return
    if (!selectOnRelease) {
      clearTransientCrop()
      setLockedCrop(baseCrop)
    }
    event.currentTarget.setPointerCapture(event.pointerId)
    drag.current = {
      pointerId: event.pointerId,
      startClientX: event.clientX,
      startClientY: event.clientY,
      startMapX: point.x,
      startMapY: point.y,
      baseCrop,
      selectOnRelease,
      dragging: false,
    }
  }, [clearTransientCrop, cropAt, hoverCrop, lockedCrop, mapPointFor, trace])

  const handlePointerMove = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const current = drag.current
    if (!current || current.pointerId !== event.pointerId) {
      scheduleHover(event)
      return
    }
    const distance = Math.hypot(
      event.clientX - current.startClientX,
      event.clientY - current.startClientY,
    )
    if (!current.dragging && distance < 6) return
    current.dragging = true
    if (current.selectOnRelease) return
    setPanning(true)
    const point = mapPointFor(event.currentTarget, event.clientX, event.clientY, current.baseCrop)
    if (!point) return
    if (trace) {
      setLockedCrop(positionedCrop(
        current.baseCrop.x - (point.x - current.startMapX),
        current.baseCrop.y - (point.y - current.startMapY),
        current.baseCrop.side,
        trace.scenario.width,
        trace.scenario.height,
      ))
    }
  }, [mapPointFor, scheduleHover, trace])

  const handlePointerUp = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const current = drag.current
    if (!current || current.pointerId !== event.pointerId) return
    if (current.selectOnRelease && !current.dragging) {
      clearTransientCrop()
      setLockedCrop(current.baseCrop)
    }
    setPanning(false)
    drag.current = null
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId)
    }
  }, [clearTransientCrop])

  const handlePointerCancel = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (drag.current?.pointerId !== event.pointerId) return
    if (!drag.current.selectOnRelease) setLockedCrop(drag.current.baseCrop)
    drag.current = null
    setPanning(false)
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId)
    }
  }, [])

  const handlePointerLeave = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (drag.current?.pointerId === event.pointerId) return
    if (!lockedCrop) clearTransientCrop()
  }, [clearTransientCrop, lockedCrop])

  const resetCrop = useCallback(() => {
    clearTransientCrop()
    setLockedCrop(null)
    setPanning(false)
    drag.current = null
  }, [clearTransientCrop])

  const changeZoom = useCallback((direction: 'in' | 'out') => {
    if (!trace) return
    const limits = cropSideLimits(trace.scenario.width, trace.scenario.height)
    setLockedCrop((current) => {
      if (!current) return current
      const requestedSide = direction === 'in'
        ? Math.max(limits.minimum, Math.round(current.side / 1.5))
        : Math.min(limits.pinnedMaximum, Math.round(current.side * 1.5))
      if (requestedSide === current.side) return current
      return normalizedCrop(
        current.x + current.side / 2,
        current.y + current.side / 2,
        requestedSide,
        trace.scenario.width,
        trace.scenario.height,
      )
    })
  }, [trace])

  useEffect(() => {
    function restartFromLink() {
      const url = new URL(window.location.href)
      if (url.hash === replayAnchor && url.searchParams.get('episode') === episode.id) {
        setTransport(initialTransport)
        resetCrop()
      }
    }

    window.addEventListener(evidenceNavigationEvent, restartFromLink)
    return () => window.removeEventListener(evidenceNavigationEvent, restartFromLink)
  }, [episode.id, resetCrop])

  if (!trace) {
    return (
      <div ref={ref} className="episode-load-state">
        <p role="status">
          {traceFailed ? 'This replay could not be loaded.' : 'Loading recorded policy evidence…'}
        </p>
        {traceFailed ? (
          <>
            <button
              className="episode-secondary-button"
              type="button"
              onClick={() => {
                setTraceFailed(false)
                setAttempt((value) => value + 1)
              }}
            >
              Retry replay
            </button>
            <EpisodeFallback episode={episode} />
          </>
        ) : null}
      </div>
    )
  }

  function toggleZoom() {
    if (lockedCrop) {
      resetCrop()
      return
    }
    if (!trace) return
    clearTransientCrop()
    const { width, height } = trace.scenario
    const { pinnedMaximum } = cropSideLimits(width, height)
    setLockedCrop(normalizedCrop(width / 2, height / 2, pinnedMaximum, width, height))
  }

  return (
    <div ref={ref} className="episode-playback" data-fullscreen={fullscreen}>
      <div className="episode-now-playing">
        <span>{episode.label} · {episode.agentCount} agents · seed {episode.scenarioIndex ?? 0}</span>
        {!fullscreen && (
          <button type="button" onClick={() => document.getElementById('policy-evidence')?.scrollIntoView()}>
            Change ↑
          </button>
        )}
      </div>
      <div className="episode-controls" role="group" aria-label="Synchronized playback">
        <button
          type="button"
          className="episode-play-button"
          disabled={maxFrame === 0}
          onClick={() => {
            setTransport((current) => ({
              playhead: current.playhead >= maxFrame ? 0 : current.playhead,
              playing: !current.playing,
            }))
          }}
          aria-label={playing ? 'Pause episode' : 'Play episode'}
        >
          {playing ? <Pause size={16} aria-hidden="true" /> : <Play size={16} aria-hidden="true" />}
          {playing ? 'Pause' : 'Play'}
        </button>
        <button
          type="button"
          className="episode-icon-button"
          onClick={() => setTransport(initialTransport)}
          aria-label="Reset episode"
          title="Reset episode"
        >
          <RotateCcw size={17} aria-hidden="true" />
        </button>
        <div className="episode-timeline">
          <div className="episode-track">
          {Object.values(trace.policies).map(policy => (
            <i key={policy.id} aria-hidden="true" style={{ left: `${100 * policy.summary.executedSteps / maxFrame}%` }}
              className={policy === trace.policies.evolved ? 'is-evolved' : ''} />
          ))}
          <input
            type="range"
            min="0"
            max={maxFrame}
            step="1"
            value={frame}
            onChange={(event) => setTransport({ playhead: Number(event.target.value), playing: false })}
            aria-label="Episode timestep"
            aria-valuetext={`Step ${frame} of ${maxFrame}`}
          />
          </div>
          <span><span className="episode-step-label">Step </span>{formatInteger(frame)} / {formatInteger(maxFrame)}</span>
        </div>
        <label className="episode-speed">
          <span className="sr-only">Playback speed</span>
          <select
            aria-label="Playback speed"
            value={speed}
            onChange={(event) => onSpeedChange(Number(event.target.value))}
          >
            {[0.5, 1, 2, 4].map((value) => <option key={value} value={value}>{value}×</option>)}
          </select>
        </label>
        <button className="episode-icon-button" type="button" onClick={toggleFullscreen}
          aria-label={fullscreen ? 'Exit comparison fullscreen' : 'Fullscreen comparison'}>
          {fullscreen ? <Minimize2 size={17} /> : <Maximize2 size={17} />}
        </button>
      </div>

      <div className="episode-map-help">
        <button
          className="episode-secondary-button"
          type="button"
          onClick={toggleZoom}
          aria-pressed={Boolean(lockedCrop)}
        >
          <Plus size={16} aria-hidden="true" />
          Zoom both maps
        </button>
        <p className="pointer-hint">{lockedCrop
          ? 'Drag to move · +/− changes zoom · double-click to reset'
          : 'Hover to preview · click to pin · drag to move the 2× lens'}</p>
        <p className="touch-hint">{lockedCrop ? 'Drag to move · double-tap to reset' : 'Tap a map to zoom'}</p>
        <button type="button" className="episode-secondary-button jump-outcome"
          onClick={() => setTransport({ playhead: maxFrame, playing: false })}>
          Jump to outcome
        </button>
      </div>

      <div className="episode-comparison">
        <PolicyPanel
          trace={trace}
          policy={trace.policies.base}
          frame={frame}
          progress={progress}
          tone="base"
          crop={activeCrop}
          panning={panning}
          showZoomControls={Boolean(lockedCrop)}
          canZoomIn={canZoomIn}
          canZoomOut={canZoomOut}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerCancel}
          onPointerLeave={handlePointerLeave}
          onDoubleClick={resetCrop}
          onResetView={resetCrop}
          onZoomIn={() => changeZoom('in')}
          onZoomOut={() => changeZoom('out')}
        />
        <PolicyPanel
          trace={trace}
          policy={trace.policies.evolved}
          frame={frame}
          progress={progress}
          tone="evolved"
          crop={activeCrop}
          panning={panning}
          showZoomControls={Boolean(lockedCrop)}
          canZoomIn={canZoomIn}
          canZoomOut={canZoomOut}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerCancel}
          onPointerLeave={handlePointerLeave}
          onDoubleClick={resetCrop}
          onResetView={resetCrop}
          onZoomIn={() => changeZoom('in')}
          onZoomOut={() => changeZoom('out')}
        />
      </div>
      <div className="episode-outcomes">
        {Object.values(trace.policies).map(policy => (
          <span key={policy.id}>
            <strong>{policy.label}</strong> · {policy.summary.success
              ? `All ${episode.agentCount} arrived in ${formatInteger(policy.summary.executedSteps)} steps`
              : `${policy.timeline.atGoal.at(-1)}/${episode.agentCount} at goal after ${formatInteger(policy.summary.executedSteps)} steps`}
          </span>
        ))}
      </div>
    </div>
  )
}
