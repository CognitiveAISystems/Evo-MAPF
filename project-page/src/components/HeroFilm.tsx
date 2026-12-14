import { Maximize, Minimize, Pause, Play, RotateCcw } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useFullscreen, useInViewOnce } from '../hooks/useViewportMotion'
import { publicUrl } from '../lib/publicUrl'

const film = publicUrl('assets/brand/evo-mapf-v17.mp4')
const poster = publicUrl('assets/brand/evo-mapf-v17.webp')
const duration = 27

type Playback = 'auto' | 'manual' | 'paused' | 'ended' | 'error'

function saveDataEnabled() {
  const { connection } = navigator as Navigator & { connection?: { saveData?: boolean } }
  return connection?.saveData || window.matchMedia('(prefers-reduced-data: reduce)').matches
}

function formatTime(seconds: number) {
  return `0:${String(Math.floor(seconds)).padStart(2, '0')}`
}

export function HeroFilm() {
  const container = useRef<HTMLElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const fallback = useRef<HTMLVideoElement>(null)
  const { ref, isVisible, reducedMotion } = useInViewOnce<HTMLDivElement>({
    threshold: 0.5,
    rootMargin: '0px',
  })
  const [playback, setPlayback] = useState<Playback>('auto')
  const [surface, setSurface] = useState<'poster' | 'canvas' | 'video'>('poster')
  const { fullscreen, toggleFullscreen } = useFullscreen(container)
  const [tabVisible, setTabVisible] = useState(!document.hidden)
  const [seconds, setSeconds] = useState(0)
  const progress = useRef<HTMLProgressElement>(null)
  const time = useRef(0)
  const renderer = useRef<((seconds: number) => void) | null>(null)
  const wantsPlay = playback === 'manual' || (playback === 'auto' && !reducedMotion && !saveDataEnabled())
  const playing = wantsPlay && tabVisible && (isVisible || fullscreen)
  const useVideo = surface === 'video'

  useEffect(() => {
    const onVisibility = () => setTabVisible(!document.hidden)
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [])

  function updateTime(value: number) {
    if (Math.floor(time.current) !== Math.floor(value)) setSeconds(Math.floor(value))
    time.current = value
    if (progress.current) progress.current.value = value
  }

  useEffect(() => {
    if (!playing || useVideo) return
    let cancelled = false
    let frame: number

    async function animate() {
      if (!renderer.current) {
        const { createOverview } = await import('./hero/overview')
        await Promise.all([600, 700, 800].map((weight) => document.fonts.load(`${weight} 80px Inter`)))
        if (cancelled) return
        const context = canvas.current?.getContext('2d')
        if (!context) throw new Error('Canvas unavailable')
        renderer.current = createOverview(context)
      }

      const draw = renderer.current
      const start = performance.now() - time.current * 1000
      function tick(now: number) {
        const elapsed = Math.min(duration, Math.max(time.current, (now - start) / 1000))
        try {
          draw(elapsed)
        } catch {
          setSurface('video')
          return
        }
        updateTime(elapsed)
        if (elapsed < duration) frame = requestAnimationFrame(tick)
        else setPlayback('ended')
      }
      setSurface('canvas')
      tick(performance.now())
    }

    animate().catch(() => {
      if (!cancelled) setSurface('video')
    })
    return () => {
      cancelled = true
      cancelAnimationFrame(frame)
    }
  }, [playing, useVideo])

  useEffect(() => {
    const video = fallback.current
    if (!video) return
    if (!playing) {
      video.pause()
      return
    }
    if (!video.src || video.error) video.src = film
    video.play().catch((error: DOMException) => {
      if (error.name !== 'AbortError') setPlayback(video.error ? 'error' : 'paused')
    })
  }, [playing, useVideo])

  function togglePlayback() {
    if (playing) {
      setPlayback('paused')
      return
    }
    if (playback === 'ended' || playback === 'error') {
      updateTime(0)
      if (fallback.current) fallback.current.currentTime = 0
    }
    if (!isVisible) ref.current?.scrollIntoView({ block: 'center' })
    setPlayback('manual')
  }

  const ended = playback === 'ended'
  const failed = playback === 'error'
  const action = failed ? 'Retry' : ended ? 'Replay' : playing ? 'Pause' : 'Play'
  const Icon = failed || ended ? RotateCcw : playing ? Pause : Play
  const screenLabel = fullscreen ? 'Exit fullscreen' : 'Enter fullscreen'

  return (
    <figure
      className="research-hero-evidence"
      ref={container}
      data-fullscreen={fullscreen}
      aria-label="Evo-MAPF overview"
      aria-describedby="hero-film-description"
    >
      <div className="hero-film-stage" ref={ref} aria-hidden="true">
        <img
          src={poster}
          width={1080}
          height={1080}
          fetchPriority="high"
          alt=""
          hidden={surface !== 'poster' && !failed}
        />
        {useVideo ? (
          <video
            ref={fallback}
            muted
            playsInline
            preload="none"
            poster={poster}
            hidden={failed}
            onTimeUpdate={(event) => updateTime(event.currentTarget.currentTime)}
            onEnded={() => setPlayback('ended')}
            onError={() => setPlayback('error')}
          />
        ) : (
          <canvas ref={canvas} width={1080} height={1080} />
        )}
      </div>
      <div className="hero-film-controls">
        <button type="button" aria-label={`${action} overview`} title={action} onClick={togglePlayback}>
          <Icon size={17} aria-hidden="true" />
        </button>
        {failed ? (
          <span role="status">Video unavailable. Try again.</span>
        ) : (
          <>
            <progress ref={progress} aria-label="Overview progress" max={duration} value={seconds} />
            <span aria-hidden="true">
              {formatTime(seconds)} / {formatTime(duration)}
            </span>
          </>
        )}
        <button type="button" aria-label={screenLabel} title={screenLabel} onClick={toggleFullscreen}>
          {fullscreen ? <Minimize size={17} /> : <Maximize size={17} />}
        </button>
      </div>
      <figcaption className="sr-only" id="hero-film-description">
        An LLM edits map generators to create bottlenecks. Expert routes for 32 agents guide fine-tuning.
        Validation path cost falls by 23.6%. One agent steps aside to let another pass in a narrow aisle. In
        Dense Warehouse, all 128 agents reach their goals in 13 of 32 trials with LC-MAPF and 31 with
        Evo-MAPF.
      </figcaption>
    </figure>
  )
}
