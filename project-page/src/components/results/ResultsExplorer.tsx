import { ArrowLeft, ChevronDown, Maximize2, Play } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import { navigateEvidence } from '../../lib/evidenceLocation'
import { publicUrl } from '../../lib/publicUrl'
import { ExactResultsTable } from './ExactResultsTable'
import { ResultChart } from './ResultChart'
import type { ResultFamily, ResultMetricKey, ResultsBundle } from './types'

const fallbackImage = publicUrl('assets/results/main-benchmark-2000.webp')
const fallbackAlt = 'Complete success, relative SoC and rejected moves on the six test maps.'

function MethodLegend({
  bundle,
  highlightedMethod,
  pinnedMethod,
  onMethodPreview,
  onMethodPin,
}: {
  bundle: ResultsBundle
  highlightedMethod: string | null
  pinnedMethod: string | null
  onMethodPreview: (methodId: string | null) => void
  onMethodPin: (methodId: string | null) => void
}) {
  return (
    <div className="results-legend" aria-label="Compared methods">
      {bundle.methods.map((method) => {
        const selected = highlightedMethod === method.id
        const pinned = pinnedMethod === method.id
        const muted = highlightedMethod !== null && !selected
        return (
          <div key={method.id} className={`results-legend-item${muted ? ' is-muted' : ''}`}>
            <button
              type="button"
              className={`${selected ? 'is-active' : ''}${pinned ? ' is-pinned' : ''}${muted ? ' is-muted' : ''}`}
              aria-pressed={pinned}
              onPointerEnter={() => {
                if (!pinnedMethod) onMethodPreview(method.id)
              }}
              onPointerLeave={() => {
                if (!pinnedMethod) onMethodPreview(null)
              }}
              onFocus={() => {
                if (!pinnedMethod) onMethodPreview(method.id)
              }}
              onBlur={() => {
                if (!pinnedMethod) onMethodPreview(null)
              }}
              onClick={() => {
                onMethodPreview(null)
                onMethodPin(pinned ? null : method.id)
              }}
            >
              <i
                className={`results-legend-marker marker-${method.marker}${method.highlight ? ' is-evo' : ''}`}
                style={{ '--marker-color': method.color, '--marker-highlight': method.highlight ?? method.color } as CSSProperties}
              />
              {method.label}
            </button>
          </div>
        )
      })}
    </div>
  )
}

const comparisonIds = ['base_init_800k', 'evolved2']

function ScenarioSummary({ family, agents }: { family: ResultFamily; agents: number }) {
  const rates = comparisonIds.map(id => {
    const point = family.series.find(series => series.methodId === id)?.points.find(p => p.agentCount === agents)
    return point?.success.value.toLocaleString('en-US', { style: 'percent', maximumFractionDigits: 1 })
  })
  if (!rates[0] || !rates[1]) return null

  return (
    <p className="scenario-summary" aria-live="polite">
      <span className="sr-only">Complete success at {agents} agents on {family.label}. </span>
      LC-MAPF&nbsp;<strong>{rates[0]}</strong> → Evo-MAPF&nbsp;<strong>{rates[1]}</strong>
    </p>
  )
}

function ReplayLink({ family, agents }: { family: ResultFamily; agents: number }) {
  const replay = new URL(window.location.href)
  replay.searchParams.set('episode', `${family.id.replaceAll('_', '-')}-${agents}-s0`)
  replay.hash = 'policy-evidence'
  return (
    <a className="scenario-replay" href={replay.href} onClick={event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
      event.preventDefault()
      navigateEvidence(replay.href)
    }}>
      <Play size={14} aria-hidden="true" /> Replay
    </a>
  )
}

const metrics: { metric: ResultMetricKey; className: string; caption: string }[] = [
  { metric: 'success', className: 'focused-metric-success', caption: 'Complete success ↑' },
  { metric: 'relativeSoc', className: 'focused-metric-soc', caption: 'Relative SoC ↓' },
  { metric: 'collisions', className: 'focused-metric-collisions', caption: 'Rejected moves ↓' },
]

function PaperFigure({
  bundle, highlightedMethod, pinnedMethod, onSelectFamily,
}: {
  bundle: ResultsBundle
  highlightedMethod: string | null
  pinnedMethod: string | null
  onSelectFamily: (id: string, agents?: number) => void
}) {
  return (
    <figure className="paper-figure">
      <div className="paper-grid">
        {bundle.families.map(family => (
          <div className="paper-family" key={family.id}>
            <button type="button" className="paper-map" data-family={family.id} onClick={() => onSelectFamily(family.id)}>
              {family.label} <Maximize2 size={12} aria-hidden="true" />
            </button>
            {metrics.map(({ metric, caption }) => (
              <div className="paper-cell" key={metric}>
                <span className="paper-axis" aria-hidden="true">{caption}</span>
                <ResultChart
                  bundle={bundle}
                  family={family}
                  metric={metric}
                  layout="paper"
                  animate={false}
                  highlightedMethod={highlightedMethod}
                  pinnedMethod={pinnedMethod}
                  onSelectAgents={count => onSelectFamily(family.id, count)}
                />
              </div>
            ))}
            <span className="paper-agents">Number of agents</span>
          </div>
        ))}
      </div>
      <figcaption>
        <strong>Purple labels</strong> compare Evo-MAPF with the best other learned policy at each map’s highest
        agent count (pp = percentage points). Select a plot for values and replays.
      </figcaption>
    </figure>
  )
}

function FocusedFamily({
  bundle,
  family,
  agents,
  onAgents,
  highlightedMethod,
  pinnedMethod,
  onMethodHover,
}: {
  bundle: ResultsBundle
  family: ResultFamily
  agents: number
  onAgents: (agents: number) => void
  highlightedMethod: string | null
  pinnedMethod: string | null
  onMethodHover: (methodId: string | null) => void
}) {
  return (
    <div className="focused-results">
      <h3 className="sr-only">{family.label}</h3>
      {family.methodAvailability[0] && (
        <p className="focused-family-availability">{family.methodAvailability[0].reason}</p>
      )}
      <div className="focused-results-grid">
        {metrics.map(({ metric, className, caption }) => (
          <figure key={metric} className={`focused-metric ${className}`}>
            <figcaption>{caption}</figcaption>
            <ResultChart
              bundle={bundle}
              family={family}
              metric={metric}
              animate={false}
              highlightedMethod={highlightedMethod}
              pinnedMethod={pinnedMethod}
              onMethodHover={onMethodHover}
              selectedAgents={agents}
              onSelectAgents={onAgents}
            />
          </figure>
        ))}
      </div>
      <ExactResultsTable bundle={bundle} family={family} agents={agents} onAgents={onAgents} />
    </div>
  )
}

export function ResultsExplorer() {
  const [allMethods, setAllMethods] = useState(true)
  const [data, setBundle] = useState<ResultsBundle | null>(null)
  const [agentCount, setAgentCount] = useState<number | null>(null)
  const [focusedFamily, setFocusedFamily] = useState<string | null>(null)
  const bundle = useMemo(() => {
    if (!data || allMethods) return data
    return {
      ...data,
      methods: data.methods.filter(method => comparisonIds.includes(method.id)),
      families: data.families.map(family => ({
        ...family,
        series: family.series.filter(series => comparisonIds.includes(series.methodId)),
        methodAvailability: family.methodAvailability.filter(item => comparisonIds.includes(item.methodId)),
      })),
    }
  }, [data, allMethods])
  const [loadError, setLoadError] = useState(false)
  const [request, setRequest] = useState(0)
  const explorerRef = useRef<HTMLDivElement>(null)
  const [hoveredMethod, setHoveredMethod] = useState<string | null>(null)
  const [pinnedMethod, setPinnedMethod] = useState<string | null>(null)
  const [printing, setPrinting] = useState(false)

  useEffect(() => {
    const controller = new AbortController()
    fetch(publicUrl('data/results/main-benchmark.json'), { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`Results data returned ${response.status}`)
        return response.json()
      })
      .then((payload) => setBundle(payload as ResultsBundle))
      .catch((error: unknown) => {
        if ((error as Error).name !== 'AbortError') setLoadError(true)
      })
    return () => controller.abort()
  }, [request])

  useEffect(() => {
    const media = window.matchMedia('print')
    const begin = () => setPrinting(true)
    const end = () => setPrinting(false)
    const update = () => setPrinting(media.matches)
    window.addEventListener('beforeprint', begin)
    window.addEventListener('afterprint', end)
    media.addEventListener('change', update)
    update()
    return () => {
      window.removeEventListener('beforeprint', begin)
      window.removeEventListener('afterprint', end)
      media.removeEventListener('change', update)
    }
  }, [])

  const highlightedMethod = pinnedMethod ?? hoveredMethod

  function selectFamily(family: string | null, agents?: number) {
    if (family === focusedFamily) return
    setHoveredMethod(null)
    setAgentCount(agents ?? null)
    setFocusedFamily(family)
    if (!family || !focusedFamily) {
      setPinnedMethod(null)
      setAllMethods(true)
      requestAnimationFrame(() => {
        const explorer = explorerRef.current
        if (!explorer) return
        const selector = family ? '.back-to-maps' : `.paper-map[data-family="${focusedFamily}"]`
        const target = explorer.querySelector<HTMLButtonElement>(selector)
        target?.focus({ preventScroll: true })
        if (family && explorer.getBoundingClientRect().top < 80) {
          explorer.closest('section')?.scrollIntoView()
        } else if (target && target.getBoundingClientRect().top > window.innerHeight / 2) {
          target.scrollIntoView({ block: 'start' })
        }
      })
    }
  }

  if (loadError) {
    return (
      <div className="results-load-error">
        <p role="status">The interactive view could not load.</p>
        <button
          type="button"
          onClick={() => {
            setLoadError(false)
            setRequest((attempt) => attempt + 1)
          }}
        >
          Retry
        </button>
        <figure className="result-atlas result-atlas-fallback has-error">
          <div className="result-atlas-media"><img src={fallbackImage} alt={fallbackAlt} /></div>
          <figcaption>Results from the paper</figcaption>
        </figure>
      </div>
    )
  }

  if (!bundle) return <div className="results-placeholder" role="status">Loading the interactive evaluation</div>

  const family = bundle.families.find(item => item.id === focusedFamily)
  const agents = agentCount ?? family?.agentCounts.at(-1)

  return (
    <div ref={explorerRef} className={`results-explorer ${family ? 'is-focused' : 'is-paper'}`}>
      {family && agents !== undefined && (
        <div className="results-toolbar">
          <div className="results-map">
            <figure className="focused-map-preview">
              <img src={publicUrl(family.mapPreview.src)}
                alt={`${family.label} test map showing obstacles only`} decoding="async" />
            </figure>
            <label className="results-picker map-picker">
              <select aria-label="Map family" value={family.id} onChange={event => selectFamily(event.target.value || null)}>
                <option value="">All map families</option>
                {bundle.families.map(item => (
                  <option key={item.id} value={item.id}>{item.label}</option>
                ))}
              </select>
              <ChevronDown size={16} aria-hidden="true" />
            </label>
            <small>{family.mapPreview.width} × {family.mapPreview.height}</small>
          </div>
          <label className="results-picker agents-picker">
            <select aria-label="Number of agents" value={agents} onChange={event => setAgentCount(Number(event.target.value))}>
              {family.agentCounts.map(count => <option key={count} value={count}>{count} agents</option>)}
            </select>
            <ChevronDown size={15} aria-hidden="true" />
          </label>
          <ScenarioSummary family={family} agents={agents} />
          <ReplayLink family={family} agents={agents} />
        </div>
      )}
      <div className="results-explorer-topline">
        {family && (
          <>
            <button type="button" className="back-to-maps" onClick={() => selectFamily(null)}>
              <ArrowLeft size={15} aria-hidden="true" /> All maps
            </button>
            <label className="results-picker methods-picker">
              <select aria-label="Compared methods" value={allMethods ? 'all' : 'pair'} onChange={event => {
                setHoveredMethod(null)
                setPinnedMethod(null)
                setAllMethods(event.target.value === 'all')
              }}>
                <option value="all">All methods</option>
                <option value="pair">LC-MAPF vs. Evo-MAPF</option>
              </select>
              <ChevronDown size={15} aria-hidden="true" />
            </label>
          </>
        )}
        <MethodLegend
          bundle={bundle}
          highlightedMethod={highlightedMethod}
          pinnedMethod={pinnedMethod}
          onMethodPreview={setHoveredMethod}
          onMethodPin={setPinnedMethod}
        />
      </div>

      {family && agents !== undefined ? (
        <FocusedFamily
          key={family.id}
          bundle={bundle}
          family={family}
          agents={agents}
          onAgents={setAgentCount}
          highlightedMethod={highlightedMethod}
          pinnedMethod={pinnedMethod}
          onMethodHover={setHoveredMethod}
        />
      ) : (
        <PaperFigure
          bundle={bundle}
          highlightedMethod={highlightedMethod}
          pinnedMethod={pinnedMethod}
          onSelectFamily={selectFamily}
        />
      )}

      {printing && <img src={fallbackImage} alt={fallbackAlt} className="result-print-fallback" />}
      <details className="results-protocol-note">
        <summary>Metrics and confidence intervals</summary>
        <p>
          Each setting uses {bundle.protocol.scenariosPerSetting} scenarios. Complete success means every agent reached
          its goal. Relative SoC compares path cost with LaCAM3 on scenarios both solve, so the sample can differ by
          method. Rejected moves count conflicts with other agents or obstacles per scenario, including unfinished
          runs. Bands show {bundle.protocol.successInterval} intervals for success and {bundle.protocol.relativeSocInterval}
          {' '}intervals for the other metrics.
          {' '}The 95% setting-bootstrap interval for the overall success gain is 3.9 to 14.8 percentage points.
        </p>
      </details>
    </div>
  )
}
