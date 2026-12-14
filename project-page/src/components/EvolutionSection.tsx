import { Star } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useNearViewport } from '../hooks/useViewportMotion'
import { setEvidenceParameter, useEvidenceLocation } from '../lib/evidenceLocation'
import { publicUrl } from '../lib/publicUrl'
import type { EvolutionBundle, EvolutionPointSelection, EvolutionProgram } from './evolution/types'
import './evolution/evolution.css'

type EvolutionEvidence = {
  bundle: EvolutionBundle
  Plot: typeof import('./evolution/EvolutionPlot').EvolutionPlot
  Detail: typeof import('./evolution/ProgramDetailPanel').ProgramDetailPanel
}

type HoverPreview = { ordinal: number; left: number; top: number }

function EvolutionLegend({
  bundle,
  activeFamily,
  onFamilyChange,
}: {
  bundle: EvolutionBundle
  activeFamily: string | null
  onFamilyChange: (family: string) => void
}) {
  return (
    <div className="evolution-chart-legend" aria-label="Trajectory legend">
      <div className="evolution-legend-row evolution-legend-status">
        <span><i className="legend-checkpoint" aria-hidden="true" />Active checkpoint</span>
        <span><i className="legend-star" aria-hidden="true">★</i>Checkpoint update</span>
        <span><i className="legend-threshold" aria-hidden="true" />Fine-tuning threshold (≥ {bundle.chart.gapGate})</span>
      </div>
      <div className="evolution-legend-row evolution-legend-families" role="group" aria-label="Filter plot by program family">
        <b>Program families</b>
        {bundle.families.map((family) => (
          <button
            key={family.id}
            type="button"
            className={`family-legend-button${activeFamily === family.id ? ' is-active' : ''}`}
            aria-pressed={activeFamily === family.id}
            onClick={() => onFamilyChange(family.id)}
          >
            <i className="legend-dot" style={{ background: family.color }} aria-hidden="true" />{family.label}
          </button>
        ))}
      </div>
    </div>
  )
}

const updateNames = ['Corridor-rich rooms', 'Islands and chokepoints', 'Room–maze hybrid']

function AcceptedUpdates({
  programs,
  selectedOrdinal,
  onSelect,
}: {
  programs: EvolutionProgram[]
  selectedOrdinal: number | null
  onSelect: (ordinal: number) => void
}) {
  const updates = programs.flatMap((program) => program.promotion ? [{ program, promotion: program.promotion }] : [])

  return (
    <div className="evolution-milestones" role="group" aria-label="Accepted checkpoint updates">
      {updates.map(({ program, promotion }) => (
        <button
          type="button"
          aria-pressed={program.ordinal === selectedOrdinal}
          key={program.ordinal}
          onClick={() => onSelect(program.ordinal)}
        >
          <img src={publicUrl(program.maps[0].src)} alt="" width="42" height="42" />
          <span><Star size={12} aria-hidden="true" />Update {promotion.number} · #{program.ordinal}</span>
          <strong>{updateNames[promotion.number - 1]}</strong>
          <small>{promotion.cumulativeReduction.toFixed(1)}% lower SoC overall</small>
        </button>
      ))}
    </div>
  )
}

function EvolutionLoading({ label }: { label: string }) {
  return <div className="evolution-placeholder" role="status">{label}</div>
}

export function EvolutionSection() {
  const [evidence, setEvidence] = useState<EvolutionEvidence | null>(null)
  const [loadError, setLoadError] = useState(false)
  const [loadAttempt, setLoadAttempt] = useState(0)
  const [hoveredSelection, setHoveredSelection] = useState<HoverPreview | null>(null)
  const [family, setFamily] = useState<string | null>(null)
  const [trajectoryLocation, setTrajectoryLocation] = useState<URL | null>(null)
  const chartStageRef = useRef<HTMLDivElement>(null)
  const pickerRef = useRef<HTMLSelectElement>(null)
  const viewControlsRef = useRef<HTMLDivElement>(null)
  const { ref: preloadRef, shouldLoad } = useNearViewport<HTMLElement>()
  const location = useEvidenceLocation()
  const requestedOrdinal = location.searchParams.get('program')
  const shouldFetch = !evidence && (shouldLoad || location.hash === '#evolution')
  const bundle = evidence?.bundle
  const Plot = evidence?.Plot
  const Detail = evidence?.Detail

  useEffect(() => {
    if (!shouldFetch) return
    const controller = new AbortController()
    const data = fetch(publicUrl('data/evolution/index.json'), { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`Evolution data returned ${response.status}`)
        return response.json() as Promise<EvolutionBundle>
      })
    Promise.all([data, import('./evolution/EvolutionPlot'), import('./evolution/ProgramDetailPanel')])
      .then(([bundle, { EvolutionPlot }, { ProgramDetailPanel }]) => {
        if (!controller.signal.aborted) setEvidence({ bundle, Plot: EvolutionPlot, Detail: ProgramDetailPanel })
      })
      .catch(() => {
        if (!controller.signal.aborted) setLoadError(true)
      })
    return () => controller.abort()
  }, [shouldFetch, loadAttempt])

  const filteredPrograms = useMemo(() => {
    if (!bundle) return []
    return family ? bundle.programs.filter((program) => program.family === family) : bundle.programs
  }, [bundle, family])

  const selectedProgram = bundle?.programs.find((program) => String(program.ordinal) === requestedOrdinal) ?? null
  const showProgram = selectedProgram !== null && trajectoryLocation !== location
  const hoveredProgram = hoveredSelection && hoveredSelection.ordinal !== selectedProgram?.ordinal
    ? filteredPrograms.find((program) => program.ordinal === hoveredSelection.ordinal) ?? null
    : null

  function previewProgram(selection: EvolutionPointSelection | null) {
    const bounds = chartStageRef.current?.getBoundingClientRect()
    if (!bounds || !selection) {
      setHoveredSelection(null)
      return
    }
    setHoveredSelection({
      ordinal: selection.ordinal,
      left: Math.max(8, Math.min(selection.clientX - bounds.left + 14, bounds.width - 238)),
      top: Math.max(8, Math.min(selection.clientY - bounds.top + 14, bounds.height - 86)),
    })
  }

  function selectProgram(ordinal: number | null) {
    setHoveredSelection(null)
    setTrajectoryLocation(null)
    setEvidenceParameter('program', ordinal === null ? null : String(ordinal), { hash: '#evolution' })
  }

  function scrollActiveViewIntoPlace() {
    const controls = viewControlsRef.current
    if (controls?.getClientRects().length) controls.scrollIntoView({ block: 'start' })
  }

  function selectPlottedProgram(selection: EvolutionPointSelection) {
    selectProgram(selection.ordinal)
    window.requestAnimationFrame(scrollActiveViewIntoPlace)
  }

  function closeProgram() {
    selectProgram(null)
    pickerRef.current?.focus()
  }

  function changeFamily(nextFamily: string) {
    setHoveredSelection(null)
    setFamily((current) => current === nextFamily ? null : nextFamily)
  }

  return (
    <section ref={preloadRef} className="evolution-section" id="evolution" aria-labelledby="evolution-title">
      <div className="page-shell">
        <div className="reading-column">
          <div className="section-heading evolution-heading">
            <div>
              <p className="eyebrow">Search dynamics</p>
              <h2 id="evolution-title">How the search improved the active policy</h2>
            </div>
          </div>
          <p className="scientific-copy section-introduction evolution-introduction">
            Of 84 programs evaluated, 19 triggered fine-tuning and 3 improved the active policy.
            The active policy’s validation sum of costs (SoC) fell from 11,665.1 to 8,917.4, a 23.6% reduction.
          </p>
        </div>

        <div className="evidence-shell evolution-evidence">
          <div className="evolution-canvas" data-view={showProgram ? 'program' : 'trajectory'}>
            {bundle && (
              <>
                <div className="evolution-toolbar">
                  <AcceptedUpdates programs={bundle.programs} selectedOrdinal={selectedProgram?.ordinal ?? null} onSelect={selectProgram} />
                  <div className="evolution-picker-bar">
                    <label htmlFor="evolution-program-picker">Select a program</label>
                    <select
                      ref={pickerRef}
                      id="evolution-program-picker"
                      aria-controls="evolution-program-evidence"
                      value={selectedProgram?.ordinal ?? ''}
                      onChange={(event) => selectProgram(event.target.value ? Number(event.target.value) : null)}
                    >
                      <option value="">Choose from the recorded programs</option>
                      {bundle.programs.map((program) => (
                        <option key={program.ordinal} value={program.ordinal}>
                          Program #{program.ordinal} · {program.familyLabel}{program.promotion ? ' · Accepted update' : ''}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
                {selectedProgram && (
                  <div className="evolution-view-controls" ref={viewControlsRef} role="group" aria-label="Evolution view">
                    <button
                      type="button"
                      aria-pressed={!showProgram}
                      aria-controls="evolution-trajectory"
                      onClick={() => {
                        setTrajectoryLocation(location)
                        scrollActiveViewIntoPlace()
                      }}
                    >
                      Trajectory
                    </button>
                    <button
                      type="button"
                      aria-pressed={showProgram}
                      aria-controls="evolution-program-evidence"
                      onClick={() => {
                        setHoveredSelection(null)
                        setTrajectoryLocation(null)
                        scrollActiveViewIntoPlace()
                      }}
                    >
                      Program
                    </button>
                  </div>
                )}
                <EvolutionLegend bundle={bundle} activeFamily={family} onFamilyChange={changeFamily} />
              </>
            )}
            <div className={`evolution-chart-layout${selectedProgram ? ' has-selection' : ''}`}>
              <div className="evolution-chart-stage" id="evolution-trajectory" ref={chartStageRef}>
                <div
                  className="chart-scroll"
                  tabIndex={0}
                  role="region"
                  aria-label="Evolution trajectory chart"
                  onScroll={() => setHoveredSelection(null)}
                >
                  {loadError ? (
                    <div className="evolution-load-error">
                      <p>The interactive trajectory could not load.</p>
                      <button type="button" onClick={() => {
                        setLoadError(false)
                        setLoadAttempt((attempt) => attempt + 1)
                      }}>
                        Try again
                      </button>
                      <img
                        className="evolution-fallback"
                        src={publicUrl('assets/evolution/trajectory.png')}
                        alt="Static trajectory showing three accepted policy updates and the expert–policy gap for evaluated programs."
                        loading="lazy"
                        decoding="async"
                      />
                    </div>
                  ) : bundle && Plot ? (
                    <Plot
                      bundle={bundle}
                      programs={filteredPrograms}
                      selectedOrdinal={selectedProgram?.ordinal ?? null}
                      hoveredOrdinal={hoveredProgram?.ordinal ?? null}
                      onHover={previewProgram}
                      onSelect={selectPlottedProgram}
                    />
                  ) : <EvolutionLoading label="Loading the evolution trajectory…" />}
                </div>
                {hoveredProgram && hoveredSelection && (
                  <div
                    className="evolution-hover-preview"
                    aria-hidden="true"
                    style={{ left: hoveredSelection.left, top: hoveredSelection.top }}
                  >
                    <strong>Program #{hoveredProgram.ordinal} · {hoveredProgram.familyLabel}</strong>
                    <span>Expert–policy gap {hoveredProgram.metrics.adversarialGap?.toFixed(3) ?? 'unavailable'}</span>
                    {hoveredProgram.promotion && <span>Accepted update {hoveredProgram.promotion.number}</span>}
                  </div>
                )}
              </div>
              <div
                id="evolution-program-evidence"
                className="evolution-program-evidence"
                hidden={!selectedProgram}
              >
                {selectedProgram && Detail && <Detail key={selectedProgram.ordinal} program={selectedProgram} onClose={closeProgram} />}
              </div>
            </div>
          </div>
        </div>

        <div className="scientific-copy figure-interpretation evolution-interpretation reading-column">
          <p>
            The lower panel compares the policy with the expert on team success, individual arrivals and route cost.
            Even when both solve every scenario, longer routes can push the gap above the 0.3 threshold.
            The upper panel tracks cost reductions from the initial policy. Stars mark accepted updates.
          </p>
          <p>
            The trajectory shows the first 83 programs. The final candidate (#84) scored 0.274, below the fine-tuning threshold.
          </p>
        </div>
      </div>
    </section>
  )
}
