import { Check, Code2, Sparkles, X } from 'lucide-react'
import type { CSSProperties, KeyboardEvent } from 'react'
import { useEffect, useRef, useState } from 'react'
import { publicUrl } from '../../lib/publicUrl'
import type { EvolutionProgram, ProgramDetail } from './types'
import { HighlightedCode } from './HighlightedCode'

type DetailTab = 'overview' | 'source'

function formatPercent(value: number | null) {
  return value === null ? 'n/a' : `${(value * 100).toFixed(1)}%`
}

function formatSigned(value: number | null, suffix: string) {
  if (value === null) return 'n/a'
  const sign = value > 0 ? '+' : ''
  return `${sign}${value.toFixed(1)}${suffix}`
}

function ProgramMetrics({ program }: { program: EvolutionProgram }) {
  const { localSocReduction } = program.metrics
  const csrGap = program.metrics.expertCsr === null || program.metrics.policyCsr === null
    ? null
    : (program.metrics.expertCsr - program.metrics.policyCsr) * 100

  return (
    <dl className="program-metrics">
      <div><dt>Expert–policy gap</dt><dd>{program.metrics.adversarialGap?.toFixed(3) ?? 'n/a'}</dd></div>
      <div><dt>Search phase</dt><dd>{program.phase}</dd></div>
      <div><dt>Expert complete success</dt><dd>{formatPercent(program.metrics.expertCsr)}</dd></div>
      <div><dt>Policy complete success</dt><dd>{formatPercent(program.metrics.policyCsr)}</dd></div>
      <div><dt>Complete success gap</dt><dd>{formatSigned(csrGap, ' pp')}</dd></div>
      <div><dt>Local SoC reduction</dt><dd>{localSocReduction === null ? 'n/a' : `${localSocReduction.toFixed(1)}%`}</dd></div>
    </dl>
  )
}

function ReflectionList({ detail }: { detail: ProgramDetail }) {
  const candidate = detail.reflections?.agent_outputs?.llm_insights?.insights ?? []
  const lineage = detail.reflections?.agent_outputs?.lineage_insights?.insights ?? []
  if (!candidate.length && !lineage.length) return <p className="detail-empty">No reflection was recorded for this program.</p>
  return (
    <div className="reflection-groups">
      {candidate.length > 0 && (
        <section>
          <h4>Candidate reflection</h4>
          <ul>{candidate.slice(0, 5).map((item, index) => <li key={index}>{item.insight ?? item.description ?? item.strategy}</li>)}</ul>
        </section>
      )}
      {lineage.length > 0 && (
        <section>
          <h4>Lineage reflection</h4>
          <ul>{lineage.slice(0, 5).map((item, index) => <li key={index}>{item.description ?? item.strategy ?? item.insight}</li>)}</ul>
        </section>
      )}
    </div>
  )
}

function programStatus(program: EvolutionProgram) {
  if (!program.flags.valid) return 'Invalid generator'
  if (program.flags.promoted) return 'Accepted policy update'
  if (program.flags.positive) return 'Positive policy adaptation'
  if (program.flags.finetuned) return 'Policy adaptation evaluated'
  if (program.flags.gapPassed) return 'Selected for policy adaptation'
  return 'Screening only'
}

export function ProgramDetailPanel({ program, onClose }: { program: EvolutionProgram; onClose: () => void }) {
  const [tab, setTab] = useState<DetailTab>('overview')
  const [detail, setDetail] = useState<ProgramDetail | null | undefined>(undefined)
  const overviewRef = useRef<HTMLButtonElement>(null)
  const sourceRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!program.flags.valid || tab !== 'source' || detail !== undefined) return
    const controller = new AbortController()
    fetch(publicUrl(program.detailPath), { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(String(response.status))
        return response.json()
      })
      .then((payload) => setDetail(payload as ProgramDetail))
      .catch((error: unknown) => {
        if ((error as Error).name !== 'AbortError') setDetail(null)
      })
    return () => controller.abort()
  }, [detail, program, tab])

  function handleTabsKeyDown(event: KeyboardEvent) {
    const alternateTab = tab === 'overview' ? 'source' : 'overview'
    const keyTargets: Record<string, DetailTab> = {
      ArrowRight: alternateTab,
      ArrowLeft: alternateTab,
      Home: 'overview',
      End: 'source',
    }
    const target = keyTargets[event.key]
    if (!target) return
    event.preventDefault()
    setTab(target)
    const element = target === 'overview' ? overviewRef : sourceRef
    element.current?.focus()
  }

  return (
    <aside
      className="program-detail is-pinned"
      aria-labelledby="evolution-selected-program"
      onKeyDown={(event) => {
        if (event.key === 'Escape') onClose()
      }}
    >
      <header>
        <div>
          <h3 id="evolution-selected-program" className="detail-program">Program #{program.ordinal}</h3>
          <span style={{ '--program-color': program.familyColor } as CSSProperties}>{program.familyLabel} lineage</span>
        </div>
        <button type="button" onClick={onClose} aria-label="Close program details"><X size={18} aria-hidden="true" /></button>
      </header>
      <p className="detail-status"><Check size={14} aria-hidden="true" />{programStatus(program)}</p>
      <div className="detail-tabs" role="tablist" aria-label="Program evidence" onKeyDown={handleTabsKeyDown}>
        <button
          ref={overviewRef}
          type="button"
          id="program-overview-tab"
          role="tab"
          aria-controls="program-evidence-tabpanel"
          aria-selected={tab === 'overview'}
          tabIndex={tab === 'overview' ? 0 : -1}
          onClick={() => setTab('overview')}
        >
          <Sparkles size={15} aria-hidden="true" />Overview
        </button>
        <button
          ref={sourceRef}
          type="button"
          id="program-source-tab"
          role="tab"
          aria-controls="program-evidence-tabpanel"
          aria-selected={tab === 'source'}
          tabIndex={tab === 'source' ? 0 : -1}
          onClick={() => setTab('source')}
        >
          <Code2 size={15} aria-hidden="true" />Source &amp; Memory
        </button>
      </div>
      <div
        className="detail-body"
        id="program-evidence-tabpanel"
        role="tabpanel"
        aria-labelledby={tab === 'overview' ? 'program-overview-tab' : 'program-source-tab'}
        tabIndex={0}
      >
        {tab === 'overview' ? (
          <>
            <ProgramMetrics program={program} />
            {program.promotion && (
              <div className="promotion-summary">
                <Sparkles size={17} aria-hidden="true" />
                <div>
                  <strong>Update {program.promotion.number} accepted</strong>
                  <span>{program.promotion.localReduction.toFixed(1)}% from the previous policy · {program.promotion.cumulativeReduction.toFixed(1)}% from the initial policy</span>
                </div>
              </div>
            )}
            {program.maps.length > 0 ? (
              <section className="overview-maps" aria-labelledby="evolution-program-maps">
                <div className="detail-section-heading"><h4 id="evolution-program-maps">Generated maps</h4></div>
                <div className="program-maps">
                  {program.maps.map((map) => (
                    <figure key={map.seed}>
                      <img
                        src={publicUrl(map.src)}
                        alt={`Map sampled from program ${program.ordinal} with seed ${map.seed}`}
                        loading="lazy"
                        decoding="async"
                      />
                      <figcaption>Seed {map.seed}</figcaption>
                    </figure>
                  ))}
                </div>
              </section>
            ) : <p className="detail-empty">Map samples are unavailable because this generator did not produce a valid evaluated program.</p>}
          </>
        ) : (
          !program.flags.valid ? <p className="detail-empty">Source evidence is unavailable for this program.</p>
            : detail === undefined ? <p className="detail-empty" role="status">Loading source evidence…</p>
            : detail ? (
              <>
                {detail.parentDiff && <section className="source-block"><h4>Parent → child change</h4><HighlightedCode code={detail.parentDiff} language="diff" /></section>}
                <ReflectionList detail={detail} />
                <details className="source-block"><summary>Complete generator source</summary><HighlightedCode code={detail.code} language="python" /></details>
              </>
            ) : (
              <div className="detail-empty">
                <p>Source evidence could not load.</p>
                <button type="button" onClick={() => setDetail(undefined)}>Try again</button>
              </div>
            )
        )}
      </div>
    </aside>
  )
}
