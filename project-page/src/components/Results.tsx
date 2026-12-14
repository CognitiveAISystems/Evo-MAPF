import { lazy, Suspense } from 'react'
import { useNearViewport } from '../hooks/useViewportMotion'
import { useEvidenceLocation } from '../lib/evidenceLocation'
import './results/results.css'

const ResultsExplorer = lazy(() => import('./results/ResultsExplorer').then((module) => ({ default: module.ResultsExplorer })))
const EpisodePlayer = lazy(() => import('./episodes/EpisodePlayer').then((module) => ({ default: module.EpisodePlayer })))

export function Results() {
  const location = useEvidenceLocation()
  const { ref: resultsPreloadRef, shouldLoad: shouldLoadResults } = useNearViewport<HTMLDivElement>()
  const { ref: episodePreloadRef, shouldLoad: shouldLoadEpisode } = useNearViewport<HTMLDivElement>()

  return (
    <section className="results-section section-band" id="evaluation" aria-labelledby="results-title">
      <div className="page-shell">
        <h2 className="results-heading evidence-shell" id="results-title">How well does the policy generalize?</h2>

        <div ref={resultsPreloadRef} className="results-evidence evidence-shell">
          {shouldLoadResults || location.hash === '#evaluation' ? (
            <Suspense fallback={<div className="results-placeholder" role="status">Loading the interactive evaluation</div>}>
              <ResultsExplorer />
            </Suspense>
          ) : (
            <div className="results-placeholder" aria-label="Interactive evaluation will load shortly" />
          )}
        </div>

        <div className="benchmark-context evidence-shell">
          <p>
            Complete success rose from 86.8% with LC-MAPF to <strong>95.7% with Evo-MAPF</strong>.
            Evo-MAPF solved 100 more cases across 1,120 held-out scenarios per method (+8.9 percentage points),
            with 14 improvements and 21 ties in 35 settings.
          </p>
        </div>

        <div ref={episodePreloadRef} className="rollout-viewer evidence-shell" id="policy-evidence">
          <div className="viewer-header">
            <div>
              <h3>Watch the policies on the same scenarios</h3>
              <p className="replay-context">Same starts, goals and time limit. Play one recorded scenario or jump to its outcome.</p>
            </div>
            <a className="return-results" href="#evaluation">Back to results ↑</a>
          </div>
          {shouldLoadEpisode || location.hash === '#policy-evidence' ? (
            <Suspense fallback={<div className="episode-player-placeholder" aria-label="Loading recorded policy evidence" />}>
              <EpisodePlayer />
            </Suspense>
          ) : (
            <div className="episode-player-placeholder" aria-label="Recorded policy evidence will load shortly" />
          )}
        </div>
      </div>
    </section>
  )
}
