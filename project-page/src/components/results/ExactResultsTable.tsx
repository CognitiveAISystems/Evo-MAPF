import { useId } from 'react'
import type { ResultFamily, ResultMetric, ResultsBundle } from './types'

const percent = new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 3 })
const number = new Intl.NumberFormat('en-US', { maximumFractionDigits: 3 })

function MetricValue({ metric, format, support }: {
  metric: ResultMetric | null
  format: Intl.NumberFormat
  support: string
}) {
  if (!metric) return <span className="result-table-missing">{support}</span>
  return (
    <>
      <strong>{format.format(metric.value)}</strong>
      <span>{support}</span>
      {metric.low !== null && metric.high !== null && (
        <span>{format.format(metric.low)} to {format.format(metric.high)}</span>
      )}
    </>
  )
}

export function ExactResultsTable({ bundle, family, agents, onAgents }: {
  bundle: ResultsBundle
  family: ResultFamily
  agents: number
  onAgents: (agents: number) => void
}) {
  const captionId = useId()

  return (
    <details className="exact-results">
      <summary>Exact values</summary>
      <div className="exact-results-toolbar">
        <label>
          Agents
          <select value={agents} onChange={(event) => onAgents(Number(event.target.value))}>
            {family.agentCounts.map((count) => <option key={count} value={count}>{count}</option>)}
          </select>
        </label>
        <p>
          Complete success shows solved scenarios and a Wilson 95% interval. Relative SoC and proposal counts show
          bootstrap 95% intervals.
        </p>
      </div>
      <div className="exact-results-scroll" role="region" aria-labelledby={captionId} tabIndex={0}>
        <table>
          <caption id={captionId}>{family.label} · {agents} agents</caption>
          <thead>
            <tr>
              <th scope="col">Method</th>
              <th scope="col">Complete success</th>
              <th scope="col">Relative SoC</th>
              <th scope="col">Rejected proposals</th>
            </tr>
          </thead>
          <tbody>
            {bundle.methods.map((method) => {
              const series = family.series.find(({ methodId }) => methodId === method.id)
              const point = series?.points.find(({ agentCount }) => agentCount === agents)
              const unavailable = family.methodAvailability.find(({ methodId }) => methodId === method.id)

              return (
                <tr key={method.id} className={method.id === 'evolved2' ? 'is-evolved' : undefined}>
                  <th scope="row">{method.label}</th>
                  {point ? (
                    <>
                      <td>
                        <MetricValue
                          metric={point.success}
                          format={percent}
                          support={`${point.success.successCount}/${point.scenarioCount} solved`}
                        />
                      </td>
                      <td>
                        <MetricValue
                          metric={point.relativeSoc}
                          format={number}
                          support={point.relativeSoc
                            ? `${point.relativeSoc.jointSuccessCount}/${point.scenarioCount} joint successes`
                            : 'No joint successes'}
                        />
                      </td>
                      <td>
                        <MetricValue
                          metric={point.collisions}
                          format={number}
                          support={point.collisions ? `${point.collisions.episodeCount} episodes` : 'Unavailable'}
                        />
                      </td>
                    </>
                  ) : (
                    <td colSpan={3} className="result-table-missing">{unavailable?.reason ?? 'Unavailable'}</td>
                  )}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </details>
  )
}
