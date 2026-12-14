import { siteContent } from '../content/siteContent'

export function AbstractSection() {
  return (
    <section className="abstract-section section-band" id="abstract" aria-labelledby="abstract-title">
      <div className="page-shell">
        <div className="abstract-layout reading-column">
          <h2 className="eyebrow" id="abstract-title">Abstract</h2>
          <p className="abstract-copy scientific-copy">
            In multi-agent pathfinding, every agent must reach its goal without collisions.
            Evo-MAPF searches for programs that generate situations a policy struggles with,
            then uses expert demonstrations to teach it how to coordinate.
            Across 1,120 unseen scenarios, complete success rose from <strong>86.8% to 95.7%</strong>.
          </p>
          <details className="reading-disclosure">
            <summary>Full abstract</summary>
            <p className="scientific-copy">{siteContent.abstract}</p>
          </details>
        </div>
      </div>
    </section>
  )
}
