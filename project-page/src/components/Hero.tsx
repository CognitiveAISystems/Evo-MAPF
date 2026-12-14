import { ArrowRight, Columns2 } from 'lucide-react'
import type { MouseEvent } from 'react'
import { siteContent } from '../content/siteContent'
import { navigateEvidence } from '../lib/evidenceLocation'
import { HeroFilm } from './HeroFilm'

const replayLink = '?episode=dense-warehouse-128-s0#policy-evidence'

function followEvidence(event: MouseEvent<HTMLAnchorElement>) {
  if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
  event.preventDefault()
  navigateEvidence(event.currentTarget.href)
}

export function Hero() {
  return (
    <section className="hero research-hero" id="top" aria-labelledby="hero-title">
      <div className="research-hero-layout page-shell">
        <div className="hero-copy">
          <p className="eyebrow">Multi-agent pathfinding</p>
          <h1 id="hero-title">
            {siteContent.title}
            <span>{siteContent.subtitle}</span>
          </h1>
          <p className="hero-authors" aria-label={`Authors: ${siteContent.authors.map((author) => author.name).join(', ')}`}>
            {siteContent.authors.map((author, index) => (
              <span key={author.name}>
                <a
                  href={author.scholarUrl}
                  target="_blank"
                  rel="noreferrer"
                  aria-label={`View ${author.name} on Google Scholar`}
                >
                  {author.name}
                </a>
                {index < siteContent.authors.length - 1 && <i aria-hidden="true">·</i>}
              </span>
            ))}
          </p>
          <p className="research-hero-summary">{siteContent.summary}</p>
          <p className="hero-result">
            <span className="hero-result-numbers">
              <span className="sr-only">LC-MAPF </span>40.6%
              <ArrowRight size={20} aria-hidden="true" />
              <strong><span className="sr-only">Evo-MAPF </span>96.9%</strong>
            </span>
            <span>Complete success rate<br />Dense Warehouse · 128 agents</span>
          </p>
          <div className="research-hero-actions">
            <a className="research-action research-action-primary" href="#evaluation" onClick={followEvidence}>
              Explore results <ArrowRight size={17} aria-hidden="true" />
            </a>
            <a className="research-action research-action-secondary" href={replayLink} onClick={followEvidence}>
              <Columns2 size={16} aria-hidden="true" /> Compare policies
            </a>
          </div>
        </div>

        <HeroFilm />
      </div>
    </section>
  )
}
