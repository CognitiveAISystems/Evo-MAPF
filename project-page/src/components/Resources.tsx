import { useState } from 'react'
import { ArrowUpRight, Copy } from 'lucide-react'
import { siteContent } from '../content/siteContent'

const citation = `@misc{pshenitsyn2026learninglearnscenarioevolution,
  title = {Learning Where to Learn: Scenario Evolution for Multi-Agent Pathfinding},
  author = {Artem Pshenitsyn and Anton Andreychuk and Konstantin Yakovlev and Aleksandr Panov and Alexey Skrynnik},
  year = {2026},
  eprint = {2612.20811},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {${siteContent.publication.url}}
}`

export function Resources() {
  const [message, setMessage] = useState('')
  async function copy() {
    try {
      await navigator.clipboard.writeText(citation)
      setMessage('Copied')
    } catch {
      setMessage('Select the citation below to copy it.')
    }
  }

  return (
    <footer id="resources" className="site-footer">
      <div className="page-shell reading-column">
        <nav aria-label="Project resources">
          <a href={siteContent.publication.url}>arXiv <ArrowUpRight /></a>
          <a href={siteContent.repository}>GitHub <ArrowUpRight /></a>
          <a href={siteContent.dataset}>Dataset <ArrowUpRight /></a>
          <a href={siteContent.repository + '/blob/main/weights/evomapf.pt'}>Model weights <ArrowUpRight /></a>
        </nav>
        <details className="reading-disclosure" onToggle={() => setMessage('')}>
          <summary>Citation</summary>
          <button type="button" onClick={copy}><Copy size={14} />Copy BibTeX</button>
          <span role="status">{message}</span>
          <pre>{citation}</pre>
        </details>
      </div>
    </footer>
  )
}
