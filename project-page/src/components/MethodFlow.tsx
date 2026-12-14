import { useState, type MouseEvent } from 'react'
import methodFigure from '../assets/method/method-overview.svg'
import { CitationLink } from './CitationLink'
import './method-flow.css'

const figureWidth = 1000
const figureHeight = 422
const figureDescription = 'An LLM edits a generator sampled from the archive. After validity and solvability checks, the expert–policy gap determines whether to skip training or collect LaCAM3 demonstrations. The best fine-tuned checkpoint is compared with the active policy on a fixed validation set. Scores and reflections return to the archive and inform the next proposal.'

// Bounds of the five stage cards in the Paper v2 figure.
const panels = [
  {
    crop: { x: 14, y: 8, width: 304, height: 220 },
    description: '1. Propose. An LLM uses past results to edit the code that generates training maps.',
  },
  {
    crop: { x: 348, y: 8, width: 304, height: 220 },
    description: '2. Diagnose and allocate. Check validity and solvability. The expert–policy gap determines whether to train.',
  },
  {
    crop: { x: 682, y: 8, width: 304, height: 220 },
    description: '3. Collect expert data. Sample scenarios, solve them with LaCAM3, and extract observation–action pairs.',
  },
  {
    crop: { x: 422, y: 262, width: 564, height: 150 },
    description: '4. Adapt and validate. Keep the best fine-tuned checkpoint if it lowers validation cost by more than 100.',
  },
  {
    crop: { x: 14, y: 262, width: 378, height: 150 },
    description: '5. Archive and reflect. Save the program, its results and insights to guide the next proposal.',
  },
]

const paths = [
  'M316 124H343', 'M632 176H667V124H677', 'M834 226V257',
  'M451 363H397', 'M28 366H6V249H76V233',
]

export function MethodFlow() {
  const [active, setActive] = useState<number | null>(null)

  function stageProps(index: number) {
    return {
      'aria-label': panels[index].description,
      'data-active': active === index,
      onMouseEnter: () => setActive(index),
      onMouseLeave: () => setActive(null),
      onFocus: () => setActive(index),
      onBlur: () => setActive(null),
      onClick: (event: MouseEvent<HTMLButtonElement>) => event.currentTarget.focus({ preventScroll: true }),
    }
  }

  return (
    <section className="method-section section-band" id="method" aria-labelledby="method-title">
      <div className="page-shell">
        <div className="section-heading method-heading narrative-heading reading-column">
          <p className="eyebrow">Method</p>
          <h2 id="method-title">How Evo-MAPF learns where to train</h2>
        </div>

        <p className="scientific-copy method-summary reading-column">
          Evo-MAPF fine-tunes <CitationLink reference="lcMapf" /> using <CitationLink reference="lacam3" /> demonstrations
          when the expert–policy gap reaches 0.3. It accepts a policy update when it reduces the sum of costs on the
          fixed validation set by more than 100.
        </p>

        <figure className="method-figure" aria-label="Evo-MAPF method diagram">
          <p className="method-guide reading-column">
            {active === null ? 'Hover over or tap a stage to explore the method.' : panels[active].description}
          </p>
          <div className="method-overview">
            <img
              className="method-figure-full"
              src={methodFigure}
              alt={figureDescription}
              width={figureWidth}
              height={figureHeight}
              loading="lazy"
              decoding="async"
            />
            {panels.map(({ crop }, index) => (
              <button key={index} type="button" {...stageProps(index)} style={{
                left: `${100 * crop.x / figureWidth}%`, top: `${100 * crop.y / figureHeight}%`,
                width: `${100 * crop.width / figureWidth}%`, height: `${100 * crop.height / figureHeight}%`,
              }} />
            ))}
            <svg aria-hidden="true" viewBox="0 0 1000 422">
              {paths.map((path, index) => active === index || active === (index + 1) % paths.length
                ? <path key={path} d={path} /> : null)}
            </svg>
          </div>
          <ol className="method-figure-panels" role="list" aria-label="Method stages">
            {panels.map(({ crop, description }, index) => (
              <li key={description}>
                <button type="button" {...stageProps(index)} className="method-figure-crop" style={{ aspectRatio: `${crop.width} / ${crop.height}` }}>
                  <img
                    src={methodFigure}
                    alt={description}
                    width={figureWidth}
                    height={figureHeight}
                    loading="lazy"
                    decoding="async"
                    style={{
                      width: `${100 * figureWidth / crop.width}%`,
                      left: `${-100 * crop.x / crop.width}%`,
                      top: `${-100 * crop.y / crop.height}%`,
                    }}
                  />
                </button>
              </li>
            ))}
          </ol>
        </figure>
      </div>
    </section>
  )
}
