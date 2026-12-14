import {
  CircleDot,
  Pause,
  Play,
  RotateCcw,
} from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { siteContent } from '../content/siteContent'
import { useInViewOnce } from '../hooks/useViewportMotion'
import { CitationLink } from './CitationLink'

type ControllableSvg = SVGSVGElement & {
  pauseAnimations?: () => void
  unpauseAnimations?: () => void
  setCurrentTime?: (seconds: number) => void
}

function CoordinationExplorer() {
  const stories = siteContent.coordinationStories
  const [storyIndex, setStoryIndex] = useState(0)
  const { ref: explorerRef, isVisible: active, reducedMotion } = useInViewOnce<HTMLDivElement>({ rootMargin: '0px' })
  const [started, setStarted] = useState(false)
  const [playing, setPlaying] = useState(false)
  const objectRef = useRef<HTMLObjectElement>(null)
  const story = stories[storyIndex]
  const regionLegend = story.regionLegend as Array<'maneuver' | 'passage'>

  const animatedSvg = () => objectRef.current?.contentDocument?.documentElement as ControllableSvg | undefined

  useEffect(() => {
    if (!active || reducedMotion) {
      animatedSvg()?.pauseAnimations?.()
      setPlaying(false)
    }
  }, [active, reducedMotion])

  const selectStory = (index: number) => {
    if (index === storyIndex) return
    setStoryIndex(index)
    setStarted(false)
    setPlaying(false)
  }

  const toggleAnimation = () => {
    const svg = animatedSvg()
    if (playing) svg?.pauseAnimations?.()
    else svg?.unpauseAnimations?.()
    setStarted(true)
    setPlaying(!playing)
  }

  const restartAnimation = () => {
    const svg = animatedSvg()
    svg?.setCurrentTime?.(0)
    svg?.unpauseAnimations?.()
    setStarted(true)
    setPlaying(true)
  }

  const handleTabKey = (event: React.KeyboardEvent<HTMLButtonElement>, index: number) => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
    event.preventDefault()
    const offset = event.key === 'ArrowRight' ? 1 : -1
    const next = (index + offset + stories.length) % stories.length
    selectStory(next)
    document.getElementById(`coordination-tab-${stories[next].id}`)?.focus()
  }

  return (
    <div ref={explorerRef} className="coordination-explorer">
      <div className="coordination-tabs" role="tablist" aria-label="Recorded cooperative behaviors">
        {stories.map((item, index) => (
          <button
            id={`coordination-tab-${item.id}`}
            type="button"
            role="tab"
            aria-controls={`coordination-panel-${item.id}`}
            aria-selected={storyIndex === index}
            tabIndex={storyIndex === index ? 0 : -1}
            key={item.id}
            onClick={() => selectStory(index)}
            onKeyDown={(event) => handleTabKey(event, index)}
          >
            <span>0{index + 1}</span>
            {item.tabLabel}
          </button>
        ))}
      </div>

      <div className="map-key" aria-label="Expert demonstration symbols and highlighted regions">
        <span><i className="key-agent" aria-hidden="true" />Tracked agents</span>
        <span><i className="key-context-agent" aria-hidden="true" />Other agents</span>
        <span><i className="key-obstacle" aria-hidden="true" />Obstacles</span>
        {regionLegend.includes('maneuver') && (
          <span><i className="key-maneuver-space" aria-hidden="true" />Joint maneuver space</span>
        )}
        {regionLegend.includes('passage') && (
          <span><i className="key-passage" aria-hidden="true" />Single-file passage</span>
        )}
      </div>

      <div
        className="coordination-panel"
        id={`coordination-panel-${story.id}`}
        role="tabpanel"
        aria-labelledby={`coordination-tab-${story.id}`}
      >
        <figure className="coordination-visual">
          <div className="recorded-badge">
            <CircleDot size={14} aria-hidden="true" />
            Expert demonstration
          </div>
          {reducedMotion || !started ? (
            <img src={story.frames[1].src} alt={story.frames[1].alt} />
          ) : (
            <object
              ref={objectRef}
              key={story.id}
              className="coordination-animation"
              data={story.animatedSrc}
              type="image/svg+xml"
              role="img"
              aria-label={story.animationAlt}
              onLoad={() => {
                const svg = animatedSvg()
                if (playing) svg?.unpauseAnimations?.()
                else svg?.pauseAnimations?.()
              }}
            >
              <img src={story.frames[1].src} alt={story.animationAlt} />
            </object>
          )}
          <figcaption>
            <strong>{story.animationCaption}</strong>
          </figcaption>
          <div className="story-controls" hidden={reducedMotion}>
            <div className="story-icon-controls">
              <button
                type="button"
                title={playing ? 'Pause animation' : 'Play animation'}
                aria-label={playing ? 'Pause animation' : 'Play animation'}
                onClick={toggleAnimation}
              >
                {playing ? <Pause size={17} /> : <Play size={17} />}
              </button>
              <button
                type="button"
                title="Restart story"
                aria-label="Restart story"
                onClick={restartAnimation}
              >
                <RotateCcw size={17} />
              </button>
            </div>
          </div>
        </figure>

        <div className="coordination-copy">
          <p className="eyebrow">What the expert demonstrates</p>
          <h3>{story.title}</h3>
          {story.orderGuide && (
            <div className="order-guide" aria-label={story.orderGuide.title}>
              <div className="order-guide-heading">
                <strong>{story.orderGuide.title}</strong>
                <span>{story.orderGuide.axis}</span>
              </div>
              <div className="order-guide-rows">
                {[
                  { label: story.orderGuide.startLabel, agents: story.orderGuide.start },
                  { label: story.orderGuide.finalLabel, agents: story.orderGuide.final },
                ].map((row) => (
                  <div className="order-guide-row" key={row.label}>
                    <span>{row.label}</span>
                    <div className="order-sequence">
                      {row.agents.map((agent) => (
                        <i className={`order-token order-token-${story.orderGuide?.tones[agent]}`} key={agent}>
                          {agent}
                        </i>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
              <p>{story.orderGuide.note}</p>
            </div>
          )}
          <div className="coordination-narrative">
            <p>{story.challenge} {story.expertSolution}</p>
            <p><strong>What enters training.</strong> {story.trainingSignal}</p>
          </div>
        </div>
      </div>
    </div>
  )
}

export function InteractionSection() {
  return (
    <section
      className="interaction-section"
      id="motivation"
      aria-labelledby="motivation-title"
    >
      <div className="page-shell">
        <div className="section-heading interaction-heading narrative-heading reading-column">
          <div>
            <p className="eyebrow">Training environments as supervision</p>
            <h2 id="motivation-title">What makes a good training environment?</h2>
          </div>
        </div>
        <p className="scientific-copy section-introduction reading-column">
          A crowded junction can teach agents to rotate together. A narrow passage can teach them when to wait.
          Watch two expert demonstrations on maps discovered by Evo-MAPF.
        </p>

        <div className="coordination-evidence evidence-shell">
          <CoordinationExplorer />
        </div>

        <details className="reading-disclosure reading-column scientific-copy">
          <summary>Background</summary>
          <p>
            Representative reinforcement-learning, imitation-learning, and hybrid MAPF solvers include{' '}
            <CitationLink reference="primal" />, <CitationLink reference="magat" />, <CitationLink reference="dcc" />,{' '}
            <CitationLink reference="scrimp" />, <CitationLink reference="mapfGpt" />,{' '}
            <CitationLink reference="mapfGptDdg" />, <CitationLink reference="lcMapf" />, and{' '}
            <CitationLink reference="hMagat" />. Their training protocols differ, but their map generators and scenario
            families are specified before optimization: randomized grids in several earlier systems, and fixed mixtures of
            random, maze, room, warehouse, or benchmark maps in later work. For imitation-based policies, these choices
            determine which joint configurations, conflicts, and expert responses enter the data, and how often they appear.
          </p>
          <p>
            Training environments therefore shape which joint decisions a policy can learn before deployment. The examples
            above are local crops from expert trajectories in discovered scenarios. They illustrate how a centralized
            expert plan becomes a set of per-agent imitation targets. These local maneuvers emerge from the environment and expert routes.
          </p>
        </details>
        <div className="scientific-copy figure-interpretation motivation-interpretation reading-column">
          <p>
            Evo-MAPF scores each generator by how much the policy improves on a separate validation set after training.
          </p>
        </div>
      </div>
    </section>
  )
}
