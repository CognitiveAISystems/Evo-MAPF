import { useEffect } from 'react'
import { AbstractSection } from './components/AbstractSection'
import { EvolutionSection } from './components/EvolutionSection'
import { Hero } from './components/Hero'
import { InteractionSection } from './components/InteractionSection'
import { MethodFlow } from './components/MethodFlow'
import { Results } from './components/Results'
import { Resources } from './components/Resources'
import { SiteHeader } from './components/SiteHeader'
import { evidenceNavigationEvent, setEvidenceParameter } from './lib/evidenceLocation'

function App() {
  useEffect(() => {
    let frame = 0
    let stopTracking = () => {}
    const scrollToHash = (event?: Event) => {
      stopTracking()
      window.cancelAnimationFrame(frame)
      const { hash, searchParams } = new URL(window.location.href)
      if (hash === '#appendix' || searchParams.get('suite') === 'extended') {
        setEvidenceParameter('suite', null, { hash: !hash || hash === '#appendix' ? '#evaluation' : hash, replace: true })
      }
      const id = window.location.hash.slice(1)
      if (!id) return
      frame = window.requestAnimationFrame(() => {
        const section = document.getElementById(id)
        if (!section) return
        const align = () => {
          const compact = window.matchMedia('(max-width: 760px)').matches
          const playback = id === 'policy-evidence' && compact && section.querySelector('.episode-playback')
          const target = playback || section
          target.scrollIntoView({ block: 'start', behavior: 'instant' })
        }
        align()
        // The results and trajectory can expand above a deep link while loading.
        if (id === 'policy-evidence' || id === 'evaluation') {
          const observer = new ResizeObserver(align)
          observer.observe(document.querySelector('main')!)
          const inputs = ['wheel', 'touchstart', 'pointerdown', 'keydown']
          const stop = () => {
            observer.disconnect()
            inputs.forEach(type => window.removeEventListener(type, stop))
          }
          stopTracking = stop
          inputs.forEach(type => window.addEventListener(type, stop, { passive: true }))
        }

        if (event?.type === evidenceNavigationEvent || event?.type === 'hashchange') {
          const heading = id === 'main-content' ? section : (section.querySelector<HTMLElement>('h1, h2, h3') ?? section)
          heading.tabIndex = -1
          heading.focus({ preventScroll: true })
        }
      })
    }

    scrollToHash()
    const events = ['hashchange', 'popstate', evidenceNavigationEvent]
    events.forEach((type) => window.addEventListener(type, scrollToHash))
    return () => {
      stopTracking()
      events.forEach((type) => window.removeEventListener(type, scrollToHash))
      window.cancelAnimationFrame(frame)
    }
  }, [])

  return (
    <>
      <SiteHeader />
      <main id="main-content" tabIndex={-1}>
        <Hero />
        <AbstractSection />
        <InteractionSection />
        <MethodFlow />
        <EvolutionSection />
        <Results />
      </main>
      <Resources />
    </>
  )
}

export default App
