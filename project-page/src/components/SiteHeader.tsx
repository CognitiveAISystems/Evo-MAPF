import { ChevronDown, Github, Menu, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { siteContent } from '../content/siteContent'
import { publicUrl } from '../lib/publicUrl'

const sections = [
  { label: 'Abstract', id: 'abstract' },
  { label: 'Motivation', id: 'motivation' },
  { label: 'Method', id: 'method' },
  { label: 'Evolution', id: 'evolution' },
  { label: 'Results', id: 'evaluation' },
]

export function SiteHeader() {
  const [sectionsOpen, setSectionsOpen] = useState(false)
  const [activeSection, setActiveSection] = useState<string>()
  const headerRef = useRef<HTMLElement>(null)
  const sectionsRef = useRef<HTMLDivElement>(null)
  const sectionsButtonRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    let frame = 0
    const targets = sections.map(({ id }) => document.getElementById(id)).filter((section): section is HTMLElement => section !== null).reverse()
    const update = () => {
      frame = 0
      const line = (headerRef.current?.getBoundingClientRect().bottom ?? 0) + 60
      const atBottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2
      const active = atBottom ? targets[0] : targets.find((section) => section.getBoundingClientRect().top <= line)
      setActiveSection(active?.id)
    }
    const schedule = () => {
      if (!frame) frame = window.requestAnimationFrame(update)
    }
    const content = document.getElementById('main-content')
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(schedule)
    if (content) observer?.observe(content)
    update()
    window.addEventListener('scroll', schedule, { passive: true })
    window.addEventListener('resize', schedule)
    return () => {
      observer?.disconnect()
      window.cancelAnimationFrame(frame)
      window.removeEventListener('scroll', schedule)
      window.removeEventListener('resize', schedule)
    }
  }, [])

  useEffect(() => {
    if (!sectionsOpen) return

    const handlePointerDown = (event: PointerEvent) => {
      if (!sectionsRef.current?.contains(event.target as Node)) setSectionsOpen(false)
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      setSectionsOpen(false)
      sectionsButtonRef.current?.focus()
    }

    document.addEventListener('pointerdown', handlePointerDown)
    document.addEventListener('keydown', handleKeyDown)
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown)
      document.removeEventListener('keydown', handleKeyDown)
    }
  }, [sectionsOpen])

  useEffect(() => {
    const wideHeader = window.matchMedia('(min-width: 1041px)')
    const closeCompactMenu = () => {
      if (wideHeader.matches) setSectionsOpen(false)
    }
    wideHeader.addEventListener('change', closeCompactMenu)
    return () => wideHeader.removeEventListener('change', closeCompactMenu)
  }, [])

  const sectionLinks = sections.map(({ label, id }) => (
    <a
      href={`#${id}`}
      key={id}
      aria-current={activeSection === id ? 'location' : undefined}
      onClick={() => setSectionsOpen(false)}
    >
      {label}
    </a>
  ))

  return (
    <header className="site-header" ref={headerRef}>
      <a className="skip-link" href="#main-content">Skip to content</a>
      <a className="wordmark" href="#top" aria-label="Evo-MAPF home">
        <img className="wordmark-wizard" src={publicUrl('assets/brand/wizard.webp')} width="36" height="36" alt="" />
        <span>{siteContent.shortName}</span>
      </a>
      <nav className="site-nav" aria-label="Primary navigation">
        {sectionLinks}
      </nav>
      <nav className="header-actions" aria-label="Research resources">
        <a
          className="icon-link github-link"
          href={siteContent.repository}
          aria-label="Evo-MAPF on GitHub (opens in a new tab)"
          target="_blank"
          rel="noreferrer"
        >
          <Github size={17} strokeWidth={1.8} aria-hidden="true" />
          <span>GitHub</span>
        </a>
        <a
          className="icon-link"
          href={siteContent.dataset}
          aria-label="Dataset (opens in a new tab)"
          target="_blank"
          rel="noreferrer"
        >
          <img src={publicUrl('assets/brand/hugging-face.svg')} width="22" height="22" alt="" />
          <span>Dataset</span>
        </a>
        <a
          className="icon-link arxiv-link"
          href={siteContent.publication.url}
          aria-label="Evo-MAPF on arXiv (opens in a new tab)"
          target="_blank"
          rel="noreferrer"
        >
          <img src={publicUrl('assets/brand/arxiv.svg')} width="50" height="23" alt="arXiv" />
        </a>
      </nav>
      <div className="section-nav-menu" ref={sectionsRef}>
        <button
          ref={sectionsButtonRef}
          type="button"
          className="section-nav-toggle"
          aria-label="Sections"
          aria-expanded={sectionsOpen}
          aria-controls="section-navigation-panel"
          onClick={() => setSectionsOpen((open) => !open)}
        >
          <span>Sections</span>
          <ChevronDown className="section-chevron" size={15} aria-hidden="true" />
          {sectionsOpen
            ? <X className="section-icon" size={21} aria-hidden="true" />
            : <Menu className="section-icon" size={21} aria-hidden="true" />}
        </button>
        <nav
          id="section-navigation-panel"
          className="section-nav-popover"
          aria-label="Section navigation"
          hidden={!sectionsOpen}
        >
          {sectionLinks}
        </nav>
      </div>
    </header>
  )
}
