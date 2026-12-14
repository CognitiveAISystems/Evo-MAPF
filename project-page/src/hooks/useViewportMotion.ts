import { useEffect, useRef, useState } from 'react'

type InViewOptions = {
  threshold?: number
  rootMargin?: string
  triggerLine?: number
}

type NearViewportOptions = {
  rootMargin?: string
}

export function usePrefersReducedMotion() {
  const [reducedMotion, setReducedMotion] = useState(false)

  useEffect(() => {
    const query = window.matchMedia('(prefers-reduced-motion: reduce)')
    const update = () => setReducedMotion(query.matches)
    update()
    query.addEventListener('change', update)
    return () => query.removeEventListener('change', update)
  }, [])

  return reducedMotion
}

export function useInViewOnce<T extends Element>({
  threshold = 0,
  rootMargin,
  triggerLine = 0.8,
}: InViewOptions = {}) {
  const ref = useRef<T>(null)
  const reducedMotion = usePrefersReducedMotion()
  const [hasEntered, setHasEntered] = useState(false)
  const [isVisible, setIsVisible] = useState(false)

  useEffect(() => {
    const element = ref.current
    if (!element) return

    if (!('IntersectionObserver' in window)) {
      setHasEntered(true)
      setIsVisible(true)
      return
    }

    const effectiveRootMargin = rootMargin ?? `0px 0px -${Math.round((1 - triggerLine) * 100)}% 0px`
    const observer = new IntersectionObserver(
      ([entry]) => {
        const visible = entry.isIntersecting && entry.intersectionRatio >= threshold
        setIsVisible(visible)
        if (visible) setHasEntered(true)
      },
      { threshold, rootMargin: effectiveRootMargin },
    )
    observer.observe(element)
    return () => observer.disconnect()
  }, [rootMargin, threshold, triggerLine])

  return {
    ref,
    hasEntered: reducedMotion || hasEntered,
    isVisible,
    reducedMotion,
  }
}

export function useNearViewport<T extends Element>({
  rootMargin = '800px 0px',
}: NearViewportOptions = {}) {
  const ref = useRef<T>(null)
  const [shouldLoad, setShouldLoad] = useState(false)

  useEffect(() => {
    const element = ref.current
    if (!element || shouldLoad) return

    if (!('IntersectionObserver' in window)) {
      setShouldLoad(true)
      return
    }

    const observer = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return
        setShouldLoad(true)
        observer.disconnect()
      },
      { threshold: 0, rootMargin },
    )
    observer.observe(element)
    return () => observer.disconnect()
  }, [rootMargin, shouldLoad])

  return { ref, shouldLoad }
}

export function useMediaVisibility<T extends HTMLMediaElement>(threshold = 0.12, dependency?: unknown) {
  const ref = useRef<T>(null)

  useEffect(() => {
    const media = ref.current
    if (!media || !('IntersectionObserver' in window)) return

    const observer = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) media.pause()
      },
      { threshold },
    )
    observer.observe(media)
    return () => observer.disconnect()
  }, [dependency, threshold])

  return ref
}

export function useFullscreen(target: { current: HTMLElement | null }) {
  const [fullscreen, setFullscreen] = useState(false)
  useEffect(() => {
    const changed = () => setFullscreen(!!target.current && document.fullscreenElement === target.current)
    const escape = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !document.fullscreenElement) setFullscreen(false)
    }
    document.addEventListener('fullscreenchange', changed)
    document.addEventListener('keydown', escape)
    return () => {
      document.removeEventListener('fullscreenchange', changed)
      document.removeEventListener('keydown', escape)
    }
  }, [target])

  async function toggleFullscreen() {
    if (fullscreen) {
      if (document.fullscreenElement) await document.exitFullscreen()
      else setFullscreen(false)
    } else if (document.fullscreenEnabled && target.current) {
      await target.current.requestFullscreen().catch(() => setFullscreen(true))
    } else {
      // Some mobile browsers restrict native fullscreen to video.
      setFullscreen(true)
    }
  }

  return { fullscreen, toggleFullscreen }
}
