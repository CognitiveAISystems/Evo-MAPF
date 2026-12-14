import { useMemo, useSyncExternalStore } from 'react'

const locationEvent = 'evo-mapf:location'
export const evidenceNavigationEvent = 'evo-mapf:navigate'

function subscribe(listener: () => void) {
  window.addEventListener(locationEvent, listener)
  window.addEventListener('hashchange', listener)
  window.addEventListener('popstate', listener)
  return () => {
    window.removeEventListener(locationEvent, listener)
    window.removeEventListener('hashchange', listener)
    window.removeEventListener('popstate', listener)
  }
}

function getHref() {
  return window.location.href
}

export function useEvidenceLocation() {
  const href = useSyncExternalStore(subscribe, getHref)
  return useMemo(() => new URL(href), [href])
}

function updateLocation(url: URL, replace = false) {
  if (url.href === window.location.href) return
  if (replace) window.history.replaceState(null, '', url)
  else window.history.pushState(null, '', url)
  window.dispatchEvent(new Event(locationEvent))
}

export function setEvidenceParameter(
  name: string,
  value: string | null,
  { hash, replace }: { hash?: string; replace?: boolean } = {},
) {
  const url = new URL(window.location.href)
  if (value === null) url.searchParams.delete(name)
  else url.searchParams.set(name, value)
  if (hash !== undefined) url.hash = hash
  updateLocation(url, replace)
}

export function navigateEvidence(href: string) {
  updateLocation(new URL(href, window.location.href))
  window.dispatchEvent(new Event(evidenceNavigationEvent))
}
