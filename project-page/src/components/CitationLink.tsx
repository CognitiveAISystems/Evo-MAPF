import { siteContent } from '../content/siteContent'
import type { ReactNode } from 'react'

export type ReferenceId = keyof typeof siteContent.references

export function CitationLink({
  reference,
  children,
  className = '',
}: {
  reference: ReferenceId
  children?: ReactNode
  className?: string
}) {
  const citation = siteContent.references[reference]

  return (
    <a
      className={`citation-link${className ? ` ${className}` : ''}`}
      href={citation.href}
      target="_blank"
      rel="noreferrer"
      aria-label={`${citation.label} paper on arXiv (opens in a new tab)`}
    >
      {children ?? citation.label}
    </a>
  )
}
