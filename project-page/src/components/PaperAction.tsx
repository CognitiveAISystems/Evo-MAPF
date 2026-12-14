import { FileText } from 'lucide-react'
import { siteContent } from '../content/siteContent'

type PaperActionProps = {
  className: string
  label: string
  ariaLabel?: string
  iconSize?: number
}

export function PaperAction({
  className,
  label,
  ariaLabel,
  iconSize = 18,
}: PaperActionProps) {
  const icon = <FileText size={iconSize} strokeWidth={1.8} aria-hidden="true" />
  const url = siteContent.publication.url

  if (!url) return null

  return (
    <a className={className} href={url} target="_blank" rel="noreferrer" aria-label={ariaLabel}>
      {icon}
      <span>{label}</span>
    </a>
  )
}
