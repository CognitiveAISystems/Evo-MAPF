export function publicUrl(path: string) {
  if (/^(?:[a-z][a-z\d+.-]*:|\/\/|#)/i.test(path)) return path
  const relativePath = path.replace(/^\.?\/+/, '')
  return `${import.meta.env.BASE_URL}${relativePath}`
}
