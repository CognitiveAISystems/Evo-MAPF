import { readFile, readdir, stat } from 'node:fs/promises'
import { extname, join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

const projectRoot = fileURLToPath(new URL('../', import.meta.url))
const root = join(projectRoot, 'dist')
const textExtensions = new Set(['.css', '.html', '.js', '.json', '.svg', '.txt', '.xml'])
const errors = []
const files = []

async function walk(directory) {
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name)
    if (entry.isDirectory()) await walk(path)
    else files.push(path)
  }
}

await walk(root)

for (const file of files) {
  const name = relative(root, file)
  if (/evo-mapf-paper\.pdf$/i.test(name)) errors.push(`Bundled paper found: ${name}`)

  if (textExtensions.has(extname(file))) {
    const content = await readFile(file, 'utf8')
    if (/evo-mapf-paper\.pdf/i.test(content)) errors.push(`Bundled paper reference found in ${name}`)
  }
}

const portableSources = [join(projectRoot, 'src'), join(projectRoot, 'public', 'data')]
const sourceFiles = [join(projectRoot, 'index.html')]
for (const directory of portableSources) {
  const before = files.length
  await walk(directory)
  sourceFiles.push(...files.slice(before))
}
for (const file of sourceFiles) {
  if (!textExtensions.has(extname(file))) continue
  const content = await readFile(file, 'utf8')
  if (/["'(]\/+(?:assets|data)\//.test(content)) {
    errors.push(`Root-absolute public URL found in ${relative(projectRoot, file)}`)
  }
}

for (const file of files.filter((path) => /visual-abstract|evo-mapf-v17\.webp$/i.test(path))) {
  const size = (await stat(file)).size
  if (size > 1_000_000) {
    errors.push(`Initial hero image exceeds 1 MB: ${relative(root, file)} (${size} bytes)`)
  }
}

if (errors.length) {
  console.error(errors.join('\n'))
  process.exit(1)
}

console.log(`Verified ${files.length} deployment files: portable public paths, no bundled paper, and hero images below 1 MB.`)
