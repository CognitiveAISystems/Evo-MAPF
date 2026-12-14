import { Highlight, type Language, type PrismTheme } from 'prism-react-renderer'

const paperTheme: PrismTheme = {
  plain: { color: '#273840', backgroundColor: '#ffffff' },
  styles: [
    { types: ['comment', 'prolog', 'doctype', 'cdata'], style: { color: '#6d837b', fontStyle: 'italic' } },
    { types: ['keyword', 'operator', 'boolean'], style: { color: '#6d28d9', fontWeight: '600' } },
    { types: ['function', 'class-name', 'builtin'], style: { color: '#087ea4' } },
    { types: ['number', 'constant', 'symbol'], style: { color: '#1877a8' } },
    { types: ['string', 'char', 'attr-value'], style: { color: '#4f7d64' } },
    { types: ['punctuation'], style: { color: '#66777f' } },
    { types: ['inserted'], style: { color: '#2f6f50' } },
    { types: ['deleted'], style: { color: '#a24e4a' } },
    { types: ['changed'], style: { color: '#7051a7' } },
  ],
}

function diffLineClass(text: string) {
  if (text.startsWith('+++') || text.startsWith('---')) return 'is-diff-file'
  if (text.startsWith('@@')) return 'is-diff-hunk'
  if (text.startsWith('+')) return 'is-diff-addition'
  if (text.startsWith('-')) return 'is-diff-deletion'
  return ''
}

export function HighlightedCode({ code, language }: { code: string; language: 'python' | 'diff' }) {
  return (
    <Highlight theme={paperTheme} code={code} language={language as Language}>
      {({ className, style, tokens, getLineProps, getTokenProps }) => (
        <pre className={`highlighted-code ${className}`} style={style}>
          <code>
            {tokens.map((line, lineIndex) => {
              const lineText = line.map((token) => token.content).join('')
              const lineProps = getLineProps({ line })
              return (
                <span
                  {...lineProps}
                  className={`${lineProps.className} code-line${language === 'diff' ? ` ${diffLineClass(lineText)}` : ''}`.trim()}
                  key={lineIndex}
                >
                  {line.map((token, tokenIndex) => <span {...getTokenProps({ token })} key={tokenIndex} />)}
                </span>
              )
            })}
          </code>
        </pre>
      )}
    </Highlight>
  )
}
