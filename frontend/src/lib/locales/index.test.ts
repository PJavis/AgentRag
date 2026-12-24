import { describe, it, expect } from 'vitest'
import fs from 'fs'
import path from 'path'
import { resources } from './index'
import { enUS } from './en-US'

const getKeys = (obj: Record<string, unknown>, prefix = ''): string[] => {
  return Object.keys(obj).reduce((res: string[], el) => {
    const val = obj[el]
    if (typeof val === 'object' && val !== null && !Array.isArray(val)) {
      return [...res, ...getKeys(val as Record<string, unknown>, prefix + el + '.')]
    }
    return [...res, prefix + el]
  }, [])
}

describe('Locale Parity', () => {
  const enKeys = getKeys(enUS)

  const locales = Object.entries(resources).filter(([code]) => code !== 'en-US')

  it.each(locales.map(([code, resource]) => [code, resource] as const))(
    '%s should have the same keys as en-US',
    (code, resource) => {
      const localeKeys = getKeys(resource.translation as Record<string, unknown>)

      const missing = enKeys.filter(key => !localeKeys.includes(key))
      const extra = localeKeys.filter(key => !enKeys.includes(key))

      expect(missing, `Missing keys in ${code}: ${missing.join(', ')}`).toEqual([])
      expect(extra, `Extra keys in ${code}: ${extra.join(', ')}`).toEqual([])
    },
  )
})

const src = path.resolve(__dirname, '../..')

it('asks for a quick summary in words that the server knows', () => {
  // Without one of them the server answers from a few passages instead of
  // reading the document from beginning to end.
  const router = fs.readFileSync(path.join(src, '../../src/agentrag/adapter/routers/chat.py'), 'utf-8')
  const list = /_SUMMARY_REQUEST_TOKENS = \(([^)]*)\)/.exec(router)![1]
  const words = [...list.matchAll(/"([^"]+)"/g)].map(m => m[1])
  expect(words).toContain('summary')
  for (const [code, { translation }] of Object.entries(resources)) {
    const request = translation.chat.summaryRequest
    expect(request, code).toContain('{title}')
    expect(words.filter(word => request.toLowerCase().includes(word)), code).not.toEqual([])
  }
})

const source = (fs.readdirSync(src, { recursive: true }) as string[])
  .filter(f => /\.tsx?$/.test(f) && !/\.test\.tsx?$/.test(f) && !f.startsWith(path.join('lib', 'locales')))
  .map(f => fs.readFileSync(path.join(src, f), 'utf-8'))
  .join('\n')

it('has every text that is asked for', () => {
  const asked = [...source.matchAll(/\bt\(\s*['"]([\w.]+)['"]/g)].map(m => m[1])
  expect(asked.length).toBeGreaterThan(500)
  const known = getKeys(enUS)
  expect(asked.filter(key => !known.some(k => k === key || k.startsWith(`${key}.`)))).toEqual([])
})

it('shows every text somewhere', () => {
  // t('a.b.c'), t(`a.b.${x}`) or enUS.a.b, which ErrorBoundary reads as t?.a?.b.
  const named = new Set(
    [...source.matchAll(/(?:['"`]|\bt\??\.)([a-zA-Z_]\w*(?:\??\.\w+)+)/g)].map(m => m[1].replaceAll('?.', '.')),
  )
  // A named group shows all of its texts; a whole section does not count.
  const isNamed = (key: string) => {
    const parts = key.split('.')
    return parts.some((_, i) => i > 0 && named.has(parts.slice(0, i + 1).join('.')))
  }

  expect(getKeys(enUS).filter(key => !isNamed(key))).toEqual([])
})
