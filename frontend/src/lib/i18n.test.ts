import { expect, it, vi } from 'vitest'
import { enUS } from 'date-fns/locale'
import { languages, resources } from './locales'
import { getDateLocale } from './utils/date-locale'

// Browsers report "vi" or "en-GB"; the texts are kept under "vi-VN" and "en-US".
it.each([
  ['vi', 'vi-VN'], ['vi-VN', 'vi-VN'], ['en-GB', 'en-US'], ['de', 'en-US'],
  ['zh', 'zh-CN'], ['zh-SG', 'zh-CN'], ['zh-Hans-HK', 'zh-CN'],
  ['zh-TW', 'zh-TW'], ['zh-HK', 'zh-TW'], ['zh-MO', 'zh-TW'], ['zh-Hant', 'zh-TW'], ['zh-Hant-HK', 'zh-TW'],
])(
  'a browser in %s gets the interface in %s', async (browser, shown) => {
    vi.resetModules()
    localStorage.removeItem('i18nextLng') // the choice of an earlier visit
    vi.spyOn(navigator, 'languages', 'get').mockReturnValue([browser])
    const { default: i18n } = await import('./i18n')
    expect(i18n.resolvedLanguage).toBe(shown)
    expect(document.documentElement.lang).toBe(shown)
  })

it('offers every language it has, each with its own dates', () => {
  expect(languages.map((l) => l.code).sort()).toEqual(Object.keys(resources).sort())
  expect(languages.filter((l) => getDateLocale(l.code) === enUS).map((l) => l.code)).toEqual(['en-US'])
})
