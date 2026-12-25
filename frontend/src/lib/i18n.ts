import i18n from 'i18next'
import { initReactI18next } from 'react-i18next'
import LanguageDetector from 'i18next-browser-languagedetector'
import { resources } from './locales'

const codes = Object.keys(resources)

/**
 * Browsers report "vi" or "en-GB"; the texts are kept under "vi-VN" and "en-US".
 * Hong Kong and Macau write Chinese in the same script as Taiwan.
 */
const closest = (lng: string) =>
  codes.find((code) => code === lng) ??
  (/^zh-(HK|MO|Hant)\b/.test(lng) ? 'zh-TW' : undefined) ??
  codes.find((code) => code.split('-')[0] === lng.split('-')[0]) ??
  lng

i18n.on('languageChanged', (lng) => {
  if (typeof document !== 'undefined') document.documentElement.lang = lng
})

i18n
  .use(LanguageDetector)
  .use(initReactI18next)
  .init({
    resources,
    fallbackLng: 'en-US',
    supportedLngs: codes,
    // Never return `null` for missing keys — template literals interpolate
    // it as the literal string "null" (S6 fix for the placeholder bug).
    returnNull: false,
    returnEmptyString: false,
    parseMissingKeyHandler: (key) => key,
    interpolation: {
      escapeValue: false, // react already safes from xss
    },
    react: {
      useSuspense: false,
    },
    detection: {
      order: ['localStorage', 'navigator'],
      caches: ['localStorage'],
      convertDetectedLanguage: closest,
    },
  })

export default i18n
