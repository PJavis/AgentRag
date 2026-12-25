import remarkGfm, { type Options } from 'remark-gfm'

/** Tables, task lists and ~~struck out~~ text. A single "~" stays: in "25~50 mg, 2~3 lần" it means "to". */
export const gfm: [typeof remarkGfm, Options] = [remarkGfm, { singleTilde: false }]

/** What raw HTML may put on the page. Everything else is a risk: React moves scripts, styles and
 *  redirects into the head, where they work, and a page in an <iframe> can read the sign-in. */
export const HARMLESS_ELEMENTS = (
  'h1 h2 h3 h4 h5 h6 p div section span br hr wbr blockquote pre code kbd samp var a img figure figcaption ' +
  'ul ol li dl dt dd table caption colgroup col thead tbody tfoot tr th td details summary input ' +
  'b strong i em u s del ins mark small sub sup abbr cite dfn q bdi bdo ruby rt rp time svg path'
).split(' ')

const HARMLESS_ATTRIBUTES = new Set((
  'id href title src alt width height align start reversed colSpan rowSpan span open dir lang cite dateTime ' +
  // of what Markdown and the preview add themselves
  'tabIndex ariaHidden ariaLabel ariaDescribedBy dataFootnotes dataFootnoteRef dataFootnoteBackref data-code ' +
  'viewBox version fill fillRule d'
).split(' '))
const PREVIEW_CLASS = /^(anchor|copied|octicon.*|language-.*|markdown-alert.*|contains-task-list|task-list-item|footnotes|sr-only|data-footnote-backref)$/

interface HtmlNode {
  tagName?: string
  properties?: Record<string, unknown>
  children?: HtmlNode[]
}

/** With a style or one of our own classes an element could cover the page and ask for a password. */
export const harmlessAttributes = () => function clean(node: HtmlNode) {
  if (node.properties) {
    const { class: name, className = name, checked } = node.properties
    node.properties = node.tagName === 'input'
      ? { type: 'checkbox', checked: Boolean(checked), disabled: true } // of a task list
      : Object.fromEntries(Object.entries(node.properties).filter(([key]) => HARMLESS_ATTRIBUTES.has(key)))
    const classes = [className ?? []].flat().join(' ').split(' ').filter(c => PREVIEW_CLASS.test(c))
    if (classes.length) node.properties.className = classes
  }
  node.children?.forEach(clean)
}
