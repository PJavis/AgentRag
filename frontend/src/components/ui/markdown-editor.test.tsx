import { configure, render, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { MarkdownEditor } from './markdown-editor'

// The editor is loaded when it is first shown, which takes seconds on a busy machine.
configure({ asyncUtilTimeout: 10_000 })
vi.setConfig({ testTimeout: 30_000 })

/** The preview of a note, as whoever opens the note sees it. */
async function preview(note: string) {
  const { container } = render(<MarkdownEditor value={note} preview="preview" />)
  await waitFor(() => expect(container.querySelector('.wmde-markdown')).toHaveTextContent('Metformin'))
  return container.querySelector('.wmde-markdown')!
}

const attributes = (root: Element) =>
  new Set([...root.querySelectorAll('*')].flatMap(e => e.getAttributeNames()))

it.each([
  ['a page of its own', '<iframe srcdoc="<script>parent.seen = 1</script>"></iframe><object data="x"></object><embed src="x">'],
  ['a script, which React moves into the head', '<script async src="data:text/javascript,seen=1"></script>'],
  ['a style, title, link or redirect, which it moves there too',
    '<style href="s" precedence="high">body{display:none}</style><title>Đăng nhập</title><meta http-equiv="refresh" content="0;url=//x"><link rel="stylesheet" href="//x" precedence="high">'],
  ['a form that asks for a password', '<form action="//x"><input type="password" name="p"><button formaction="//x">Gửi</button><textarea></textarea></form>'],
  ['a drawing with a script', '<svg><script>seen=1</script><foreignObject><iframe></iframe></foreignObject><a xlink:href="javascript:seen=1"><animate attributeName="href" values="javascript:seen=1"/></a></svg>'],
])('does not put %s into the page', async (_, html) => {
  const head = document.head.innerHTML
  const shown = await preview(`Metformin ${html}\n\n${html}\n\n500 mg`)
  expect(document.head.innerHTML).toBe(head)
  expect(document.title).toBe('')
  expect(shown.querySelector('iframe, object, embed, script, style, title, meta, link, form, button, textarea, foreignObject, animate')).toBeNull()
  expect([...shown.querySelectorAll('input')].filter(i => i.type !== 'checkbox' || !i.disabled)).toEqual([])
  expect(shown).toHaveTextContent('500 mg')
})

it('takes from HTML in a note what could cover the page, listen or break the preview', async () => {
  const shown = await preview([
    '<div class="fixed inset-0 z-50" style="position:fixed;inset:0" onclick="seen=1" ref="x" popover>Metformin</div>',
    '',
    '**500 mg**<!--rehype:style=position:fixed&className=fixed&dangerouslySetInnerHTML=x&onClick=x-->',
    '',
    '<a href="//x" target="top" rel="opener">eGFR</a>',
  ].join('\n'))
  expect([...attributes(shown)]).toEqual(['href'])
  expect(shown.querySelector('strong')).toHaveTextContent('500 mg')
})

it('keeps the text of an element that it does not show', async () => {
  expect(await preview('<center><font color="red">Metformin 500 mg</font></center>')).toHaveTextContent('Metformin 500 mg')
})

it('shows an ordinary note in full', async () => {
  const shown = await preview(`# Metformin

| Liều | eGFR |
|:-:|--:|
| 500 mg<br>2 lần | \\> 45 |

- [x] uống sau ăn

> [!WARNING]
> Nhiễm toan lactic[^1]

[Phác đồ](https://a.vn "ADA") ![Biểu đồ](/images/a.png) H<sub>2</sub>O, 10<sup>9</sup>/L, <mark>chú ý</mark> <kbd>Ctrl</kbd> <u>u</u> <img src="b.png" width="80">

<details open><summary>Thêm</summary>

nội dung

</details>

\`\`\`python
print("x")
\`\`\`

---

[^1]: Hiếm gặp.`)
  const one = (selector: string) => {
    expect(shown.querySelector(selector), selector).not.toBeNull()
    return shown.querySelector<HTMLElement>(selector)!
  }
  one('h1#metformin > a.anchor[aria-hidden="true"] > svg.octicon-link > path[d]')
  expect(one('th').style.textAlign).toBe('center')
  one('td > br')
  one('ul.contains-task-list > li.task-list-item > input[type=checkbox]:checked:disabled')
  one('div.markdown-alert.markdown-alert-warning > p.markdown-alert-title > svg.octicon > path[d]')
  one('a[href="https://a.vn"][title=ADA]')
  one('img[src="/images/a.png"][alt="Biểu đồ"]')
  one('img[src="b.png"][width="80"]')
  one('details[open] > summary')
  one('pre.language-python > code.language-python .token.string')
  expect(one('pre > .copied').dataset.code).toContain('print("x")')
  one('hr')
  one('a#user-content-fnref-1[data-footnote-ref]')
  one('section.footnotes a[href="#user-content-fnref-1"].data-footnote-backref')
  expect([...shown.querySelectorAll('sub, sup, mark, kbd, u')].map(e => e.textContent))
    .toEqual(['1', '2', '9', 'chú ý', 'Ctrl', 'u'])
})
