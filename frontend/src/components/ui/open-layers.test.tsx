import fs from 'fs'
import path from 'path'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { beforeEach, expect, it, onTestFinished, vi } from 'vitest'
import { CommandPalette } from '@/components/common/CommandPalette'
import { AlertDialog, AlertDialogContent, AlertDialogDescription, AlertDialogTitle, AlertDialogTrigger } from './alert-dialog'
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from './dialog'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from './dropdown-menu'
import { Select, SelectContent, SelectItem, SelectTrigger } from './select'

vi.mock('@/lib/hooks/use-notebooks', () => ({ useNotebooks: () => ({ data: [], isLoading: false }) }))
// jsdom does not have it; the palette and the lists call it
Element.prototype.scrollIntoView = () => {}

const menu = (
  <DropdownMenu>
    <DropdownMenuTrigger>more</DropdownMenuTrigger>
    <DropdownMenuContent><DropdownMenuItem>delete</DropdownMenuItem></DropdownMenuContent>
  </DropdownMenu>
)
const list = (
  <Select>
    <SelectTrigger>more</SelectTrigger>
    <SelectContent><SelectItem value="a">a</SelectItem></SelectContent>
  </Select>
)
const question = (
  <AlertDialog>
    <AlertDialogTrigger>more</AlertDialogTrigger>
    <AlertDialogContent>
      <AlertDialogTitle>delete?</AlertDialogTitle>
      <AlertDialogDescription>for good</AlertDialogDescription>
    </AlertDialogContent>
  </AlertDialog>
)
const windowWith = (content: ReactNode) => (
  <Dialog>
    <DialogTrigger>window</DialogTrigger>
    <DialogContent><DialogTitle>title</DialogTitle>{content}</DialogContent>
  </Dialog>
)

async function open(button: string, role: string) {
  // Menus and lists open with a key, windows with a click.
  fireEvent.keyDown(screen.getByText(button), { key: 'ArrowDown' })
  fireEvent.click(screen.getByText(button))
  await screen.findByRole(role)
}

const press = (init: KeyboardEventInit) => fireEvent.keyDown(document.activeElement!, init)
const isGone = (role: string) => waitFor(() => expect(screen.queryByRole(role)).toBeNull())
const pageTakesClicks = () => document.body.style.pointerEvents !== 'none'

// A test that fails leaves the page locked for the next one.
beforeEach(() => { document.body.style.pointerEvents = '' })

// No click on the page worked any more, until it was loaded again.
it('takes clicks again after the palette was opened over a menu', async () => {
  render(<>{menu}<CommandPalette /></>)
  await open('more', 'menu')
  press({ key: 'k', ctrlKey: true })
  await screen.findByRole('dialog')
  expect(pageTakesClicks()).toBe(false)

  press({ key: 'Escape' })
  press({ key: 'Escape' })
  await isGone('dialog')
  await isGone('menu')
  expect(pageTakesClicks()).toBe(true)
})

// Escape closed the window as well, and then no click on the page worked either.
it.each([
  ['a list', 'listbox', list],
  ['a menu', 'menu', menu],
  ['a question', 'alertdialog', question],
])('closes only %s with Escape, not the window under it', async (_, role, content) => {
  render(windowWith(content))
  await open('window', 'dialog')
  await open('more', role)

  press({ key: 'Escape' })
  await isGone(role)
  expect(screen.getByRole('dialog')).toHaveAttribute('data-state', 'open')

  press({ key: 'Escape' })
  await isGone('dialog')
  expect(pageTakesClicks()).toBe(true)
})

// The window of a document goes as soon as the document is deleted from its menu. The page stayed locked then with version
// 1.1.11 of react-dismissable-layer, which these releases ask for: see "overrides" in package.json.
it('takes clicks again when a window goes while a menu in it still fades out', async () => {
  const fading = document.head.appendChild(document.createElement('style'))
  onTestFinished(() => fading.remove())
  fading.textContent = '[role=menu][data-state=closed] { animation-name: fading }'
  const { rerender } = render(windowWith(menu))
  await open('window', 'dialog')
  await open('more', 'menu')

  fireEvent.click(screen.getByText('delete'))
  expect(screen.getByRole('menu')).toHaveAttribute('data-state', 'closed')
  rerender(<></>)
  expect(pageTakesClicks()).toBe(true)
})

// These packages know what is open, what is on top and where the focus is. A second copy knows only what it opened itself.
// The packages of @radix-ui that use them bring copies along when they are of different releases: update those together.
it('has one copy of the packages that know what is open', () => {
  const shared = ['@radix-ui/react-dismissable-layer', '@radix-ui/react-focus-guards', '@radix-ui/react-focus-scope']
  const lock = JSON.parse(fs.readFileSync(path.resolve(__dirname, '../../../package-lock.json'), 'utf-8'))
  const installed = Object.keys(lock.packages).map((place) => place.split('node_modules/').at(-1)!)
  expect(installed.filter((name) => shared.includes(name)).sort()).toEqual(shared)
})
