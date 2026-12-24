import http from 'node:http'
import { createRequire } from 'node:module'
import net, { type AddressInfo } from 'node:net'
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

// The way `node -r` loads it.
createRequire(import.meta.url)('../../forwarded-for.js')

describe('who asked, as the API is told', () => {
  const seen: unknown[] = []
  // Without an address it listens on IPv6 as well, like a server started by hand.
  const server = http.createServer((req, res) => {
    seen.push(req.headers['x-forwarded-for'])
    res.end()
  })
  let port: number

  beforeAll(async () => {
    await new Promise<void>((ready) => server.listen(0, ready))
    port = (server.address() as AddressInfo).port
  })
  afterAll(() => server.close())
  beforeEach(() => {
    seen.length = 0
  })

  it('is the address of the browser', async () => {
    await fetch(`http://127.0.0.1:${port}`)
    expect(seen).toEqual(['127.0.0.1'])
  })

  it('stands after what the browser, or nginx, wrote into the header', async () => {
    await fetch(`http://127.0.0.1:${port}`, { headers: { 'X-Forwarded-For': '6.6.6.6' } })
    expect(seen).toEqual(['6.6.6.6, 127.0.0.1'])
  })

  it('is not the word of a browser that hung up before its address was read', async () => {
    const socket = net.connect(port, '127.0.0.1')
    socket.on('error', () => {})
    socket.write('GET / HTTP/1.1\r\nHost: x\r\nX-Forwarded-For: 6.6.6.6\r\n\r\n', () => socket.resetAndDestroy())
    await vi.waitFor(() => expect(seen).toHaveLength(1))
    expect(seen[0]).not.toBe('6.6.6.6')
  })
})
