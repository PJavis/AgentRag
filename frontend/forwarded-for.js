// Tells the API who asked: adds the address of the peer to X-Forwarded-For, as nginx
// does. Next.js passes /api on without it, so the rate limit counted all browsers as one,
// and believed any address that a browser wrote into the header itself.
// Load it before the server is created: node -r ./forwarded-for.js server.js
const http = require('http');

const createServer = http.createServer;

http.createServer = (...args) =>
  createServer(...args).prependListener('request', (req) => {
    // Listening on IPv6 gives ::ffff:10.0.0.7 for the IPv4 address 10.0.0.7.
    const peer = req.socket.remoteAddress?.replace(/^::ffff:/, '');
    const sent = req.headers['x-forwarded-for'];
    if (peer) {
      req.headers['x-forwarded-for'] = sent ? `${sent}, ${peer}` : peer;
    } else {
      // It hung up right after sending: nothing here vouches for what it wrote.
      delete req.headers['x-forwarded-for'];
    }
  });
