/**
 * Where the reader is. Compare it with the value from before a slow request:
 * whoever has gone on by then stays there. Without the hash, because a link
 * inside a text does not lead away from it.
 */
export const address = () => window.location.pathname + window.location.search
