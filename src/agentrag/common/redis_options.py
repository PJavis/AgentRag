"""How this app connects to Redis (Valkey)."""

# It answers in milliseconds. One that accepts a connection and then says nothing (a
# paused container, a host that is gone) has to count as failed: the request limit asks
# it before every request, and without a time limit no request ever came back.
REDIS_OPTIONS = {"decode_responses": True, "socket_connect_timeout": 2, "socket_timeout": 2}
