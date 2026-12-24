"""How to read a row that somebody may be deleting at this moment.

A delete of a source or a notebook is open for as long as the search index takes, and its
rows can be read until it commits. Read one with one of these before it is changed or before
something new points at it: `session.get(Document, id, with_for_update=STAYS)`. That waits
for the end of an open delete and then finds nothing, and a later delete waits for the
commit of the reader.

Rows of notebooks come before rows of documents, and each kind in the order of the ids. A
notebook that is deleted with its documents goes that way, and Postgres has to end one of
two transactions that go opposite ways."""

#: Something new will point at it.
STAYS = {"read": True, "key_share": True}
#: It will be changed. Nobody else changes it meanwhile.
CHANGES = {"key_share": True}
