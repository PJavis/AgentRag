"""add what the API left out of a database it created itself

Revision ID: 2026122301
Revises: 2026112801
Create Date: 2026-12-23 00:00:00.000000

The API used to create missing tables at startup from the models it had loaded.
It never loaded the ontology model, so such a database has no ontology_terms and
no pg_trgm, and it lacks the indexes and defaults that only the migrations named.
Every step here does nothing where the thing already exists.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql


revision: str = "2026122301"
down_revision: Union[str, Sequence[str], None] = "2026112801"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    # The same as 2026051501 and 2026051502 make it.
    op.create_table(
        "ontology_terms",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("canonical", sa.String(255), nullable=False),
        sa.Column("canonical_norm", sa.String(255), nullable=False),
        sa.Column("synonyms", postgresql.JSONB, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("system_tag", sa.String(32), nullable=True),
        sa.Column("specialty_tags", postgresql.JSONB, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column(
            "parent_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("ontology_terms.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("icd10_code", sa.String(16), nullable=True),
        sa.Column("source", sa.String(16), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        if_not_exists=True,
    )
    for index in (
        "ix_ontology_canonical_norm ON ontology_terms (canonical_norm)",
        "ix_ontology_icd10 ON ontology_terms (icd10_code)",
        "ix_ontology_synonyms_gin ON ontology_terms USING GIN (synonyms)",
        "ix_ontology_canonical_trgm ON ontology_terms USING GIN (canonical_norm gin_trgm_ops)",
        "ix_chat_messages_conversation_created ON chat_messages (conversation_id, created_at)",
        "ix_conversations_user_id ON conversations (user_id)",
        "ix_documents_user_id ON documents (user_id)",
        "ix_event_log_user_created ON event_log (user_id, created_at DESC)",
        "ix_event_log_type_created ON event_log (event_type, created_at DESC)",
        "ix_event_log_target_id ON event_log (target_id) WHERE target_id IS NOT NULL",
    ):
        op.execute(f"CREATE INDEX IF NOT EXISTS {index}")
    op.alter_column("event_log", "created_at", nullable=False)
    op.alter_column("event_log", "id", server_default=sa.text("gen_random_uuid()"))
    op.alter_column("event_log", "payload", server_default=sa.text("'{}'::jsonb"))
    op.alter_column("users", "is_admin", server_default=sa.text("false"))


def downgrade() -> None:
    """Nothing: all of it belongs to earlier migrations, which take it away."""
