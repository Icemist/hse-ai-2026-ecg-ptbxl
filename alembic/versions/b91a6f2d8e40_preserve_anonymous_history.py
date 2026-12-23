"""Preserve predictions whose owner was not recorded before authentication.

Revision ID: b91a6f2d8e40
Revises: 4ffc023ebf3c
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "b91a6f2d8e40"
down_revision = "4ffc023ebf3c"
branch_labels = None
depends_on = None


def _set_owner_nullable(nullable: bool) -> None:
    connection = op.get_bind()
    column = next(
        c for c in sa.inspect(connection).get_columns("predictions") if c["name"] == "user_id"
    )
    if column["nullable"] == nullable:
        return
    if connection.dialect.name != "sqlite":
        op.alter_column("predictions", "user_id", existing_type=sa.Integer(), nullable=nullable)
        return

    # SQLite меняет nullable только пересозданием таблицы. FK временно выключены,
    # чтобы DROP старой predictions не удалил её prediction_labels через CASCADE.
    # Весь перенос таблицы выполняется в одной явной транзакции SQLite.
    with op.get_context().autocommit_block():
        connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
        try:
            connection.exec_driver_sql("BEGIN")
            try:
                with op.batch_alter_table("predictions") as batch_op:
                    batch_op.alter_column("user_id", existing_type=sa.Integer(), nullable=nullable)
                if connection.exec_driver_sql("PRAGMA foreign_key_check").first() is not None:
                    raise RuntimeError(
                        "Foreign key check failed while preserving prediction history"
                    )
                connection.exec_driver_sql("COMMIT")
            except BaseException:
                connection.exec_driver_sql("ROLLBACK")
                raise
        finally:
            connection.exec_driver_sql("PRAGMA foreign_keys=ON")


def upgrade() -> None:
    # Также исправляет базы, в которых прежняя версия 4ffc уже создала NOT NULL.
    _set_owner_nullable(True)


def downgrade() -> None:
    if op.get_bind().scalar(
        sa.text("SELECT EXISTS (SELECT 1 FROM predictions WHERE user_id IS NULL)")
    ):
        raise RuntimeError(
            "Cannot restore NOT NULL user_id while anonymous predictions exist. "
            "Their owners are unknown; no rows were deleted or reassigned."
        )
    _set_owner_nullable(False)
