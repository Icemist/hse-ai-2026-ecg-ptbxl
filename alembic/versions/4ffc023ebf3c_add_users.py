"""add users

Revision ID: 4ffc023ebf3c
Revises: 0001_create_predictions
Create Date: 2026-12-13 12:13:45.400782

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "4ffc023ebf3c"
down_revision: str | None = "0001_create_predictions"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("hashed_password", sa.String(length=255), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_users_email"), ["email"], unique=True)

    # У записей из 0001 нет сведений о владельце. Не назначаем их первому пользователю.
    if op.get_bind().dialect.name == "sqlite":
        # Нативное добавление nullable FK не пересоздаёт predictions: иначе SQLite
        # с foreign_keys=ON удалил бы дочерние prediction_labels через CASCADE.
        op.execute(
            "ALTER TABLE predictions ADD COLUMN user_id INTEGER "
            "CONSTRAINT fk_predictions_user_id_users REFERENCES users (id)"
        )
        op.create_index("ix_predictions_user_id", "predictions", ["user_id"])
    else:
        with op.batch_alter_table("predictions", schema=None) as batch_op:
            batch_op.add_column(sa.Column("user_id", sa.Integer(), nullable=True))
            batch_op.create_index(batch_op.f("ix_predictions_user_id"), ["user_id"], unique=False)
            batch_op.create_foreign_key(
                "fk_predictions_user_id_users", "users", ["user_id"], ["id"]
            )


def downgrade() -> None:
    if op.get_bind().scalar(
        sa.text("SELECT EXISTS (SELECT 1 FROM predictions) OR EXISTS (SELECT 1 FROM users)")
    ):
        raise RuntimeError(
            "Cannot remove users or prediction ownership from a populated database. "
            "Keep this revision or prepare an explicit data-preserving migration."
        )
    # SQLite не сохраняет имя inline FK при отражении; даём ему то же имя для DROP.
    with op.batch_alter_table(
        "predictions",
        schema=None,
        naming_convention={"fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s"},
    ) as batch_op:
        batch_op.drop_constraint("fk_predictions_user_id_users", type_="foreignkey")
        batch_op.drop_index(batch_op.f("ix_predictions_user_id"))
        batch_op.drop_column("user_id")

    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_users_email"))

    op.drop_table("users")
