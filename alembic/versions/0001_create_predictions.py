"""create predictions and prediction_labels

Revision ID: 0001_create_predictions
Revises:
Create Date: 2025-01-01 00:00:00

"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0001_create_predictions"
down_revision = None
branch_labels = None
depends_on = None

def upgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("sampling_rate", sa.Integer(), nullable=False),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("top_label", sa.String(length=16), nullable=True),
        sa.Column("top_probability", sa.Float(), nullable=True),
        sa.Column("request_hash", sa.String(length=64), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_predictions_created_at", "predictions", ["created_at"])
    op.create_index(
        "ix_predictions_model_version_created_at",
        "predictions",
        ["model_version", "created_at"],
    )
    op.create_index("ix_predictions_request_hash", "predictions", ["request_hash"])

    op.create_table(
        "prediction_labels",
        sa.Column("prediction_id", sa.Integer(), nullable=False),
        sa.Column("label", sa.String(length=16), nullable=False),
        sa.Column("probability", sa.Float(), nullable=False),
        sa.Column("flagged", sa.Boolean(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["prediction_id"], ["predictions.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("prediction_id", "label"),
    )
    op.create_index(
        "ix_prediction_labels_label_flagged",
        "prediction_labels",
        ["label", "flagged"],
    )


def downgrade() -> None:
    op.drop_index("ix_prediction_labels_label_flagged", table_name="prediction_labels")
    op.drop_table("prediction_labels")
    op.drop_index("ix_predictions_request_hash", table_name="predictions")
    op.drop_index("ix_predictions_model_version_created_at", table_name="predictions")
    op.drop_index("ix_predictions_created_at", table_name="predictions")
    op.drop_table("predictions")
