from sqlmodel import SQLModel, Field
from datetime import datetime, timezone
from app.schemas.fit import JobStatus


class FitJob(SQLModel, table=True):
    id: str = Field(
        primary_key=True,
        index=True,
        description="The unique identifier for the fitting job id.",
    )
    status: JobStatus = Field(
        default=JobStatus.pending, description="The current status of the fitting job."
    )  # pending, processing, completed, failed
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        index=True,
        description="The timestamp when the fitting job was created.",
    )
    meta_json: str | None = Field(
        default=None,
        description="The JSON string containing source position metadata about the fitting job.",
    )
    request_json: str | None = Field(
        default=None,
        description="The JSON string containing the fitting request parameters.",
    )
    result_json: str | None = Field(
        default=None,
        description="The JSON string containing the fitting results, if available.",
    )
    error_msg: str | None = Field(
        default=None, description="The error message if the fitting job failed."
    )
    spectrum_json: str | None = Field(
        default=None, description="The JSON string containing the extracted spectrum."
    )
    user: str | None = Field(
        default=None, index=True, description="The user who submitted this job."
    )
