"""Public account and administrator request contracts."""

import re
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints, field_validator, model_validator

Role = Literal["engineer", "administrator"]
Status = Literal["pending", "active", "inactive"]
Email = Annotated[str, StringConstraints(strip_whitespace=True, max_length=254)]
Password = Annotated[SecretStr, Field(min_length=15, max_length=128)]
ExistingPassword = Annotated[SecretStr, Field(min_length=1, max_length=128)]
EMAIL_PATTERN = re.compile(r"[a-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@[a-z0-9-]+(?:\.[a-z0-9-]+)+", re.ASCII)


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    email: Email
    password: ExistingPassword

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.lower()


class Registration(Credentials):
    password: Password
    full_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=120)]

    @field_validator("email")
    @classmethod
    def check_email(cls, value: str) -> str:
        if not EMAIL_PATTERN.fullmatch(value):
            raise ValueError("Enter a valid email address.")
        return value

    @field_validator("full_name")
    @classmethod
    def check_name(cls, value: str) -> str:
        if any(not character.isprintable() for character in value):
            raise ValueError("Enter a printable name.")
        return value


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    current_password: ExistingPassword
    new_password: Password


class UserProfile(BaseModel):
    user_id: UUID
    email: str
    full_name: str
    role: Role
    status: Status
    created_at: int
    updated_at: int
    last_login_at: int | None


class SessionInfo(BaseModel):
    user: UserProfile
    csrf_token: str
    expires_at: int


class AccountUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["active", "inactive"] | None = None
    role: Role | None = None

    @model_validator(mode="after")
    def require_change(self):
        if self.status is None and self.role is None:
            raise ValueError("Specify a status or role.")
        return self


class LegacyAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    engineer_id: UUID


class SecurityEvent(BaseModel):
    event_id: int
    at: int
    event_type: str
    actor_id: UUID | None
    target_user_id: UUID | None
    inspection_id: UUID | None
    outcome: str
    request_id: str


class LegacyRecord(BaseModel):
    inspection_id: UUID
    inspected_at_utc: str
