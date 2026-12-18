"""Who is asking? Tools check this in code. It must come from the login, never from chat text."""
from dataclasses import dataclass

ROLES = {"visitor", "patient", "doctor", "nurse", "admin"}
STAFF = {"doctor", "nurse", "admin"}


class ToolError(Exception):
    """Base class. The message is written to be safe to show to the person."""


class PermissionDenied(ToolError):
    pass


class NotFound(ToolError):
    pass


class InvalidRequest(ToolError):
    pass


class SlotTaken(ToolError):
    pass


@dataclass(frozen=True)
class Caller:
    """The person on the other end. `visitor` means not signed in."""
    role: str = "visitor"
    patient_id: int | None = None
    doctor_id: int | None = None

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"unknown role: {self.role!r}")
        if self.role == "patient" and self.patient_id is None:
            raise ValueError("a patient caller needs a patient_id")
        if self.role == "doctor" and self.doctor_id is None:
            raise ValueError("a doctor caller needs a doctor_id")