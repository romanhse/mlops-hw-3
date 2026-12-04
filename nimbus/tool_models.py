"""Version 1 schemas for the domain HTTP boundary."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class AccountArgs(StrictModel):
    pass


ServiceID = Literal["upload", "search", "auth"]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
TicketID = Annotated[str, StringConstraints(pattern=r"^T[0-9A-Za-z-]{1,63}$", max_length=64)]


class StatusArgs(StrictModel):
    service_id: ServiceID


class TicketArgs(StrictModel):
    ticket_id: TicketID


class ProposalFields(StrictModel):
    service_id: ServiceID
    subject: Text = Field(max_length=240)
    description: Text = Field(max_length=4000)
    priority: Literal["P1", "P2", "P3"]


class CreateArgs(ProposalFields):
    idempotency_key: Text = Field(max_length=128)


class AccountResult(StrictModel):
    tenant_id: Text
    name: Text
    plan: Text
    region: Text
    storage_used_gib: int
    storage_limit_gib: int


class StatusResult(StrictModel):
    service_id: ServiceID
    region: Text
    status: Text
    incident_id: str | None
    description: Text


class TicketResult(ProposalFields):
    ticket_id: TicketID
    user_id: Text
    tenant_id: Text
    status: Text


TOOLS = {
    "get_account": (AccountArgs, AccountResult),
    "get_service_status": (StatusArgs, StatusResult),
    "get_ticket": (TicketArgs, TicketResult),
    "create_ticket": (CreateArgs, TicketResult),
}
