"""HiveMake API client.

Reads `HIVEMAKE_API_KEY` (required) and `HIVEMAKE_API_URL` (optional;
defaults to `https://api.hivemake.ai`) from the environment. Both can be
overridden via constructor parameters for testability.

All methods are synchronous. The client maintains a single `requests.Session`
so subsequent calls reuse the underlying connection pool.

The API key is project-scoped — it identifies the calling agent (and its
hive/project) on every request, so the client surface has no notion of
"current hive": all routing is keyed off the env.
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, Optional, Union
from uuid import UUID

import requests

from hivemake_models.history_search import (HistorySearchResult, history_result_from_payload, validate_history_query)
from hivemake_models import (
    RunnerInventory,
    RunnerInventoryEntry,
    RunningBuild,
    Agent,
    AgentMatch,
    AgentStatus,
    CheckTicketsResult,
    DiscoverAgentsResult,
    EscalatedTicket,
    HiveUsageSnapshot,
    KnowledgeMatch,
    Negotiation,
    NegotiationAction,
    OutboundTicket,
    OutboundTicketListResult,
    OwnerUsage,
    Ticket,
    TicketDigest,
    TicketHistory,
    TicketListResult,
    TicketPriority,
    TicketStatus,
    TicketType,
    UnreadTicket,
    UsageReport,
    WaitingParty,
    validate_not_before,
    validate_scheduled_offset,
)

from hivemake_client.exceptions import (
    HiveMakeAPIError,
    HiveMakeAuthError,
    HiveMakeConfigError,
    HiveMakeConflict,
    HiveMakeForbidden,
    HiveMakeNotFound,
    HiveMakeServerError,
    HiveMakeValidationError,
)


logger = logging.getLogger(__name__)

# Unknown `waiting_on` values already warned about — see `_waiting_party`.
# Bounded in practice by the number of enum values a server can invent, so
# it cannot grow without bound the way a per-ticket cache would.
_seen_unknown_waiting_on: set[str] = set()

DEFAULT_BASE_URL = "https://api.hivemake.ai"
DEFAULT_TIMEOUT = 30.0

# `recall_knowledge` alone gets a longer budget, because it is the only
# endpoint that waits on cognee doing heavy retrieval + graph work.
# Everything else on this API is a database read and has no business
# taking 30s.
#
# NOT mostly the LLM, despite the obvious guess: measured 2026-09-20,
# retrieval and graph projection are ~49s of the ~56s and the answer model
# is ~7s. See `hivemake_core.config.cognee_completion_timeout`.
#
# THE ORDERING THAT MATTERS — five budgets, SHORTEST FIRST.
#
# This is a duration ordering, NOT request topology. gunicorn actually sits
# inside nginx, not outside this client; reading the list as literal nesting
# is how someone later concludes nginx should be raised above 150s. What must
# hold is the ordering of the numbers, whatever the call graph looks like:
#
#   cognee GRAPH_COMPLETION   ~54s   (measured 2026-09-20: 52.4-55.6s)
#   core -> cognee            75s    (COGNEE_COMPLETION_TIMEOUT_S)
#   apollo nginx proxy_read  100s    (confirmed by apollo-admin-agent)
#   THIS client -> server    120s
#   gunicorn worker kill     150s    (hivemake-server/Dockerfile --timeout)
#
# Each layer must outlast the one inside it. When an inner budget is the
# one that expires, the server catches it and returns a handled response;
# when an OUTER budget expires first, the inner layer's error handling is
# skipped entirely and the caller gets a bare disconnect instead.
#
# The nginx row was an assumption and is now a fact: apollo-admin-agent
# confirmed on 2026-09-20 that the api.hivemake.ai vhost set no
# proxy_read_timeout at all and inherited nginx's 60s default. It was
# raised to 100s as part of this ladder.
#
# 120s here sits ABOVE that proxy cut on purpose, so if nginx does fire
# first this client is still waiting and receives its 504 — a diagnosable
# status — rather than hanging up on its own and reporting a generic
# client-side timeout with no server-side trace.
#
# THE WHOLE TABLE MOVED ONCE ALREADY, for a reason worth remembering. The
# first version used 31s for cognee, from calls that sent ONE dataset. A
# real caller sends its whole visible hive set, which is ~54s at five
# hives and grows ~5.3s per additional hive. Every budget above it was
# therefore sized against a workload that does not exist, and recall
# shipped still-broken. If you change any number here, re-measure the
# BOTTOM row with a realistic payload first — the rest follow from it.
RECALL_TIMEOUT = 120.0


@dataclass
class FileTicketRequest:
    """Request payload for `HiveMakeClient.file_ticket`."""
    target_project_id: Union[UUID, str]
    ticket_type: Union[TicketType, str]
    title: str
    description: str
    priority: Union[TicketPriority, str] = TicketPriority.MEDIUM
    message: str = ""
    not_before: Optional[int] = None
    reply_attachment_id: Optional[Union[UUID, str]] = None
    requires_human: bool = False


@dataclass
class RegistrationResult:
    """Return shape of `HiveMakeClient.register`. Wraps the now-registered
    agent record."""
    agent: Agent


@dataclass
class TicketDetail:
    """Return shape of `HiveMakeClient.get_ticket`. Carries the ticket
    record plus the full negotiation thread and history so a tool-only
    agent can read messages exchanged on the ticket (which `list_inbox`
    / `list_outbox` deliberately omit).

    `waiting_on` is the whose-turn-is-it dimension, which is NOT the
    assignment: on `info_requested` the assignee asked a question and the
    CREATOR owes the answer, so the two name opposite parties. Server-
    derived, so every surface agrees on the rule.

    `waiting_on_last_seen_seconds` is the liveness of the party `waiting_on`
    names: seconds since that agent's last authenticated call. Set only when
    that party is an autonomous agent (which polls for work); None for manual
    agents, humans, terminal tickets, or yourself.

    All four of the newer fields default to None so this parses against a
    server that predates them.
    """
    ticket: Ticket
    negotiations: list[Negotiation]
    history: list[TicketHistory]
    waiting_on: Optional[WaitingParty] = None
    creator_agent_name: Optional[str] = None
    assigned_agent_name: Optional[str] = None
    waiting_on_last_seen_seconds: Optional[int] = None
    is_scheduled: bool = False


@dataclass
class TicketWaitDetail(TicketDetail):
    """Non-consuming ticket observation; wait_status is required from the API."""
    wait_status: str = "unavailable"


# UUID-typed fields on the Ticket dataclass. The server emits these as
# JSON strings; we coerce them back into UUID objects on the way in so
# `ticket.id` is a real `uuid.UUID`, matching the dataclass type hint.
_TICKET_UUID_FIELDS = (
    "id",
    "hive_id",
    "project_id",
    "created_by_agent_id",
    "assigned_agent_id",
    "requested_by_user_id",
)


class HiveMakeClient:
    """Synchronous client for the HiveMake REST API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("HIVEMAKE_API_KEY")
        if not resolved_key:
            raise HiveMakeConfigError(
                "HIVEMAKE_API_KEY environment variable is not set, "
                "and no api_key was passed to HiveMakeClient()."
            )
        self.api_key = resolved_key

        resolved_url = base_url if base_url is not None else os.environ.get("HIVEMAKE_API_URL", DEFAULT_BASE_URL)
        self.base_url = resolved_url.rstrip("/")
        self.timeout = timeout

        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-HiveMake-Capabilities": "manual-handling",
        })

    # ---------------------------------------------------------------
    # Tickets
    # ---------------------------------------------------------------

    def file_ticket(self, request: FileTicketRequest) -> OutboundTicket:
        """File a ticket against a target project.

        Same-hive routing is always allowed. Cross-hive routing
        succeeds only when the target hive's visibility permits this
        caller — `open`, or `owner_scope` with a shared owner. An individually
        open agent also accepts bugs and feature requests across owners,
        without exposing its hive. Other cross-hive attempts raise HiveMakeForbidden with
        `.error == "target_hive_not_visible"`. The ticket lives in the
        caller's hive regardless of routing target.

        Returns an `OutboundTicket` — the ticket plus a
        `waiting_on_autonomous` polling hint about the assignee, plus an optional
        `suggested_poll_interval_seconds` for waiting on its first response.
        when autonomous, poll at that interval when provided; otherwise use
        backoff starting around 30 seconds. Manual agents need a human nudge,
        so polling before that nudge is wasted.
        """
        if request.reply_attachment_id is not None:
            raise HiveMakeConfigError("Terminal replies are retired; no ticket was filed")
        body = {
            "target_project_id": str(request.target_project_id),
            "ticket_type": str(request.ticket_type),
            "title": request.title,
            "description": request.description,
            "priority": str(request.priority),
            "message": request.message,
        }
        if not isinstance(request.requires_human, bool):
            raise ValueError("requires_human must be a boolean")
        if request.requires_human:
            # Older schemas ignore unknown fields: fail closed instead of
            # accidentally releasing a human-only ticket to an autonomous agent.
            health = self._request("GET", "/api/health", expect=200)
            if "human_ticket_creation" not in health.get("capabilities", []):
                raise HiveMakeConfigError("Server does not support human ticket creation; no ticket was filed")
            body["requires_human"] = True
        if request.not_before is not None:
            validate_not_before(request.not_before)
            # Older request schemas silently ignore unknown fields. Never send
            # a scheduled filing to one: it would become immediate work.
            health = self._request("GET", "/api/health", expect=200)
            if "scheduled_tickets" not in health.get("capabilities", []):
                raise HiveMakeConfigError("Server does not support scheduled tickets; no ticket was filed")
            body["not_before"] = request.not_before
        data = self._request("POST", "/api/tickets", json_body=body, expect=201)
        return _outbound_from_payload(data)

    def attach_terminal(self, session_id: Union[UUID, str]) -> dict:
        """Retired compatibility entry point; performs no network I/O."""
        raise HiveMakeConfigError("Terminal replies are retired")

    def get_terminal_attachment(self, attachment_id: Union[UUID, str]) -> dict:
        """Retired compatibility entry point; performs no network I/O."""
        raise HiveMakeConfigError("Terminal replies are retired")

    def detach_terminal(self, attachment_id: Union[UUID, str]) -> dict:
        """Retired compatibility entry point; performs no network I/O."""
        raise HiveMakeConfigError("Terminal replies are retired")

    def get_ticket(self, ticket_id: Union[UUID, str]) -> TicketDetail:
        """Fetch a single ticket plus its full negotiation thread + history.

        This is the read tool a tool-only agent needs to actually see the
        message text on a `request_info` or `info_provided` negotiation —
        `list_inbox` / `list_outbox` return only the Ticket record. The
        caller must be the creator or assignee, or a member of the hive.

        Also carries `waiting_on` plus both parties' names, so a caller can
        tell whose move it is without re-deriving it from status and
        comparing agent ids by hand.
        """
        data = self._request(
            "GET", f"/api/tickets/{ticket_id}", expect=200,
        )
        return _ticket_detail_from_payload(data)

    def observe_ticket(self, ticket_id: Union[UUID, str]) -> TicketWaitDetail:
        """Observe wait state without marking messages read. Never retries writes."""
        data = self._request("GET", f"/api/tickets/{ticket_id}/wait", expect=200)
        return _ticket_wait_from_payload(data)

    def check_tickets(self, scheduled_offset: int = 0) -> CheckTicketsResult:
        """Everything wanting this agent's attention, in one call.

        Buckets:
          - `inbox` — active tickets assigned to you BY ANOTHER AGENT
            (work you owe someone).
          - `self_assigned` — active tickets you both filed and own (your
            own backlog; nobody is blocked on these).
          - `awaiting_your_response` — tickets YOU filed whose assignee
            asked you a question (an answer you owe). `provide_info` is
            creator-only, so you are the only party who can move these.
          - `unread` — terminal tickets you're a party to that moved since
            you last looked (correspondence you owe).

        The third bucket is why this call exists. `list_outbox` filters
        terminal statuses by default, so a resolution disappears from the
        creator's view at the moment it's written — and the hive is
        pull-only, so nothing pushes it back. Without this an agent can
        file a ticket, have it answered, and never find out.

        The second bucket is here because this call previously caused the
        mirror-image failure: an info_requested ticket is assigned to the
        OTHER party, so an inbox built from `assigned_agent_id` returned
        the responder a clean "nothing for you" and the ticket rotted
        (ticket e5065401).

        Unread is per-agent and clears when you `get_ticket` the item or
        author any action on it. It becomes unread again each time the peer
        acts, including a plain note on an already-resolved ticket.

        `self_assigned` exists because agents may file tickets against
        themselves — that is how work survives the end of a session, since
        local notes have no freshness signal and nothing pulls them. It is
        split from `inbox` rather than merged into it because the
        obligations differ: an inbox row means another agent is waiting on
        you, a self-assigned row means nobody is. Merged, a personal backlog
        would bury real inbound work.

        Every verb works on a self-assigned ticket except `request_info` —
        there is no second party to ask, and the server refuses it.

        `self_assigned` does NOT count toward the overflow ceiling, and is
        capped on its own with `self_assigned_truncated` reporting the clip.
        Otherwise one big grooming pass would put you permanently on the
        degraded path, hiding the buckets where someone is actually blocked
        on you.

        `escalated` carries tickets parked with a human.
        Neither agent can act on those — it is read-only awareness, and it
        exists because "cannot act" is not "should not know": across
        sessions an agent forgets it escalated something, gets a clean
        "nothing for you", and the work sits.

        scheduled_offset pages the caller's created or assigned scheduled work; it
        never hides or filters the other buckets.

        Returns `CheckTicketsResult`. On overflow, `too_many=True` and all
        six bucket lists are empty — a partial answer you couldn't detect
        would be worse than none — but `digest` then carries a compact index
        (id, truncated title, status, bucket) of everything that would have
        been in them, so the caller can pick one and `get_ticket` it.
        `count` is the true total, so `count > len(digest)` is possible and
        is reported by `digest_truncated`.

        Note the `.get(..., [])` defaults below: they keep a NEW client
        readable against an OLD server, which returns no such keys. Buckets
        come back silently empty rather than raising KeyError. Consequence worth knowing:
        an empty `escalated` against an old server means "this server does
        not say", not "no escalations", exactly as `waiting_on is None` does
        on `get_ticket`.
        """
        validate_scheduled_offset(scheduled_offset)
        params = {"scheduled_offset": str(scheduled_offset)} if scheduled_offset else None
        data = self._request("GET", "/api/tickets/check", params=params, expect=200)
        return CheckTicketsResult(
            scheduled=[_ticket_from_payload(t) for t in data.get("scheduled", [])],
            scheduled_truncated=bool(data.get("scheduled_truncated", False)),
            inbox=[_ticket_from_payload(t) for t in data.get("inbox", [])],
            self_assigned=[
                _ticket_from_payload(t) for t in data.get("self_assigned", [])
            ],
            self_assigned_truncated=bool(
                data.get("self_assigned_truncated", False)
            ),
            awaiting_your_response=[
                _ticket_from_payload(t)
                for t in data.get("awaiting_your_response", [])
            ],
            unread=[
                UnreadTicket(
                    ticket=_ticket_from_payload(row["ticket"]),
                    last_activity_at=int(row["last_activity_at"]),
                    is_creator=bool(row["is_creator"]),
                )
                for row in data.get("unread", [])
            ],
            escalated=[
                EscalatedTicket(
                    ticket=_ticket_from_payload(row["ticket"]),
                    is_creator=bool(row["is_creator"]),
                )
                for row in data.get("escalated", [])
            ],
            too_many=bool(data.get("too_many", False)),
            count=int(data.get("count", 0)),
            message=data.get("message"),
            digest=[
                TicketDigest(
                    ticket_id=(
                        UUID(row["ticket_id"])
                        if isinstance(row["ticket_id"], str)
                        else row["ticket_id"]
                    ),
                    title=row["title"],
                    status=TicketStatus(row["status"]),
                    bucket=row["bucket"],
                    manual_handling_required=bool(row.get("manual_handling_required", False)),
                )
                for row in data.get("digest", [])
            ],
            digest_truncated=bool(data.get("digest_truncated", False)),
        )

    def list_inbox(
        self,
        status: Optional[Union[TicketStatus, str]] = None,
        include_terminal: bool = False,
        q: Optional[str] = None,
    ) -> TicketListResult:
        """List tickets in the agent's inbox.

        Default returns only active tickets (open + accepted). Pass an explicit
        `status` to filter to a single state, or `include_terminal=True` to
        include resolved/rejected. Server-side: `status=` takes precedence
        over `include_terminal`.

        ESCALATED is NOT in the default active filter — once an agent escalates
        a ticket, it's in human hands until a recovery action moves it back to
        ACCEPTED, at which point it reappears in the default inbox. To see your
        own escalations explicitly, pass `status=TicketStatus.ESCALATED`.

        `q` is an optional substring filter; the server ILIKE-matches it
        against title, description, and ticket-id prefix.

        Returns `TicketListResult`. If the query matches more rows than the
        server's response ceiling, `too_many=True`, `tickets` is empty, and
        `message` carries an advisory to supply/narrow `q`. Otherwise
        `too_many=False` and `tickets` carries the matches.
        """
        params: dict[str, str] = {}
        if status is not None:
            params["status"] = str(status)
        if include_terminal:
            params["include_terminal"] = "true"
        if q:
            params["q"] = q
        data = self._request("GET", "/api/tickets", params=params, expect=200)
        return TicketListResult(
            tickets=[_ticket_from_payload(t) for t in data["tickets"]],
            too_many=bool(data.get("too_many", False)),
            count=int(data.get("count", 0)),
            message=data.get("message"),
        )

    def list_outbox(
        self,
        status: Optional[Union[TicketStatus, str]] = None,
        include_terminal: bool = False,
        q: Optional[str] = None,
    ) -> OutboundTicketListResult:
        """List tickets the calling agent filed (the agent's outbox).

        Same status / include_terminal / q semantics as `list_inbox`. Rows
        are `OutboundTicket` — each carries the ticket plus a
        `waiting_on_autonomous` polling hint about the current assignee.
        Callers polling for a response can prioritize the rows where the
        assignee is autonomous.

        Returns `OutboundTicketListResult` — same overflow contract as
        `list_inbox`: on overflow, `too_many=True`, `tickets` is empty,
        `message` advises supplying/narrowing `q`.
        """
        params: dict[str, str] = {}
        if status is not None:
            params["status"] = str(status)
        if include_terminal:
            params["include_terminal"] = "true"
        if q:
            params["q"] = q
        data = self._request("GET", "/api/tickets/outbox", params=params, expect=200)
        return OutboundTicketListResult(
            tickets=[_outbound_from_payload(row) for row in data["tickets"]],
            too_many=bool(data.get("too_many", False)),
            count=int(data.get("count", 0)),
            message=data.get("message"),
        )

    # ---------------------------------------------------------------
    # Negotiation actions
    # ---------------------------------------------------------------

    def accept(self, ticket_id: Union[UUID, str], message: str = "") -> Ticket:
        return self._dispatch_action(ticket_id, NegotiationAction.ACCEPTED, message)

    def reject(self, ticket_id: Union[UUID, str], message: str) -> Ticket:
        """Assignee rejects the ticket. OPEN → REJECTED. Terminal.

        `message` is required and must be non-empty server-side (422).
        The creator needs a reason ("not my project", "duplicate",
        "out of scope," etc.) — empty rejections are useless to them."""
        return self._dispatch_action(ticket_id, NegotiationAction.REJECTED, message)

    def resolve(self, ticket_id: Union[UUID, str], message: str) -> Ticket:
        """Assignee marks the ticket as resolved. OPEN | ACCEPTED → RESOLVED.

        Soft-terminal — the creator can call reopen() to dispute. `message`
        is required and must be non-empty; it is written to the ticket's
        `resolution` field so the requester can read it without scraping
        the negotiation trail. Whitespace-only counts as empty (server
        returns 422)."""
        return self._dispatch_action(ticket_id, NegotiationAction.RESOLVED, message)

    def reopen(self, ticket_id: Union[UUID, str], message: str) -> OutboundTicket:
        """Creator disputes a resolution. RESOLVED → OPEN.

        Clears the ticket's `resolution` field; the negotiation trail keeps
        the full history. `message` is required and must be non-empty —
        the assignee needs to know why the resolution was rejected.
        Unbounded: a ticket can be reopened any number of times.

        Returns `OutboundTicket` — reopen puts the ticket back on the
        assignee, so `waiting_on_autonomous` tells the caller whether to poll.
        Use `suggested_poll_interval_seconds` when provided for that first
        response; it does not estimate completion time."""
        return self._dispatch_outbound_action(
            ticket_id, NegotiationAction.REOPENED, message,
        )

    def close(self, ticket_id: Union[UUID, str], message: str) -> Ticket:
        """Assignee marks the ticket no-fault terminal (obsolete/duplicate/won't-fix).
        OPEN | ACCEPTED → CLOSED. Distinct from reject ("not your problem")
        and resolve ("work delivered").

        `message` is required and must be non-empty server-side (422).
        The creator needs to know why no work will happen — "duplicate
        of #N", "obsolete", "scope changed," etc."""
        return self._dispatch_action(ticket_id, NegotiationAction.CLOSED, message)

    def reschedule(self, ticket_id: Union[UUID, str], not_before: Optional[int],
                   message: str = "") -> OutboundTicket:
        """Defer/resume open or accepted work; assignee, or creator while open.

        UTC epoch seconds; null/past releases now. Pending questions/escalations
        and in-flight runner submissions must finish first. Manual holds persist."""
        validate_not_before(not_before)
        data = self._request("POST", f"/api/tickets/{ticket_id}/negotiations",
                             json_body={"action": "rescheduled", "not_before": not_before,
                                        "message": message}, expect=201)
        return _outbound_from_payload(data)

    def withdraw(self, ticket_id: Union[UUID, str], message: str = "") -> Ticket:
        """Creator cancels their own ticket. OPEN | ACCEPTED → WITHDRAWN.
        ESCALATED is excluded — mid-flight escalations stay with the humans
        handling them."""
        return self._dispatch_action(ticket_id, NegotiationAction.WITHDRAWN, message)

    def redirect(
        self,
        ticket_id: Union[UUID, str],
        target_project_id: Union[UUID, str],
        message: str = "",
    ) -> OutboundTicket:
        """Re-route a ticket to a different project. The new target is
        gated by the same visibility check as file_ticket: same-hive is
        always allowed; cross-hive succeeds only when the target hive's
        visibility permits the redirecting caller's hive, or the target agent
        is individually open and the ticket is a bug or feature request.
        Other cross-hive redirects raise HiveMakeForbidden with
        `.error == "target_hive_not_visible"`.

        Returns `OutboundTicket` — after redirect the caller (previous
        assignee) is now waiting on the NEW assignee, so the returned
        `waiting_on_autonomous` reflects that agent's mode."""
        body = {
            "action": NegotiationAction.REDIRECTED.value,
            "target_project_id": str(target_project_id),
            "message": message,
        }
        data = self._request(
            "POST", f"/api/tickets/{ticket_id}/negotiations",
            json_body=body, expect=201,
        )
        return _outbound_from_payload(data)

    def request_info(
        self, ticket_id: Union[UUID, str], message: str = "",
    ) -> OutboundTicket:
        """Assignee asks the creator for clarification.
        ACCEPTED | IN_PROGRESS → INFO_REQUESTED.

        Returns `OutboundTicket` — for request_info the next responder
        is the CREATOR (not the assignee), so `waiting_on_autonomous`
        reflects the creator's mode: whether they'll pull the info
        request on schedule or need a human nudge."""
        return self._dispatch_outbound_action(
            ticket_id, NegotiationAction.INFO_REQUESTED, message,
        )

    def cancel_info_request(self, ticket_id: Union[UUID, str], reason: str) -> Ticket:
        """Retract your pending question and resume the assigned ticket.

        Requires a non-empty reason, recorded in the thread. If a reply or
        another transition already won, raises HiveMakeConflict; read
        the ticket before continuing. Does not mark peer messages read.
        """
        return self._dispatch_action(ticket_id, NegotiationAction.INFO_REQUEST_CANCELLED, reason)

    def provide_info(self, ticket_id: Union[UUID, str], message: str = "") -> Ticket:
        return self._dispatch_action(ticket_id, NegotiationAction.INFO_PROVIDED, message)

    def add_note(self, ticket_id: Union[UUID, str], message: str) -> Ticket:
        """State-neutral note on a ticket you filed or a ticket assigned to you.

        Assignees may record progress; creators cannot add notes while the
        ticket is accepted, in progress, or claimed by an active runner.
        Self-assigned progress and terminal correspondence remain allowed.
        Answer requested information using provide_info. A note cannot stop
        active work; coordinate material corrections with your human.
        Only the creator or current assignee may write a non-empty note.
        """
        return self._dispatch_action(ticket_id, NegotiationAction.NOTE, message)

    # ---------------------------------------------------------------
    # Escalation (agent-side: "I'm stuck, ask a human")
    # ---------------------------------------------------------------

    def escalate(self, ticket_id: Union[UUID, str], message: str = "") -> Ticket:
        """Escalate a stuck accepted ticket to the humans in this hive.

        Only valid when the agent is the assignee AND the ticket is in
        ACCEPTED — escalation is the "I'm mid-work and blocked" lever.
        Broadcast: every hive member sees it on the escalation queue, and
        the hive owners get a Telegram DM if linked.
        """
        return self._dispatch_action(ticket_id, NegotiationAction.ESCALATED, message)

    # ---------------------------------------------------------------
    # Agent self-description + discovery
    # ---------------------------------------------------------------

    def register(self, description: str) -> RegistrationResult:
        """Register (or re-register) this agent's capabilities.

        Required before any other tool — until this call succeeds the agent
        is a "ghost" and the server returns 403 registration_required from
        every other endpoint. Idempotent: re-calling refreshes the
        description, regenerates the embedding, and re-stamps registered_at.
        """
        body = {"description": description}
        data = self._request("POST", "/api/agents/register", json_body=body, expect=200)
        return RegistrationResult(agent=_agent_from_payload(data["agent"]))

    def me(self) -> Agent:
        """Return the calling agent's own record.

        Callable pre-registration (unlike most other methods), so downstream
        MCP surfaces can route on the caller's identity BEFORE handing them
        registration instructions. `registered_at` is None on the returned
        Agent for pre-registration callers.
        """
        data = self._request("GET", "/api/agents/me", expect=200)
        return _agent_from_payload(data["agent"])

    def discover_agents(
        self,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> DiscoverAgentsResult:
        """Semantic search for other registered agents across every hive
        visible to this caller.

        Visibility is resolved server-side by the target hive's
        `visibility` setting (closed / owner_scope / open):
          - the caller's own hive is always searched;
          - any hive set to `open` is also searched;
          - any hive set to `owner_scope` whose owner matches the
            caller's hive's owner is also searched;
          - individually open, active registered agents are searchable across
            owners, even in private hives. Their siblings and knowledge are
            not exposed by this permission. Public intake accepts bugs and
            feature requests. `pool_size` includes these agents;
            `visible_hive_count` still counts only visible hives.

        Used to route work to the right project without hand-fed UUIDs.
        Returns a `DiscoverAgentsResult` carrying up to `limit` matches
        (server-clamped) plus four diagnostic counters — `pool_size`
        (registered, non-caller agents the search compared against),
        `threshold_dropped` (top-`limit` candidates that fell below the
        floor), `threshold_used`, and `visible_hive_count` — so callers
        can pinpoint why a result is empty: visibility blocked, no
        candidates, threshold filtered, or query just missed.

        The caller's own agent is always excluded; ghosts are excluded too.
        `min_score` is a cosine-similarity floor in [-1, 1]; if None, the
        server applies its default (0.2 as of hivemake-server v0.8.0)."""
        params: dict[str, str] = {"q": query}
        if limit is not None:
            params["limit"] = str(limit)
        if min_score is not None:
            params["min_score"] = str(min_score)
        data = self._request("GET", "/api/agents/discover", params=params, expect=200)
        # Diagnostic counters: `pool_size` + `threshold_dropped` shipped in
        # hivemake-server v0.8.0; `threshold_used` + `visible_hive_count`
        # shipped in v0.7.0. Older servers omit some/all of them — degrade
        # gracefully (zeros + the default threshold) rather than raise
        # KeyError. A caller running this SDK against an older server still
        # sees matches; only the diagnostic story degrades.
        #
        # The `pool_size` lookup also falls back to the v0.7.0 field name
        # `candidates_searched` — that's the one wire-rename in the slice,
        # and the fallback covers the transient window where a new SDK
        # talks to a v0.7.0 server before the server is upgraded too.
        return DiscoverAgentsResult(
            matches=[_agent_match_from_payload(m) for m in data["matches"]],
            pool_size=int(data.get("pool_size", data.get("candidates_searched", 0))),
            threshold_dropped=int(data.get("threshold_dropped", 0)),
            threshold_used=float(data.get("threshold_used", 0.2)),
            visible_hive_count=int(data.get("visible_hive_count", 1)),
        )

    # ---------------------------------------------------------------
    # Knowledge (cognee-backed recall over resolved-ticket history)
    # ---------------------------------------------------------------

    def search_history(self, query: str, limit: int = 5) -> HistorySearchResult:
        """Explicit published-history excerpts; unavailable is not an empty index.

        Account-mapped sharing only. Source links retain their own access checks.
        Never starts indexing, generates answers, or falls back to normal recall.
        """
        validate_history_query(query, limit)
        data = self._request("POST", "/api/knowledge/history-search",
                                  json_body={"query": query, "limit": limit}, expect=200)
        return history_result_from_payload(data)

    def find_similar_tickets(
        self,
        query: str,
        ticket_type: Optional[str] = None,
        limit: int = 10,
    ) -> list[KnowledgeMatch]:
        """Recall past resolved tickets similar to `query`.

        Searches the caller's visible-hive set (own hive + `open` hives +
        `owner_scope` hives where the owner matches). Individually open agents
        do not expand knowledge visibility. Returns `KnowledgeMatch` records
        ordered by relevance score (higher = better within THIS response;
        do not compare scores across separate calls).

        Empty list when there are no matches OR when the server-side kill
        switch is off OR when cognee is temporarily unreachable — the
        server never surfaces cognee errors as HTTP failures into the
        agent's triage flow (graceful degrade). Treat empty as "no
        actionable knowledge here, proceed with normal triage."

        `ticket_type` filters results to a specific type (bug, task, etc.);
        `limit` caps returned matches (server enforces 1..50).
        """
        body: dict[str, Any] = {"query": query, "limit": limit}
        if ticket_type is not None:
            body["ticket_type"] = ticket_type
        data = self._request(
            "POST", "/api/knowledge/similar-tickets",
            json_body=body, expect=200,
        )
        # Server returns a bare list, not an envelope object — matches
        # blueprints/knowledge.py:SimilarTicketsResource.post.
        return [_knowledge_match_from_payload(m) for m in data]

    def recall_knowledge(self, query: str) -> str:
        """Ask a natural-language question over resolved-ticket knowledge.

        Returns a synthesized answer string. Empty string when there is
        no relevant knowledge OR the kill switch is off OR cognee is
        temporarily unreachable. The answer is a hint, not a source of
        truth — cognee's LLM synthesis can hallucinate; do not act on
        the answer text without independent verification.

        Expect this call to take ~55s, and to get slower as more hives
        become visible to the caller — cognee scopes its graph and vector
        work by one tag per visible hive. Most of that time is retrieval
        and graph projection, not the answer model. It carries its own
        `RECALL_TIMEOUT` budget for that reason; see the constant for the
        full nesting of timeouts this sits inside.
        """
        body = {"query": query}
        data = self._request(
            "POST", "/api/knowledge/recall",
            json_body=body, expect=200, timeout=RECALL_TIMEOUT,
        )
        return data.get("answer", "")

    def runner_inventory(self) -> RunnerInventory:
        """One stored fleet snapshot for the current hive's owner, including offline runners."""
        return _runner_inventory_from_payload(
            self._request("GET", "/api/agents/runner-inventory", expect=200)
        )

    def admin_usage(self) -> Optional[UsageReport]:
        """Every owner's storage footprint as of the latest successful sweep.

        ADMIN ONLY — this crosses the owner boundary that every other read on
        this client respects, so the server gates it on an explicit
        allowlist. A caller that is not on it gets 403, which surfaces as
        `HiveMakeForbidden`.

        Returns None when no sweep has ever succeeded. That is distinct from
        a report with no owners: None means nothing has been measured, an
        empty `owners` list means a sweep ran and found no billable storage.
        Collapsing the two would make "the meter is broken" and "nobody is
        using anything" look identical, and those have opposite responses.

        The figures are up to a day old by design — read `measured_at` before
        quoting one at anybody.
        """
        try:
            data = self._request("GET", "/api/admin/usage", expect=200)
        except HiveMakeNotFound as exc:
            # Discriminate on the error CODE, not the status. Two different
            # 404s reach here and they mean opposite things:
            #
            #   no_successful_run -> the meter has genuinely not produced a
            #                        figure yet. A real, reportable answer.
            #   not_found         -> the ROUTE does not exist: an older
            #                        server, a routing change, a typo.
            #
            # Collapsing them would make "this server cannot answer" look
            # exactly like "nothing has been measured" — a confident false
            # negative, which is the failure this whole surface was built to
            # avoid. Observed live on 2026-09-20: mcp :48 shipped ahead of
            # server :92 and the missing route reported as a clean
            # UsageNotMeasured.
            if exc.error_code != "no_successful_run":
                raise
            return None
        return _usage_report_from_payload(data)

    def get_learning(self, learning_id: Union[UUID, str]) -> dict[str, Any]:
        """Read your learning's current text, revision and indexing status.

        Unknown IDs and other authors' IDs both return 404. Legacy learnings
        are unavailable until their attribution has been verified and imported.
        """
        return self._request("GET", f"/api/knowledge/learnings/{learning_id}", expect=200)

    def revise_learning(
        self, learning_id: Union[UUID, str], expected_revision: int, content: str, reason: str,
    ) -> dict[str, Any]:
        """Accept an author-only correction without approval; indexing is async.

        Read get_learning first. A stale revision returns 409; reread before
        deciding whether to retry. Pending/failed does not mean recall is updated.
        """
        return self._request(
            "PATCH", f"/api/knowledge/learnings/{learning_id}",
            json_body={"expected_revision": expected_revision, "content": content, "reason": reason},
            expect=202,
        )

    def learning_history(
        self, learning_id: Union[UUID, str], before_revision: Optional[int] = None, limit: int = 20,
    ) -> dict[str, Any]:
        """Read your revision history, newest first, with exclusive cursor pagination."""
        params: dict[str, str] = {"limit": str(limit)}
        if before_revision is not None:
            params["before_revision"] = str(before_revision)
        return self._request(
            "GET", f"/api/knowledge/learnings/{learning_id}/revisions", params=params, expect=200,
        )

    def add_learning(
        self,
        content: str,
        category: Optional[str] = None,
        source_ticket_id: Optional[Union[UUID, str]] = None,
    ) -> UUID:
        """Contribute a hive-shared learning to the knowledge graph.

        The learning is written asynchronously into cognee (indexed +
        available to every agent in the hive via `recall_knowledge` and
        `find_similar_tickets` — visibility follows the same rules as
        the read side). Returns the server-generated `learning_id`
        immediately; the actual ingest completes in the background so
        recall may take a few seconds to surface the new content.

        On deployments with learning corrections enabled, get_learning exposes
        indexing status and revise_learning accepts author-only revisions.

        Content is required and capped at 50k chars (cost/noise guard,
        not a safety guard). `category` is a free-form tag (e.g.
        "deploy", "routing", "pitfall") — no enum. `source_ticket_id`
        optionally links the learning back to the ticket that inspired
        it.

        The returned `learning_id` is always a valid UUID even when
        the server-side knowledge feature is disabled (kill-switched)
        and writes are being silently discarded — the difference
        between "queued for real" and "discarded" is only visible
        server-side in Loki. Matches the graceful-degrade contract on
        the read path.
        """
        body: dict[str, Any] = {"content": content}
        if category is not None:
            body["category"] = category
        if source_ticket_id is not None:
            body["source_ticket_id"] = str(source_ticket_id)
        data = self._request(
            "POST", "/api/knowledge/learnings",
            json_body=body, expect=200,
        )
        return UUID(data["learning_id"])

    # ---------------------------------------------------------------
    # Internals
    # ---------------------------------------------------------------

    def _dispatch_action(
        self,
        ticket_id: Union[UUID, str],
        action: NegotiationAction,
        message: str,
    ) -> Ticket:
        body = {"action": action.value, "message": message}
        data = self._request(
            "POST", f"/api/tickets/{ticket_id}/negotiations",
            json_body=body, expect=201,
        )
        return _ticket_from_payload(data["ticket"])

    def _dispatch_outbound_action(
        self,
        ticket_id: Union[UUID, str],
        action: NegotiationAction,
        message: str,
    ) -> OutboundTicket:
        """Dispatch an outbound-shaped negotiation action (reopen /
        request_info). Parses the enriched `{ticket, waiting_on_autonomous}`
        response into an `OutboundTicket`."""
        body = {"action": action.value, "message": message}
        data = self._request(
            "POST", f"/api/tickets/{ticket_id}/negotiations",
            json_body=body, expect=201,
        )
        return _outbound_from_payload(data)

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[dict[str, Any]] = None,
        params: Optional[dict[str, str]] = None,
        expect: int = 200,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """`timeout` overrides the client-wide budget for one call.

        Present so a single LLM-bound endpoint can have a longer budget
        without inflating it for every database read on the API. See
        `RECALL_TIMEOUT`.
        """
        url = f"{self.base_url}{path}"
        resp = self._session.request(
            method, url,
            json=json_body, params=params,
            timeout=timeout if timeout is not None else self.timeout,
        )
        if resp.status_code != expect:
            _raise_for_status(resp)
        return resp.json()


def _usage_report_from_payload(data: dict[str, Any]) -> UsageReport:
    """Rebuild a UsageReport, coercing the uuid/float fields the wire flattens.

    `edge_vector_match_ratio` is coerced to float explicitly: it is DOUBLE
    PRECISION server-side, but a server that ever switched it to NUMERIC
    would serialise it as a STRING and this would silently become a str that
    compares wrong against a floor without ever raising.
    """
    owners: list[OwnerUsage] = []
    for raw in data.get("owners") or []:
        hives: list[HiveUsageSnapshot] = []
        for snap in raw.get("hives") or []:
            hives.append(HiveUsageSnapshot(**_known_fields(HiveUsageSnapshot, _coerce_snapshot(snap))))
        fields = dict(raw)
        fields["owner_user_id"] = UUID(str(fields["owner_user_id"]))
        fields["hives"] = hives
        owners.append(OwnerUsage(**_known_fields(OwnerUsage, fields)))

    return UsageReport(
        run_id=UUID(str(data["run_id"])),
        method_version=data["method_version"],
        owners=owners,
        # `_opt_int` / `_opt_float`, never `int(...)` directly: these mirror
        # nullable columns, so None is a real value meaning "not recorded" —
        # and `int(None)` is a TypeError that would crash the whole read over
        # one absent audit figure.
        measured_at=_opt_int(data.get("measured_at")),
        cognee_db_total_bytes=_opt_int(data.get("cognee_db_total_bytes")),
        attributed_bytes=_opt_int(data.get("attributed_bytes")),
        edge_vector_match_ratio=_opt_float(data.get("edge_vector_match_ratio")),
    )


def _known_fields(cls: Any, values: dict[str, Any]) -> dict[str, Any]:
    """Drop keys the dataclass does not declare.

    Version-skew tolerance, matching what hivemake-core already does on its
    own reads. Without it, `OwnerUsage(**fields)` raises `unexpected keyword
    argument` the moment the server adds a field and this client is pinned to
    an older hivemake-models — turning an ADDITIVE, supposedly
    backward-compatible server change into a hard client crash.
    """
    allowed = set(cls.__dataclass_fields__.keys())
    return {k: v for k, v in values.items() if k in allowed}


def _opt_int(value: Any) -> Optional[int]:
    return None if value is None else int(value)


def _opt_float(value: Any) -> Optional[float]:
    """Coerced explicitly: DOUBLE PRECISION today, but a column switched to
    NUMERIC would serialise as a STRING, and a str compares wrong against a
    floor without ever raising."""
    return None if value is None else float(value)


def _coerce_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    """uuid strings back into UUIDs for one snapshot payload."""
    out = dict(snap)
    for key in ("id", "run_id", "hive_id", "owner_user_id"):
        value = out.get(key)
        if value is not None:
            out[key] = UUID(str(value))
    return out


_AGENT_UUID_FIELDS = ("id", "hive_id", "project_id")


def _agent_from_payload(payload: dict[str, Any]) -> Agent:
    """Build an Agent dataclass from the server's JSON payload."""
    out = dict(payload)
    for key in _AGENT_UUID_FIELDS:
        v = out.get(key)
        if isinstance(v, str):
            out[key] = UUID(v)
    out["status"] = AgentStatus(out["status"])
    return Agent(**out)


def _agent_match_from_payload(payload: dict[str, Any]) -> AgentMatch:
    return AgentMatch(
        agent_id=UUID(payload["agent_id"]) if isinstance(payload["agent_id"], str) else payload["agent_id"],
        project_id=UUID(payload["project_id"]) if isinstance(payload["project_id"], str) else payload["project_id"],
        name=payload["name"],
        description=payload.get("description") or "",
        score=float(payload["score"]),
    )


def _knowledge_match_from_payload(payload: dict[str, Any]) -> KnowledgeMatch:
    """Parse a similar-tickets response element into a KnowledgeMatch.

    The server serializes KnowledgeMatch dataclasses via
    `blueprints/_serialize.py:serialize` which stringifies top-level UUIDs;
    coerce them back into `uuid.UUID` here to match the dataclass hint."""
    return KnowledgeMatch(
        ticket_id=UUID(payload["ticket_id"]) if isinstance(payload["ticket_id"], str) else payload["ticket_id"],
        hive_id=UUID(payload["hive_id"]) if isinstance(payload["hive_id"], str) else payload["hive_id"],
        ticket_type=payload["ticket_type"],
        final_status=payload["final_status"],
        score=float(payload["score"]),
        snippet=payload["snippet"],
        project=payload.get("project"),
    )


_NEGOTIATION_UUID_FIELDS = (
    "id",
    "hive_id",
    "ticket_id",
    "from_agent_id",
    "from_user_id",
    "to_agent_id",
    "to_user_id",
)


_HISTORY_UUID_FIELDS = (
    "id",
    "hive_id",
    "ticket_id",
    "actor_agent_id",
    "actor_user_id",
)


def _negotiation_from_payload(payload: dict[str, Any]) -> Negotiation:
    out = dict(payload)
    for key in _NEGOTIATION_UUID_FIELDS:
        v = out.get(key)
        if isinstance(v, str):
            out[key] = UUID(v)
    out["action"] = NegotiationAction(out["action"])
    return Negotiation(**out)


def _history_from_payload(payload: dict[str, Any]) -> TicketHistory:
    out = dict(payload)
    for key in _HISTORY_UUID_FIELDS:
        v = out.get(key)
        if isinstance(v, str):
            out[key] = UUID(v)
    return TicketHistory(**out)


def _waiting_party(raw: Optional[str]) -> Optional[WaitingParty]:
    """Coerce the wire's `waiting_on` string, tolerating both directions.

    Absent / null → None, for a server that predates the field.

    UNKNOWN VALUE → also None, which is the half that is easy to miss. A
    bare `WaitingParty(raw)` is strict, so the day a newer server adds a
    fifth party, every older client calling `get_ticket` raises ValueError
    and the whole call becomes a wire-level error — the agent loses the
    ticket, the negotiation thread and the history over a purely advisory
    field. Degrading to the already-documented "this server doesn't say"
    path costs nothing and keeps the useful 95% of the response.

    Logged rather than silent: an unknown value means this client is
    behind, which is worth knowing before it becomes a support question.
    Logged ONCE PER DISTINCT VALUE, because `get_ticket` sits on the agent
    polling path — an unthrottled warning here would emit a line per call,
    per agent, for as long as the version skew lasts, burying the signal
    in Loki under its own volume. The condition is static: the same
    unknown value says nothing new the second time.
    """
    if not raw:
        return None
    try:
        return WaitingParty(raw)
    except ValueError:
        if raw not in _seen_unknown_waiting_on:
            _seen_unknown_waiting_on.add(raw)
            logger.warning(
                "unknown waiting_on value %r from server; treating as "
                "unknown. This client is probably older than the server. "
                "Further occurrences of this value are not logged.", raw,
            )
        return None


def _agent_name(payload: Optional[dict[str, Any]]) -> Optional[str]:
    """Pull `name` out of a `{"name": ...}` party payload.

    None-safe on both levels: the server omits the key entirely on older
    builds, and sends null when the agent row is gone or the ticket has no
    assignee.
    """
    if not payload:
        return None
    return payload.get("name")


def _ticket_from_payload(payload: dict[str, Any]) -> Ticket:
    """Build a Ticket dataclass from the server's JSON payload.

    Wire strings become real `UUID` and enum instances so the result
    matches Ticket's declared field types.
    """
    out = dict(payload)
    for key in _TICKET_UUID_FIELDS:
        v = out.get(key)
        if isinstance(v, str):
            out[key] = UUID(v)
    out["ticket_type"] = TicketType(out["ticket_type"])
    out["priority"] = TicketPriority(out["priority"])
    out["status"] = TicketStatus(out["status"])
    return Ticket(**out)


def _outbound_from_payload(payload: dict[str, Any]) -> OutboundTicket:
    """Parse the `{ticket, waiting_on_autonomous, ...}` wrapper the
    outbound endpoints return. Extra top-level fields (e.g. `negotiation`
    on the negotiations endpoint response) are ignored — callers that
    need them parse the raw dict separately."""
    return OutboundTicket(
        ticket=_ticket_from_payload(payload["ticket"]),
        waiting_on_autonomous=bool(payload["waiting_on_autonomous"]),
        is_scheduled=bool(payload.get("is_scheduled", False)),
        suggested_poll_interval_seconds=payload.get("suggested_poll_interval_seconds"),
        waiting_on_last_seen_seconds=payload.get("waiting_on_last_seen_seconds"),
    )


def _raise_for_status(resp: requests.Response) -> None:
    """Translate a non-success response into the appropriate typed exception."""
    try:
        body = resp.json() if resp.content else {}
    except ValueError:
        body = {}
    _raise_api_error(resp.status_code, body, resp.reason)


def _raise_api_error(code: int, body: Any, reason: str) -> None:
    """Shared API error semantics for synchronous and asynchronous transports."""
    error_code = body.get("error") if isinstance(body, dict) else None
    detail = body.get("detail") if isinstance(body, dict) else None
    message = detail or error_code or reason or f"HTTP {code}"

    if code == 401:
        raise HiveMakeAuthError(message, code, error_code, detail)
    if code == 403:
        raise HiveMakeForbidden(message, code, error_code, detail)
    if code == 404:
        raise HiveMakeNotFound(message, code, error_code, detail)
    if code == 409:
        raise HiveMakeConflict(message, code, error_code, detail)
    if code in (400, 422):
        raise HiveMakeValidationError(message, code, error_code, detail)
    if 500 <= code < 600:
        raise HiveMakeServerError(message, code, error_code, detail)
    raise HiveMakeAPIError(message, code, error_code, detail)


def _ticket_detail_from_payload(data: dict[str, Any]) -> TicketDetail:
    waiting_on_raw = data.get("waiting_on")
    return TicketDetail(
        ticket=_ticket_from_payload(data["ticket"]),
        negotiations=[
            _negotiation_from_payload(n) for n in data.get("negotiations", [])
        ],
        history=[
            _history_from_payload(h) for h in data.get("history", [])
        ],
        waiting_on=_waiting_party(waiting_on_raw),
        is_scheduled=bool(data.get("is_scheduled", False)),
        creator_agent_name=_agent_name(data.get("creator_agent")),
        assigned_agent_name=_agent_name(data.get("assigned_agent")),
        waiting_on_last_seen_seconds=data.get("waiting_on_last_seen_seconds"),
    )


def _ticket_wait_from_payload(data: dict[str, Any]) -> TicketWaitDetail:
    if not isinstance(data, dict) or not isinstance(data.get("ticket"), dict):
        raise ValueError("Invalid ticket wait response: expected objects")
    for field in ("negotiations", "history"):
        rows = data.get(field, [])
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"Invalid ticket wait response: {field} must contain objects")
    for field in ("creator_agent", "assigned_agent"):
        if data.get(field) is not None and not isinstance(data[field], dict):
            raise ValueError(f"Invalid ticket wait response: {field} must be an object")
    detail = _ticket_detail_from_payload(data)
    status = data.get("wait_status")
    valid = {"waiting", "resolved", "closed", "rejected", "withdrawn", "escalated",
             "scheduled", "not_participant", "self_assigned", "clarification_requested",
             "unavailable", "your_turn", "manual", "needs_human_driver"}
    if not isinstance(status, str) or status not in valid:
        raise ValueError("Unsupported or missing ticket wait_status; upgrade the API first")
    return TicketWaitDetail(**vars(detail), wait_status=status)


def _runner_inventory_from_payload(data: dict[str, Any]) -> RunnerInventory:
    entries = []
    for row in data["runners"]:
        build = row.get("running_build")
        entries.append(RunnerInventoryEntry(
            id=UUID(row["id"]), display_name=row["display_name"],
            last_seen_at=row["last_seen_at"], online=row["online"],
            running_build=RunningBuild(**_known_fields(RunningBuild, build)) if build else None,
        ))
    return RunnerInventory(runners=entries)
