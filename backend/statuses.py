"""Scheduling result statuses shared by backend models and handlers."""

from enum import Enum


class SchedulingStatus(str, Enum):
    READY = "ready"  # Events are ready to create.
    NEEDS_CLARIFICATION = "needs_clarification"  # Ask for missing scheduling details.
    NO_EVENT = "no_event"  # No scheduling intent; create nothing.
