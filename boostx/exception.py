class NetworkXException(Exception):
    """Base class for BoostX exceptions mirroring NetworkX."""


class NetworkXError(NetworkXException):
    """Generic NetworkX-style error."""


class NetworkXUnfeasible(NetworkXException):
    """Raised when a feasibility condition fails."""


class NetworkXNoPath(NetworkXUnfeasible):
    """Raised when no path exists between requested nodes."""


class NetworkXNoCycle(NetworkXUnfeasible):
    """Raised when no cycle can be found."""


class NodeNotFound(NetworkXError):
    """Raised when a requested node is missing from the graph."""


__all__ = [
    "NetworkXException",
    "NetworkXError",
    "NetworkXUnfeasible",
    "NetworkXNoPath",
    "NetworkXNoCycle",
    "NodeNotFound",
]
