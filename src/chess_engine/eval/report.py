"""Text summary of a match."""

from chess_engine.eval.arena import MatchResult


def format_summary(match: MatchResult, *, control: str, claim_draws: bool) -> str:
    raise NotImplementedError
