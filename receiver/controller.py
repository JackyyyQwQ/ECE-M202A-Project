"""First live policy for the paced USB demonstration."""

REFINE_BUDGET_BYTES = 9000  # 8192 PCM bytes plus headers for one request.
REFINE_MS = 125  # One measured round trip + host recompute, with margin.
LOOKAHEAD_MS = 335  # One 320 ms batch, with margin.
UNCERTAINTY_MARGIN = 0.15
BUFFER_SAMPLES = 32000


def choose_action(margin, slack_ms, pcm_available, remaining_bytes, already_waited):
    """Choose one optional action for a frame using data available before acting."""
    if already_waited:
        return "REPORT", "lookahead_received"
    if margin >= UNCERTAINTY_MARGIN:
        return "REPORT", "confident"
    if slack_ms >= LOOKAHEAD_MS:
        return "LOOKAHEAD", "time_for_next_batch"
    if slack_ms >= REFINE_MS and pcm_available and remaining_bytes >= REFINE_BUDGET_BYTES:
        return "REFINE", "time_and_bytes_for_pcm"
    return "REPORT", "no_feasible_refinement"
