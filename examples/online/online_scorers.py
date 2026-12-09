from evalkit.scorers import scorer


@scorer
def answered(output):
    """0 when the bot gave up instead of answering."""
    return 0.0 if "i don't know" in output.lower() else 1.0


@scorer
def concise(output):
    """The system prompt asks for brief answers: 1 up to 40 words, falling to 0 at 120."""
    words = len(output.split())
    return 1.0 if words <= 40 else max(0.0, 1 - (words - 40) / 80)
