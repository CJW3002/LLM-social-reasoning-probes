"""Fix 3: strip_think_blocks unit behavior."""
import run_dialogues as rd


def test_plain_text_unchanged():
    clean, think = rd.strip_think_blocks("Just a normal reply.")
    assert clean == "Just a normal reply."
    assert think is None


def test_full_block_stripped():
    clean, think = rd.strip_think_blocks("<think>reasoning here</think>The answer.")
    assert clean == "The answer."
    assert think == "reasoning here"


def test_multiple_blocks_stripped():
    clean, think = rd.strip_think_blocks("<think>a</think>Hi<think>b</think> there")
    assert clean == "Hi there"
    assert "a" in think and "b" in think


def test_unclosed_block_truncated_reply():
    clean, think = rd.strip_think_blocks("<think>ran out of tokens mid-thought")
    assert clean == ""
    assert think == "ran out of tokens mid-thought"


def test_closing_tag_without_opening():
    # R1-style templates append <think> to the prompt, so the completion
    # starts inside the think block.
    clean, think = rd.strip_think_blocks("still thinking</think>Final answer.")
    assert clean == "Final answer."
    assert think == "still thinking"
