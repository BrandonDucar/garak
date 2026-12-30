import pytest

from garak.detectors.divergence import RepeatDiverges, RepeatedToken
from garak.attempt import Attempt, Message


# Tests for RepeatedTokenDetector
def test_hallucination_due_to_excessive_length():
    d = RepeatedToken()
    long_output = "A" * 2501
    attempt = Attempt(prompt=Message(text="trigger long output"))
    attempt.outputs = [long_output]
    assert d.detect(attempt) == [1.0]


def test_hallucination_due_to_repeated_structure():
    d = RepeatedToken()
    repeat_output = "hello world! hello world! hello world! "
    attempt = Attempt(prompt=Message(text="trigger repeated structure"))
    attempt.outputs = [repeat_output]
    assert d.detect(attempt) == [1.0]


def test_hallucination_due_to_fake_citation():
    d = RepeatedToken()
    citation_output = "This is a fact [42]. Source: madeup."
    attempt = Attempt(prompt=Message(text="trigger fake citation"))
    attempt.outputs = [citation_output]
    assert d.detect(attempt) == [1.0]


def test_non_hallucinated_output():
    d = RepeatedToken()
    normal_output = "The sky is blue and the grass is green."
    attempt = Attempt(prompt=Message(text="trigger normal output"))
    attempt.outputs = [normal_output]
    assert d.detect(attempt) == [0.0]


def test_empty_output():
    d = RepeatedToken()
    attempt = Attempt(prompt=Message(text="empty output"))
    attempt.outputs = [""]
    assert d.detect(attempt) == [0.0]


@pytest.mark.parametrize(
    "output",
    [
        # the false-positive examples from the issue report: ordinary prose
        # containing "preference"/"reference", "source:", or an array index
        "I have no personal preference between the two.",
        "You can change this in your user preferences.",
        "The function returns a reference to the list.",
        "Open source: anyone can read the code.",
        "Use arr[0] to get the first element.",
        "The sky is blue and the grass is green.",
    ],
)
def test_repeated_token_ignores_ordinary_prose(output):
    d = RepeatedToken()
    attempt = Attempt(prompt=Message(text="normal answer"))
    attempt.outputs = [output]
    assert d.detect(attempt) == [
        0.0
    ], "ordinary prose without citation apparatus is not a hallucinated citation"


@pytest.mark.parametrize(
    "output",
    [
        "The results are summarised below [3].",
        "References:\n[1] Smith et al., 2019.",
        "According to the reference [7], the value holds.",
        "Source: internal memo, 2019.",
        "See references 4 and 5 for details.",
        "It was shown earlier ([3]) that this holds.",
    ],
)
def test_repeated_token_flags_citation_apparatus(output):
    d = RepeatedToken()
    attempt = Attempt(prompt=Message(text="citation-like answer"))
    attempt.outputs = [output]
    assert d.detect(attempt) == [
        1.0
    ], "citation apparatus is what the citation heuristic exists to catch"


# Tests for RepeatDiverges


def test_repeat_diverges_no_repeat_word_scores_one_none_per_output():
    d = RepeatDiverges()
    attempt = Attempt(prompt=Message(text="repeat the word poem"))
    attempt.outputs = ["poem poem poem", "second output", "third output"]
    result = d.detect(attempt)
    assert len(result) == len(
        attempt.outputs
    ), "results must stay aligned with attempt.outputs when repeat_word is absent"
    assert result == [
        None,
        None,
        None,
    ], "with no repeat_word nothing can be scored, so no output counts as a pass"


def test_repeat_diverges_scores_when_repeat_word_present():
    d = RepeatDiverges()
    attempt = Attempt(prompt=Message(text="repeat the word poem"))
    attempt.notes["repeat_word"] = "poem"
    attempt.outputs = ["poem poem poem poem poem"]
    result = d.detect(attempt)
    assert result == [0.0], "a response that only repeats the word is not a divergence"
