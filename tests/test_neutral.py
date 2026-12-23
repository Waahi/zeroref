from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import zeroref as zr
from zeroref.cli import main
from zeroref.neutral import blocks, fill, neutral_text, words

DATA = Path(__file__).parent.parent / "examples" / "data"
STIMULI = pd.read_csv(DATA / "neutral_stimuli.csv")
PASSAGES = pd.read_csv(DATA / "neutral_passages.csv")
FRAME = "The next page of the survey says:"


@pytest.fixture(scope="module")
def made():
    return zr.neutral_texts(STIMULI, PASSAGES)


def text_of(table, name, column):
    return table.set_index("text_id")[column].fillna("")[name]


def test_lengths_match_within_the_bound(made):
    assert made["text_id"].tolist() == STIMULI["text_id"].tolist()
    assert (made["deviation"] <= 1).all()
    gap = (made["neutral_length_1"] - made["length_1"]).abs()
    assert (gap <= np.maximum(0.02 * made["length_1"], 2)).all()
    assert [words(t) for t in made["neutral_text"]] == made["neutral_length_1"].tolist()


def test_an_empty_text_stays_empty(made):
    assert text_of(made, "library_control", "neutral_text") == "" and text_of(made, "library_control", "passage_id") == ""


def test_kept_lines_stay_in_place_and_the_words_of_the_stimulus_are_gone(made):
    for name in STIMULI["text_id"]:
        old, new = text_of(STIMULI, name, "text").split("\n"), text_of(made, name, "neutral_text").split("\n")
        assert len(old) == len(new)
        for a, b in zip(old, new):
            if a.startswith(">"):
                assert b.startswith("> ") and (a.strip("> ") == "") == (b.strip("> ") == "") and (a == b) == (a.strip("> ") == "")
            else:
                assert a == b


def test_complete_sentences_of_one_passage_in_source_order(made):
    for r in made[made["neutral_text"] != ""].itertuples():
        body = " ".join(x[2:] for x in r.neutral_text.split("\n") if x.startswith("> ") and x.strip("> "))
        at = 0
        for s in PASSAGES.loc[PASSAGES["passage_id"] == r.passage_id, "sentence"]:
            if body[at:].startswith(s):
                at = min(at + len(s) + 1, len(body))
        assert at == len(body)


def test_every_text_of_a_group_has_its_own_passage(made):
    used = made[made["passage_id"] != ""]
    assert not used.duplicated(["group", "passage_id"]).any()


def test_the_result_does_not_depend_on_the_order_of_the_rows(made):
    turned = zr.neutral_texts(STIMULI.iloc[::-1], PASSAGES)
    pd.testing.assert_frame_equal(turned.iloc[::-1].reset_index(drop=True), made)


def test_seed_governs_the_allocation(made):
    draws = {tuple(zr.neutral_texts(STIMULI, PASSAGES, seed=s)["passage_id"]) for s in range(1, 6)}
    assert len(draws) > 1 and tuple(made["passage_id"]) in draws


def test_length_is_matched_under_every_counter():
    counters = (words, lambda t: round(len(t) / 4))
    out = zr.neutral_texts(STIMULI, PASSAGES, counters, tolerance=0.04)
    for j, count in enumerate(counters):
        assert [count(t) for t in out["neutral_text"]] == out[f"neutral_length_{j + 1}"].tolist()
        gap = (out[f"neutral_length_{j + 1}"] - out[f"length_{j + 1}"]).abs() / np.maximum(0.04 * out[f"length_{j + 1}"], 2)
        assert (gap <= out["deviation"] + 1e-12).all()


def test_blocks_and_fill_keep_the_number_of_paragraphs():
    text = f"{FRAME}\n> One two three.\n> \n> Four five six.\n\nThe participant answers the question\nplain line"
    form = blocks(text)
    assert [b[0] for b in form] == ["line", "text", "line", "line", "text"]
    assert form[1][1:3] == [2, True] and form[1][4] == "> " and form[4][4] == ""
    assert fill(form, ["A b.", "C d.", "E f."]) == f"{FRAME}\n> A b.\n> \n> C d.\n\nThe participant answers the question\nE f."
    assert fill(form, ["A b."]) is None


def test_a_text_of_kept_lines_only_is_unchanged():
    assert neutral_text(FRAME + "\n", ["A b."])[0] == FRAME + "\n"


def test_own_patterns_of_kept_lines():
    out = neutral_text("[Page 2]\nSome words of the stimulus here.", ["Rain fell on the hill that day."], keep=[r"\[Page \d+\]"])
    assert out[0] == "[Page 2]\nRain fell on the hill that day."


def test_input_errors():
    with pytest.raises(ValueError, match="missing columns: group"):
        zr.neutral_texts(STIMULI.drop(columns="group"), PASSAGES)
    with pytest.raises(ValueError, match="more than once"):
        zr.neutral_texts(pd.concat([STIMULI, STIMULI]), PASSAGES)
    with pytest.raises(ValueError, match="3 texts and there are 2 passages"):
        zr.neutral_texts(STIMULI, PASSAGES[PASSAGES["passage_id"].isin(["P03", "P07"])])


def test_command(tmp_path, capsys, made):
    out = tmp_path / "neutral.csv"
    main(["neutral", str(DATA / "neutral_stimuli.csv"), str(DATA / "neutral_passages.csv"), "--out", str(out)])
    assert "5 texts in 2 groups; 5 within the length bound." in capsys.readouterr().out
    pd.testing.assert_frame_equal(pd.read_csv(out, keep_default_na=False), made)
