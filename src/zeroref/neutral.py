"""Matched neutral texts: for every stimulus text a neutral text of the same form and length.

Input, two tables:
    stimuli    text_id, group, text. The texts of one group are compared with one another (for example the conditions
               of one experiment and outcome), and each of them receives a passage of its own.
    passages   passage_id, sentence, one row per sentence in the order of the source. The passages should have no bearing
               on the outcomes of the experiments; the command cannot judge that.

What is kept. A text is read line by line. Empty lines and the lines that match a pattern of keep (page frames, records of
the participant's own actions) stay where they are. Every run of other lines is a block; its number of paragraphs, the
empty lines between them and a quotation mark ">" at the start of its lines are kept, and its words are replaced.
An empty text stays empty.

What is filled in. Complete sentences of one passage, in their source order, shared out over the blocks in proportion to
their length. The search starts from runs of adjacent sentences. If no run has the target length, single sentences are
added, left out or exchanged.

Length. Every counter is a function from a text to a number: words by default, tokens of a model with token_counter. A
text matches when its length differs from that of the stimulus by at most tolerance (a share) or least (units), whichever is
larger, under every counter. The column deviation gives the largest difference in units of this bound, so values up to 1 match.

Allocation. Within a group, passages go to texts by the assignment with the fewest texts outside the bound; among such
assignments the draw is random and governed by seed. Texts are taken in the order of text_id, so the result does not
depend on the order of the rows.
"""
import re

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

STIMULI = ["text_id", "group", "text"]
PASSAGES = ["passage_id", "sentence"]
KEEP = (r"The next page of the survey says:", r".*answers? the question")


def words(text):
    return len(text.split())


def token_counter(path):
    """Counter of the tokens of a model, from its tokenizer.json (needs the package tokenizers)."""
    from tokenizers import Tokenizer
    model = Tokenizer.from_file(str(path))
    return lambda text: len(model.encode(text, add_special_tokens=False).ids)


def blocks(text, keep=KEEP):
    """The lines of a text as ("line", line) for a kept line and ("text", paragraphs, spaced, characters, mark) for a run
    of other lines."""
    out = []
    for line in text.split("\n"):
        t = line.rstrip()
        if t == "" or any(re.fullmatch(p, t) for p in keep):
            out.append(("line", line))
            continue
        if not out or out[-1][0] != "text":
            out.append(["text", 0, False, 0, "> " if t.startswith(">") else ""])
        blank = t.strip("> ") == ""
        out[-1][1] += not blank
        out[-1][2] |= blank
        out[-1][3] += 0 if blank else len(t)
    return out


def fill(form, sentences):
    """The form with its text blocks filled by the sentences, or None with fewer sentences than blocks."""
    size = np.array([b[3] for b in form if b[0] == "text" and b[1]], float)
    if len(sentences) < len(size):
        return None
    end = np.cumsum([len(s) for s in sentences]) / sum(map(len, sentences)) if len(sentences) else np.zeros(0)
    cut = [0]
    for j, share in enumerate(np.cumsum(size)[:-1] / size.sum()):
        nearest = int(np.argmin(np.abs(end - share))) + 1
        cut.append(min(max(nearest, cut[-1] + 1), len(sentences) - (len(size) - 1 - j)))
    cut.append(len(sentences))
    lines, j = [], 0
    for b in form:
        if b[0] == "line":
            lines.append(b[1])
            continue
        _, paragraphs, spaced, _, mark = b
        if not paragraphs:
            lines.append(mark)
            continue
        part = sentences[cut[j]:cut[j + 1]]
        j += 1
        for i, x in enumerate(np.array_split(np.array(part, dtype=object), min(paragraphs, len(part)))):
            if i and spaced:
                lines.append(mark)
            lines.append(mark + " ".join(x))
    return "\n".join(lines)


def neutral_text(text, sentences, counters=(words,), tolerance=0.02, least=2, keep=KEEP):
    """Neutral text from the sentences of one passage. Returns the text, its lengths, the deviation in units of the
    bound, and the numbers of the sentences used."""
    count = lambda t: np.array([c(t) for c in counters])
    target = count(text)
    form = blocks(text, keep)
    slots = sum(b[0] == "text" and b[1] > 0 for b in form)
    if not slots:
        return text, target, 0.0, []
    if len(sentences) < slots:
        return None, None, np.inf, []
    bound = np.maximum(tolerance * target, least)
    length = np.array([count(" " + s) for s in sentences])
    paragraphs = sum(b[1] for b in form if b[0] == "text")
    frame = [count(fill(form, ["A."] * k)) - k * count(" A.") for k in range(slots, paragraphs + 1)]
    frame = np.array([frame[min(max(k, slots), paragraphs) - slots] for k in range(len(sentences) + 1)])
    total = np.vstack([np.zeros(len(counters), int), np.cumsum(length, 0)])
    first, last = np.triu_indices(len(sentences) + 1, slots)
    order = np.argsort(np.max(np.abs(total[last] - total[first] + frame[last - first] - target) / bound, 1), kind="stable")
    best = (None, None, np.inf, [])

    def run(q):
        used = np.zeros(len(sentences), bool)
        used[first[q]:last[q]] = True
        return used

    def better(used):
        nonlocal best
        rows = np.flatnonzero(used)
        t = fill(form, [sentences[i] for i in rows])
        n = count(t)
        deviation = float(np.max(np.abs(n - target) / bound))
        if deviation < best[2]:
            best = (t, n, deviation, rows.tolist())
        return best[2] <= 1

    if any(better(run(q)) for q in order[:25]):
        return best
    for q in order[:150]:
        used = run(q)
        for _ in range(30):
            gap = length[used].sum(0) + frame[used.sum()] - target
            single = np.max(np.abs(gap + np.where(used, -1, 1)[:, None] * length) / bound, 1)
            if used.sum() <= slots:
                single[used] = np.inf
            inside, outside = np.flatnonzero(used), np.flatnonzero(~used)
            swap = np.max(np.abs(gap - length[inside][:, None] + length[outside][None]) / bound, 2) if len(outside) else np.full((1, 1), np.inf)
            if min(single.min(), swap.min()) >= np.max(np.abs(gap) / bound) - 1e-9:
                break
            if single.min() <= swap.min():
                used[single.argmin()] ^= True
            else:
                a, b = np.unravel_index(swap.argmin(), swap.shape)
                used[inside[a]], used[outside[b]] = False, True
        if better(used):
            break
    return best


def neutral_texts(stimuli, passages, counters=(words,), tolerance=0.02, least=2, keep=KEEP, seed=1):
    """One row per stimulus, in the order of the input: text_id, group, passage_id, neutral_text, the lengths of both texts
    under every counter, and the deviation in units of the bound."""
    for name, table, columns in (("stimuli", stimuli, STIMULI), ("passages", passages, PASSAGES)):
        missing = [c for c in columns if c not in table]
        if missing:
            raise ValueError(f"{name}: missing columns: {', '.join(missing)}")
    if stimuli["text_id"].duplicated().any():
        raise ValueError("stimuli: text_id occurs more than once")
    source = {k: list(g["sentence"]) for k, g in passages.groupby("passage_id", sort=True)}
    names, rng, made, out = list(source), np.random.default_rng(seed), {}, []
    for _, g in stimuli.assign(text=stimuli["text"].fillna("")).sort_values("text_id").groupby("group", sort=True):
        if len(g) > len(names):
            raise ValueError(f"group {g['group'].iloc[0]!r} has {len(g)} texts and there are {len(names)} passages")
        for t in g["text"]:
            for k in names:
                if (t, k) not in made:
                    made[t, k] = neutral_text(t, source[k], counters, tolerance, least, keep)
        outside = np.array([[made[t, k][2] > 1 for k in names] for t in g["text"]], float)
        _, column = linear_sum_assignment(outside + 1e-4 * rng.random(outside.shape))
        for r, c in zip(g.itertuples(), column):
            text, n, deviation, _ = made[r.text, names[c]]
            if text is None:
                raise ValueError(f"text {r.text_id!r}: passage {names[c]!r} has fewer sentences than the text has blocks")
            row = dict(index=r.Index, text_id=r.text_id, group=r.group, passage_id=names[c] if r.text else "", neutral_text=text)
            for j, count in enumerate(counters):
                row |= {f"length_{j + 1}": count(r.text), f"neutral_length_{j + 1}": int(n[j])}
            out.append(row | {"deviation": deviation})
    return pd.DataFrame(out).set_index("index").loc[stimuli.index].reset_index(drop=True)
