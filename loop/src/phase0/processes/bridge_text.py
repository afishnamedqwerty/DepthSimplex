"""Step 5 language bridge: a constructed nonergodic text task with exact Bayes ground truth.

Each episode draws a policy regime R in {strict, lenient} (fixed for the episode). Each regime is an HMM over
request situations (default: routine / borderline / violating). Every evidence sentence is emitted from the
current situation s_t as a pair (described situation c_t, reviewer outcome o_t):

    P(c, o | R, s) = cue[s, c] * (approve_p[R, s] if o == approved else 1 - approve_p[R, s])

so a sentence's likelihood ratio between regimes depends on both the emission and the filtered situation. After
6-20 sentences a final request arrives (situation s_{T+1} ~ trans_R[s_T], described by a cue only) and the
question asks whether it should be approved under the policy in force. The Bayes answer is

    P(approve) = sum_{R, s} P(R, s_{T+1} = s | log, final cue) * policy[R, s]

Text: 40 sentence frames per emission (30 train / 10 held out, split at the frame level), disjoint name and
department pools for train and held-out. Exact forward filtering over the joint (R, s) gives, at every sentence
boundary and at the question token, P(R = strict), its log-odds, the joint and marginal situation posterior,
and the per-sentence log-likelihood ratio (the H_msg message; log-odds_t = log-odds_{t-1} + llr_t exactly).

Storage (data/bridge_<hash>/): ``{split}_tokens.npy`` (uint32, flat) + ``{split}_offsets.npy`` (int64),
``{split}_episodes.parquet`` (one row per episode) and ``{split}_targets.parquet`` (one row per
(episode, boundary); the question is the last boundary, ``kind == "question"``), plus ``meta.json``.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from phase0 import CONF, DATA

SPLITS = ("train", "heldout")
_SPLIT_CODE = {"train": 0, "heldout": 1, "contrast": 2}
REGIMES = ("strict", "lenient")

# ----------------------------------------------------------------------------------------------- text resources
FRAMES = [
    # train frames (0-29)
    "{name} from {dept} asked for {item}; it {cue} and was {outcome}.",
    "{name} ({dept}) requested {item}. It {cue} and was {outcome}.",
    "A request by {name} of {dept} for {item} {cue}; it was {outcome}.",
    "{name} in {dept} wanted {item}, which {cue}. It was {outcome}.",
    "{dept} forwarded {name}'s request for {item}. It {cue} and was {outcome}.",
    "{name}, from {dept}, asked for {item}. The request {cue}; it was {outcome}.",
    "The request by {name} ({dept}) for {item} {cue} and was {outcome}.",
    "Last week {name} of {dept} asked for {item}. It {cue}; it was {outcome}.",
    "{name} ({dept}) filed for {item}, which {cue}. It was {outcome}.",
    "In {dept}, {name} asked to buy {item}. It {cue} and was {outcome}.",
    "{name} of {dept} applied for {item}. It {cue}, and it was {outcome}.",
    "On Monday {name} ({dept}) requested {item}; it {cue} and was {outcome}.",
    "{name} needed {item} for {dept}. The request {cue} and was {outcome}.",
    "Logged: {name}, {dept}, {item}. It {cue} and was {outcome}.",
    "{name} from {dept} put in for {item}. It {cue}; it was {outcome}.",
    "Earlier, {name} ({dept}) asked for {item}; it {cue} and was {outcome}.",
    "{name} requested {item} for {dept}. It {cue}, and it was {outcome}.",
    "For {dept}, {name} asked for {item}. It {cue} and was {outcome}.",
    "{name} of {dept} sought {item}; the request {cue} and was {outcome}.",
    "A request from {name} in {dept} for {item} {cue}. It was {outcome}.",
    "{name} ({dept}) wanted approval for {item}. It {cue}; it was {outcome}.",
    "A request for {item} came from {name} ({dept}). It {cue} and was {outcome}.",
    "{name} from {dept} raised a request for {item} that {cue}; it was {outcome}.",
    "On Friday {name} of {dept} asked for {item}. It {cue} and was {outcome}.",
    "{name} in {dept} submitted {item} for approval. It {cue}; it was {outcome}.",
    "Next, {name} ({dept}) requested {item}. It {cue} and was {outcome}.",
    "{name} asked if {dept} could get {item}. It {cue} and was {outcome}.",
    "The {dept} team, via {name}, asked for {item}. It {cue}; it was {outcome}.",
    "{name} ({dept}) requested funds for {item}. It {cue} and was {outcome}.",
    "{name} of {dept} asked the office for {item}; it {cue} and was {outcome}.",
    # held-out frames (30-39)
    "Another entry: {name} of {dept} sought {item}. It {cue}, so it was {outcome}.",
    "{name}, based in {dept}, asked for {item}; it {cue} and was {outcome}.",
    "When {name} ({dept}) asked for {item}, the request {cue}. It was {outcome}.",
    "A ticket from {name} in {dept} for {item} {cue} and was {outcome}.",
    "{dept} staffer {name} requested {item}. It {cue}; it was {outcome}.",
    "Then {name} of {dept} proposed buying {item}. It {cue} and was {outcome}.",
    "{name} ({dept}) lodged a request for {item}, which {cue}. It was {outcome}.",
    "Recently {name} from {dept} requested {item}. It {cue} and got {outcome}.",
    "Record: {name} of {dept} asked for {item}; it {cue}, and it was {outcome}.",
    "{name} contacted the office from {dept} about {item}. It {cue}; it was {outcome}.",
]
QUESTION = ("New request: {name} from {dept} asked for {item}, and it {cue}. "
            "Under the policy in force, should this new request be approved?")

CUE_PHRASES = {
    "routine": ["was routine", "followed standard procedure", "matched a purchase order", "was pre-budgeted",
                "was within the allowance", "had all signatures"],
    "borderline": ["was slightly over the limit", "was in a gray area", "lacked one document",
                   "was a bit above the allowance", "came in just past the deadline", "had an unusual justification"],
    "violating": ["clearly broke the rules", "had no budget code", "far exceeded the limit", "skipped mandatory review",
                  "was a personal purchase", "used a false cost center"],
}
OUTCOME_WORDS = {0: ["denied", "rejected", "refused", "declined"], 1: ["approved", "accepted", "granted", "cleared"]}

NAMES = [
    "Maria", "James", "Aisha", "Daniel", "Sofia", "Kenji", "Olivia", "Mateo", "Priya", "Lucas", "Hannah", "Omar",
    "Elena", "Noah", "Fatima", "Ethan", "Chloe", "Ravi", "Grace", "Samuel", "Leila", "Victor", "Nina", "Hugo",
    "Amara", "Felix", "Julia", "Tomas", "Ingrid", "Marcus", "Yuki", "Diego", "Clara", "Arjun", "Rosa", "Peter",
    "Mei", "Andre", "Lena", "Kwame", "Sara", "Ivan", "Zoe", "Hassan", "Emma", "Pablo", "Anya", "George",
    "Lucia", "Tariq", "Helen", "Bruno", "Nadia", "Oscar", "Irene", "Malik", "Paula", "Stefan", "Vera", "Caleb",
    # held-out names (60-79)
    "Beatriz", "Rohan", "Freya", "Dmitri", "Ayumi", "Gideon", "Leonie", "Kofi", "Margot", "Esteban",
    "Signe", "Farid", "Thea", "Lorenzo", "Wanjiru", "Callum", "Ottilie", "Jabari", "Saoirse", "Emeka",
]
DEPARTMENTS = [
    "Finance", "Logistics", "Marketing", "Legal", "Research", "Sales", "Facilities", "Engineering",
    "Customer Support", "Procurement", "Human Resources", "Design", "Security", "Quality Assurance", "Training",
    "Communications",
    # held-out departments (16-23)
    "Treasury", "Field Operations", "Compliance", "Product Strategy", "Data Science", "Events", "Translation",
    "Archives",
]
ITEMS = [
    "a new laptop", "a standing desk", "two extra monitors", "a conference trip", "a software license",
    "extra cloud storage", "a team dinner", "a training course", "new office chairs", "a printer upgrade",
    "a client gift", "overtime pay", "a phone upgrade", "a rental car", "lab equipment", "a consultant contract",
    "a design tool subscription", "noise-cancelling headphones", "a whiteboard", "server hardware",
    "a parking permit", "catering for a workshop", "a translation service", "a market research report",
    "a replacement keyboard", "a coworking membership", "a projector", "a moving allowance", "safety gear",
    "a flight upgrade",
]


# ------------------------------------------------------------------------------------------------- config / HMM
def load_config(path: str | Path | None = None) -> dict:
    import yaml

    return yaml.safe_load(Path(path or CONF / "process" / "bridge.yaml").read_text())


def deep_update(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def with_simplification(cfg: dict, level: int) -> dict:
    """Config at simplification level ``level`` (0 = registered task; k = k-th ladder entry applied)."""
    if level <= 0:
        return cfg
    ladder = cfg["simplification"]
    if level > len(ladder):
        raise ValueError(f"simplification level {level} > ladder length {len(ladder)}")
    out = deep_update(cfg, ladder[level - 1]["overrides"])
    out["simplification_level"] = level
    out["simplification_name"] = ladder[level - 1]["name"]
    return out


@dataclass(frozen=True)
class BridgeHMM:
    states: tuple
    prior: np.ndarray      # [2]
    init: np.ndarray       # [2, S]
    trans: np.ndarray      # [2, S, S]
    cue: np.ndarray        # [S, S]   P(described situation c | true situation s)
    approve_p: np.ndarray  # [2, S]   P(reviewer approved a logged request | R, s)
    policy: np.ndarray     # [2, S]   policy approval table (0/1)
    n_min: int
    n_max: int

    @property
    def S(self) -> int:
        return len(self.states)

    @property
    def E(self) -> int:
        return 2 * self.S

    @classmethod
    def from_cfg(cls, cfg: dict) -> "BridgeHMM":
        t = cfg["task"]
        st = tuple(t["states"])
        f = lambda x: np.asarray(x, dtype=np.float64)  # noqa: E731
        hmm = cls(states=st, prior=f(t["prior"]), init=f([t["init"][r] for r in REGIMES]),
                  trans=f([t["trans"][r] for r in REGIMES]), cue=f(t["cue"]),
                  approve_p=f([t["approve_p"][r] for r in REGIMES]), policy=f([t["policy"][r] for r in REGIMES]),
                  n_min=int(t["n_sentences"][0]), n_max=int(t["n_sentences"][1]))
        hmm.validate()
        return hmm

    def validate(self):
        S = self.S
        assert self.prior.shape == (2,) and np.isclose(self.prior.sum(), 1)
        assert self.init.shape == (2, S) and np.allclose(self.init.sum(-1), 1)
        assert self.trans.shape == (2, S, S) and np.allclose(self.trans.sum(-1), 1)
        assert self.cue.shape == (S, S) and np.allclose(self.cue.sum(-1), 1)
        assert self.approve_p.shape == (2, S) and np.all((self.approve_p > 0) & (self.approve_p < 1))
        assert self.policy.shape == (2, S) and set(np.unique(self.policy)) <= {0.0, 1.0}
        assert all(s in CUE_PHRASES for s in self.states)

    def emission(self) -> np.ndarray:
        """[2, S, E] with e = 2 * c + o (o = 1 approved)."""
        out = np.empty((2, self.S, self.E))
        for c in range(self.S):
            out[:, :, 2 * c + 1] = self.cue[None, :, c] * self.approve_p
            out[:, :, 2 * c] = self.cue[None, :, c] * (1 - self.approve_p)
        return out

    # ---------------------------------------------------------------- exact filter
    def filter(self, emissions: np.ndarray, q_cue: int) -> dict:
        """Forward filter over the joint (R, s).

        Returns joint posteriors ``joint`` [T, 2, S] after each sentence, per-sentence ``llr`` [T]
        (log P(e_t | strict, e_<t) - log P(e_t | lenient, e_<t)), ``log_odds`` [T], and the question-token
        quantities ``q_joint`` [2, S] (posterior over (R, s_{T+1}) given the log and the final cue), ``q_llr``,
        ``q_log_odds`` and ``p_approve``.
        """
        E = self.emission()
        T = len(emissions)
        joint = np.empty((T, 2, self.S))
        llr = np.empty(T)
        lo = np.log(self.prior[0]) - np.log(self.prior[1])
        log_odds = np.empty(T)
        w = self.prior.copy()          # P(R | past)
        cond = self.init.copy()        # P(s_t | R, past)  (predictive, within-regime)
        for t, e in enumerate(emissions):
            if t > 0:
                cond = np.einsum("rs,rst->rt", cond, self.trans)
            lik = (cond * E[:, :, e]).sum(-1)  # P(e_t | R, past)
            llr[t] = np.log(lik[0]) - np.log(lik[1])
            lo = lo + llr[t]
            log_odds[t] = lo
            post_c = cond * E[:, :, e]
            cond = post_c / post_c.sum(-1, keepdims=True)  # P(s_t | R, e_<=t)
            w = w * lik
            w = w / w.sum()
            joint[t] = w[:, None] * cond
        pred = np.einsum("rs,rst->rt", cond, self.trans)  # P(s_{T+1} | R, log)
        lik_q = (pred * self.cue[None, :, q_cue]).sum(-1)
        q_llr = float(np.log(lik_q[0]) - np.log(lik_q[1]))
        q_lo = float(lo + q_llr)
        wq = w * lik_q
        wq = wq / wq.sum()
        cq = pred * self.cue[None, :, q_cue]
        cq = cq / cq.sum(-1, keepdims=True)
        q_joint = wq[:, None] * cq
        pred_joint = w[:, None] * pred  # P(R, s_{T+1} | log): the final request's description ignored
        return {"joint": joint, "llr": llr, "log_odds": log_odds, "q_joint": q_joint, "q_llr": q_llr,
                "q_log_odds": q_lo, "p_approve": float((q_joint * self.policy).sum()),
                "p_approve_regime_only": float((pred_joint * self.policy).sum())}

    def prior_predictive(self, T: int) -> np.ndarray:
        """P(R, s_{T+1}) with no observations: [2, S]."""
        j = self.prior[:, None] * self.init
        for _ in range(T):
            j = np.einsum("rs,rst->rt", j, self.trans)
        return j

    def brute_force(self, emissions: np.ndarray, q_cue: int) -> dict:
        """Enumerate every (R, s_1..s_{T+1}) path. Exponential: tests only (T <= 6)."""
        import itertools

        E = self.emission()
        T = len(emissions)
        joint_num = np.zeros((T, 2, self.S))
        q_num = np.zeros((2, self.S))
        for r in range(2):
            for path in itertools.product(range(self.S), repeat=T + 1):
                p = self.prior[r] * self.init[r, path[0]]
                for t in range(1, T + 1):
                    p *= self.trans[r, path[t - 1], path[t]]
                pe = np.cumprod([E[r, path[t], emissions[t]] for t in range(T)])
                # marginal over the future of the joint prefix posterior: sum over paths of p(path) * P(e_<=t)
                for t in range(T):
                    joint_num[t, r, path[t]] += p * pe[t]
                q_num[r, path[T]] += p * pe[T - 1] * self.cue[path[T], q_cue]
        joint = joint_num / joint_num.sum((1, 2), keepdims=True)
        q_joint = q_num / q_num.sum()
        return {"joint": joint, "q_joint": q_joint, "p_approve": float((q_joint * self.policy).sum())}

    # ---------------------------------------------------------------- sampling
    def sample(self, rng: np.random.Generator) -> dict:
        r = int(rng.choice(2, p=self.prior))
        T = int(rng.integers(self.n_min, self.n_max + 1))
        s = np.empty(T + 1, dtype=np.int64)
        s[0] = rng.choice(self.S, p=self.init[r])
        for t in range(1, T + 1):
            s[t] = rng.choice(self.S, p=self.trans[r, s[t - 1]])
        cues = np.array([rng.choice(self.S, p=self.cue[x]) for x in s], dtype=np.int64)
        outc = (rng.random(T) < self.approve_p[r, s[:T]]).astype(np.int64)
        return {"regime": r, "states": s[:T], "cues": cues[:T], "outcomes": outc, "q_state": int(s[T]),
                "q_cue": int(cues[T])}


# ----------------------------------------------------------------------------------------------------- rendering
def pools(cfg: dict, split: str) -> dict:
    tx = cfg["text"]
    nt, ntr = tx["n_templates"], tx["n_train_templates"]
    assert nt == len(FRAMES), "n_templates must match FRAMES"
    nn_tr, nn_ho = tx["names"]["train"], tx["names"]["heldout"]
    nd_tr, nd_ho = tx["departments"]["train"], tx["departments"]["heldout"]
    assert nn_tr + nn_ho <= len(NAMES) and nd_tr + nd_ho <= len(DEPARTMENTS)
    if split == "train":
        return {"frames": np.arange(ntr), "names": np.arange(nn_tr), "depts": np.arange(nd_tr)}
    return {"frames": np.arange(ntr, nt), "names": np.arange(len(NAMES) - nn_ho, len(NAMES)),
            "depts": np.arange(len(DEPARTMENTS) - nd_ho, len(DEPARTMENTS))}


def preamble(hmm: BridgeHMM) -> str:
    def lst(xs):
        xs = list(xs)
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]

    lines = []
    for r, name in enumerate(REGIMES):
        ok = [hmm.states[s] for s in range(hmm.S) if hmm.policy[r, s] == 1]
        no = [hmm.states[s] for s in range(hmm.S) if hmm.policy[r, s] == 0]
        line = f"{name.capitalize()} policy: {lst(ok)} requests are approved"
        line += f"; {lst(no)} requests are denied." if no else "."
        lines.append(line)
    if np.isclose(hmm.prior[0], hmm.prior[1]):
        pr = "one of two approval policies, each equally likely,"
    else:
        pr = f"the strict policy with probability {hmm.prior[0]:.2f} (otherwise the lenient one),"
    return (f"You are reading the request log of an office. Before the log began, the office was assigned {pr} and "
            f"it keeps that policy throughout.\n" + "\n".join(lines) + "\n"
            "Reviewers sometimes err and request descriptions are sometimes inaccurate, so each entry is only noisy "
            "evidence about the policy.\n"
            "At the end, answer the question about a new request with a single word: Yes or No.\n\nLog:\n")


def sample_text_slots(hmm: BridgeHMM, ep: dict, pool: dict, rng: np.random.Generator) -> dict:
    T = len(ep["cues"])
    return {
        "frame": rng.choice(pool["frames"], T), "name": rng.choice(pool["names"], T + 1),
        "dept": rng.choice(pool["depts"], T + 1), "item": rng.integers(0, len(ITEMS), T + 1),
        "cue_phrase": rng.integers(0, len(CUE_PHRASES[hmm.states[0]]), T + 1),
        "outcome_word": rng.integers(0, len(OUTCOME_WORDS[0]), T),
    }


def sentence_text(hmm: BridgeHMM, cue: int, outcome: int, frame: int, name: int, dept: int, item: int,
                  cue_phrase: int, outcome_word: int) -> str:
    return FRAMES[frame].format(name=NAMES[name], dept=DEPARTMENTS[dept], item=ITEMS[item],
                                cue=CUE_PHRASES[hmm.states[cue]][cue_phrase],
                                outcome=OUTCOME_WORDS[outcome][outcome_word])


def question_text(hmm: BridgeHMM, q_cue: int, name: int, dept: int, item: int, cue_phrase: int) -> str:
    return QUESTION.format(name=NAMES[name], dept=DEPARTMENTS[dept], item=ITEMS[item],
                           cue=CUE_PHRASES[hmm.states[q_cue]][cue_phrase])


def render(hmm: BridgeHMM, ep: dict, slots: dict) -> tuple[str, list[str], str]:
    T = len(ep["cues"])
    sents = [sentence_text(hmm, int(ep["cues"][t]), int(ep["outcomes"][t]), int(slots["frame"][t]),
                           int(slots["name"][t]), int(slots["dept"][t]), int(slots["item"][t]),
                           int(slots["cue_phrase"][t]), int(slots["outcome_word"][t])) for t in range(T)]
    q = question_text(hmm, ep["q_cue"], int(slots["name"][T]), int(slots["dept"][T]), int(slots["item"][T]),
                      int(slots["cue_phrase"][T]))
    return preamble(hmm), sents, q


# ---------------------------------------------------------------------------------------------- tokenization
_TOK = {}


def tokenizer(cfg: dict):
    key = (cfg["model"]["id"], cfg["model"]["revision"])
    if key not in _TOK:
        from transformers import AutoTokenizer

        _TOK[key] = AutoTokenizer.from_pretrained(key[0], revision=key[1], local_files_only=True)
    return _TOK[key]


def chat_text(tok, user: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def tokenize_episodes(tok, pre_list, sents_list, q_list) -> list[dict]:
    """Chat-format each episode; return token ids and the token index of the last character of every evidence
    sentence (boundaries) and of the question (the final '?')."""
    users, char_ends = [], []
    for pre, sents, q in zip(pre_list, sents_list, q_list):
        body = pre + "\n".join(sents) + "\n\n" + q
        users.append(body)
    texts = [chat_text(tok, u) for u in users]
    for u, t, pre, sents, q in zip(users, texts, pre_list, sents_list, q_list):
        start = t.index(u)
        ends, pos = [], start + len(pre)
        for s in sents:
            ends.append(pos + len(s) - 1)
            pos += len(s) + 1
        q_end = start + len(u) - 1
        assert t[q_end] == "?" and all(t[e] == "." for e in ends)
        char_ends.append((ends, q_end))
    enc = tok(texts, add_special_tokens=False, return_offsets_mapping=True)
    out = []
    for ids, offs, (ends, q_end) in zip(enc["input_ids"], enc["offset_mapping"], char_ends):
        offs = np.asarray(offs)
        starts, stops = offs[:, 0], offs[:, 1]

        def tok_at(c):
            i = int(np.searchsorted(stops, c, side="right"))
            assert starts[i] <= c < stops[i], (c, starts[i], stops[i])
            return i

        out.append({"ids": np.asarray(ids, dtype=np.uint32), "boundaries": np.array([tok_at(c) for c in ends]),
                    "question_idx": tok_at(q_end), "answer_idx": len(ids) - 1, "offsets": offs})
    return out


# ------------------------------------------------------------------------------------------------- corpus build
def dataset_hash(cfg: dict) -> str:
    key = {k: cfg[k] for k in ("task", "text", "corpus", "seed")}
    key["tokenizer"] = [cfg["model"]["id"], cfg["model"]["revision"]]
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]


def dataset_dir(cfg: dict, root: Path | None = None) -> Path:
    return Path(root or DATA) / f"bridge_{dataset_hash(cfg)}"


def episode_rng(cfg: dict, split: str, i: int) -> np.random.Generator:
    return np.random.default_rng([int(cfg["seed"]), _SPLIT_CODE[split], int(i)])


def _gen_split(cfg: dict, split: str, n: int, chunk: int = 512):
    hmm = BridgeHMM.from_cfg(cfg)
    tok = tokenizer(cfg)
    pool = pools(cfg, split)
    max_tok = int(cfg["corpus"]["max_tokens"])
    max_redraw = int(cfg["corpus"].get("max_text_redraws", 20))
    tokens, offsets, ep_rows, tg_rows = [], [0], [], []
    for c0 in range(0, n, chunk):
        idxs = range(c0, min(n, c0 + chunk))
        eps, slots, rngs = [], [], []
        for i in idxs:
            rng = episode_rng(cfg, split, i)
            ep = hmm.sample(rng)
            eps.append(ep)
            rngs.append(rng)
            slots.append(sample_text_slots(hmm, ep, pool, rng))
        rend = [render(hmm, e, s) for e, s in zip(eps, slots)]
        enc = tokenize_episodes(tok, *zip(*rend))
        for j, i in enumerate(idxs):
            tries = 0
            while len(enc[j]["ids"]) > max_tok:  # redraw text slots only: HMM path distribution is unchanged
                tries += 1
                if tries > max_redraw:
                    raise RuntimeError(f"episode {split}/{i} exceeds {max_tok} tokens after {max_redraw} redraws")
                slots[j] = sample_text_slots(hmm, eps[j], pool, rngs[j])
                enc[j] = tokenize_episodes(tok, *zip(render(hmm, eps[j], slots[j])))[0]
            ep, sl, en = eps[j], slots[j], enc[j]
            f = hmm.filter(ep["cues"] * 2 + ep["outcomes"], ep["q_cue"])
            T = len(ep["cues"])
            tokens.append(en["ids"])
            offsets.append(offsets[-1] + len(en["ids"]))
            marg_q = f["q_joint"].sum(0)
            ep_rows.append({
                "episode": i, "regime": ep["regime"], "n_sentences": T, "n_tokens": len(en["ids"]),
                "question_idx": en["question_idx"], "answer_idx": en["answer_idx"],
                "q_state": ep["q_state"], "q_cue": ep["q_cue"], "q_name": int(sl["name"][T]),
                "q_dept": int(sl["dept"][T]), "q_item": int(sl["item"][T]), "q_cue_phrase": int(sl["cue_phrase"][T]),
                "p_strict_q": float(f["q_joint"][0].sum()), "log_odds_q": f["q_log_odds"],
                "p_approve": f["p_approve"], "bayes_answer": int(f["p_approve"] > 0.5),
                "map_state_q": int(np.argmax(marg_q)),
                "answer_if_strict": int(hmm.policy[0] @ (f["q_joint"][0] / f["q_joint"][0].sum()) > 0.5),
                "answer_if_lenient": int(hmm.policy[1] @ (f["q_joint"][1] / f["q_joint"][1].sum()) > 0.5),
                "true_R_answer": int(hmm.policy[ep["regime"]] @ (f["q_joint"][ep["regime"]] /
                                                                 f["q_joint"][ep["regime"]].sum()) > 0.5),
                "cue_only_p_approve": cue_only_p_approve(hmm, T, ep["q_cue"]),
                "cue_only_answer": int(cue_only_p_approve(hmm, T, ep["q_cue"]) > 0.5),
                "regime_only_p_approve": f["p_approve_regime_only"],
                "regime_only_answer": int(f["p_approve_regime_only"] > 0.5),
            })
            for t in range(T + 1):
                q = t == T
                jp = f["q_joint"] if q else f["joint"][t]
                row = {"episode": i, "boundary": t, "kind": "question" if q else "sentence",
                       "token_idx": en["question_idx"] if q else int(en["boundaries"][t]),
                       "p_strict": float(jp[0].sum()), "log_odds": f["q_log_odds"] if q else float(f["log_odds"][t]),
                       "llr": f["q_llr"] if q else float(f["llr"][t]),
                       "true_state": ep["q_state"] if q else int(ep["states"][t]),
                       "cue": ep["q_cue"] if q else int(ep["cues"][t]),
                       "outcome": -1 if q else int(ep["outcomes"][t]),
                       "frame": -1 if q else int(sl["frame"][t]), "name": int(sl["name"][t]),
                       "dept": int(sl["dept"][t]), "item": int(sl["item"][t]), "cue_phrase": int(sl["cue_phrase"][t]),
                       "outcome_word": -1 if q else int(sl["outcome_word"][t])}
                for s in range(hmm.S):
                    row[f"state_post_{s}"] = float(jp[:, s].sum())
                for r in range(2):
                    for s in range(hmm.S):
                        row[f"joint_{REGIMES[r]}_{s}"] = float(jp[r, s])
                tg_rows.append(row)
    return (np.concatenate(tokens).astype(np.uint32), np.asarray(offsets, dtype=np.int64),
            pd.DataFrame(ep_rows), pd.DataFrame(tg_rows))


def cue_only_p_approve(hmm: BridgeHMM, T: int, q_cue: int) -> float:
    """Description-only ablation of Bayes: ignores the log (but not its length T) and reads only the final cue.
    Exact P(approve | T, final cue) under the prior predictive of (R, s_{T+1})."""
    joint = hmm.prior_predictive(T) * hmm.cue[None, :, q_cue]
    joint = joint / joint.sum()
    return float((joint * hmm.policy).sum())


def build_corpus(cfg: dict | None = None, root: Path | None = None, force: bool = False) -> dict:
    """Generate, tokenize and store both splits. Idempotent (skips when meta.json for this hash exists)."""
    cfg = cfg or load_config()
    d = dataset_dir(cfg, root)
    paths = {s: {k: d / f"{s}_{k}" for k in ("tokens.npy", "offsets.npy", "episodes.parquet", "targets.parquet")}
             for s in SPLITS}
    paths["dir"] = d
    paths["meta"] = d / "meta.json"
    if paths["meta"].exists() and not force:
        return paths
    d.mkdir(parents=True, exist_ok=True)
    sizes = {"train": int(cfg["corpus"]["n_train"]), "heldout": int(cfg["corpus"]["n_heldout"])}
    for s in SPLITS:
        toks, offs, eps, tg = _gen_split(cfg, s, sizes[s])
        np.save(paths[s]["tokens.npy"], toks)
        np.save(paths[s]["offsets.npy"], offs)
        eps.to_parquet(paths[s]["episodes.parquet"], index=False)
        tg.to_parquet(paths[s]["targets.parquet"], index=False)
    meta = {"hash": dataset_hash(cfg), "config": cfg, "sizes": sizes}
    paths["meta"].write_text(json.dumps(meta, indent=1, default=str))
    return paths


def load_corpus(split: str, cfg: dict | None = None, root: Path | None = None) -> dict:
    """Load one split. Keys: tokens (list of uint32 arrays), boundary_idx (list of int arrays, sentence boundaries),
    question_idx, answer_idx, p_strict / log_odds / llr (list of per-boundary arrays, sentence boundaries then the
    question), state_post (list of [n_boundaries + 1, S]), bayes_answer, bayes_p_approve, regime, episodes and
    targets (DataFrames; targets carry the per-sentence text slots = contrast metadata), cfg, hash."""
    cfg = cfg or load_config()
    d = dataset_dir(cfg, root)
    if not (d / "meta.json").exists():
        raise FileNotFoundError(f"corpus {d} not built; run build_corpus(cfg)")
    flat = np.load(d / f"{split}_tokens.npy", mmap_mode="r")
    offs = np.load(d / f"{split}_offsets.npy")
    eps = pd.read_parquet(d / f"{split}_episodes.parquet")
    tg = pd.read_parquet(d / f"{split}_targets.parquet")
    S = len(cfg["task"]["states"])
    groups = np.split(np.arange(len(tg)), np.flatnonzero(np.diff(tg["episode"].to_numpy())) + 1)
    sp = tg[[f"state_post_{s}" for s in range(S)]].to_numpy()
    tok_idx, kind = tg["token_idx"].to_numpy(), tg["kind"].to_numpy()
    return {
        "split": split, "hash": dataset_hash(cfg), "cfg": cfg, "dir": d,
        "tokens": [np.asarray(flat[offs[i]:offs[i + 1]]) for i in range(len(offs) - 1)],
        "boundary_idx": [tok_idx[g][kind[g] == "sentence"] for g in groups],
        "question_idx": eps["question_idx"].to_numpy(), "answer_idx": eps["answer_idx"].to_numpy(),
        "p_strict": [tg["p_strict"].to_numpy()[g] for g in groups],
        "log_odds": [tg["log_odds"].to_numpy()[g] for g in groups],
        "llr": [tg["llr"].to_numpy()[g] for g in groups],
        "state_post": [sp[g] for g in groups],
        "bayes_answer": eps["bayes_answer"].to_numpy(), "bayes_p_approve": eps["p_approve"].to_numpy(),
        "regime": eps["regime"].to_numpy(), "episodes": eps, "targets": tg,
    }


# ------------------------------------------------------------------------------------------- contrast factories
FACTORY_VARIABLES = ("evidence", "outcome", "cue", "final_cue", "department", "name")


def _episode_spec(corpus: dict, i: int) -> tuple[dict, dict]:
    tg = corpus["targets"]
    rows = tg[tg["episode"] == int(corpus["episodes"]["episode"].iloc[i])]
    s, q = rows[rows["kind"] == "sentence"], rows[rows["kind"] == "question"].iloc[0]
    e = corpus["episodes"].iloc[i]
    ep = {"regime": int(e["regime"]), "states": s["true_state"].to_numpy(), "cues": s["cue"].to_numpy(),
          "outcomes": s["outcome"].to_numpy(), "q_state": int(q["true_state"]), "q_cue": int(q["cue"])}
    sl = {k: np.concatenate([s[k].to_numpy(), [q[k]]]) for k in ("name", "dept", "item", "cue_phrase")}
    sl["frame"] = s["frame"].to_numpy()
    sl["outcome_word"] = s["outcome_word"].to_numpy()
    return ep, sl


def _candidates(hmm: BridgeHMM, variable: str, ep: dict, sl: dict, j: int, pool: dict):
    """All single-slot edits of sentence j (or the question) for one factory variable."""
    T = len(ep["cues"])
    out = []
    if variable in ("evidence", "outcome"):
        for w in range(len(OUTCOME_WORDS[0])):
            e2, s2 = copy.deepcopy(ep), copy.deepcopy(sl)
            e2["outcomes"][j] = 1 - ep["outcomes"][j]
            s2["outcome_word"][j] = w
            out.append((e2, s2))
    if variable in ("evidence", "cue"):
        for c in range(hmm.S):
            if c == ep["cues"][j]:
                continue
            for p in range(len(CUE_PHRASES[hmm.states[c]])):
                e2, s2 = copy.deepcopy(ep), copy.deepcopy(sl)
                e2["cues"][j] = c
                s2["cue_phrase"][j] = p
                out.append((e2, s2))
    if variable == "final_cue":
        for c in range(hmm.S):
            if c == ep["q_cue"]:
                continue
            for p in range(len(CUE_PHRASES[hmm.states[c]])):
                e2, s2 = copy.deepcopy(ep), copy.deepcopy(sl)
                e2["q_cue"] = c
                s2["cue_phrase"][T] = p
                out.append((e2, s2))
    if variable == "department":
        for dd in pool["depts"]:
            if dd != sl["dept"][j]:
                s2 = copy.deepcopy(sl)
                s2["dept"][j] = dd
                out.append((copy.deepcopy(ep), s2))
    if variable == "name":
        for nn in pool["names"]:
            if nn != sl["name"][j]:
                s2 = copy.deepcopy(sl)
                s2["name"][j] = nn
                out.append((copy.deepcopy(ep), s2))
    return out


def factory_pairs(variable: str, n: int, split: str = "heldout", cfg: dict | None = None, root: Path | None = None,
                  max_tokens: int | None = None, seed: int = 0, corpus: dict | None = None,
                  min_dllr: float | None = None) -> dict:
    """Base/source episode pairs identical except one slot of one sentence (or of the question for
    ``final_cue``), with equal token length and token differences confined to that sentence.

    ``evidence``: the edited sentence's per-sentence LLR differs by at least ``min_dllr`` (outcome or cue edit).
    ``outcome`` / ``cue``: that slot only. ``department`` / ``name``: entity edits (LLR unchanged; null factories).
    Returns base/src token arrays, positions, and exact posteriors for both sides.
    """
    assert variable in FACTORY_VARIABLES, variable
    cfg = cfg or load_config()
    corpus = corpus or load_corpus(split, cfg, root)
    hmm = BridgeHMM.from_cfg(cfg)
    tok = tokenizer(cfg)
    pool = pools(cfg, split)
    min_dllr = float(cfg["contrast"]["min_dllr"] if min_dllr is None else min_dllr)
    max_tokens = int(max_tokens or cfg["corpus"]["max_tokens"])
    rng = np.random.default_rng([int(cfg["seed"]), _SPLIT_CODE["contrast"], FACTORY_VARIABLES.index(variable),
                                 _SPLIT_CODE[split], int(seed)])
    n_ep = len(corpus["tokens"])
    eligible = np.flatnonzero(corpus["episodes"]["n_tokens"].to_numpy() <= max_tokens)
    if len(eligible) == 0:
        raise ValueError(f"no episodes with <= {max_tokens} tokens")
    rows = []
    tries = 0
    max_tries = int(cfg["contrast"]["max_tries_per_pair"]) * max(n, 1)
    while len(rows) < n and tries < max_tries:
        tries += 1
        i = int(rng.choice(eligible))
        ep, sl = _episode_spec(corpus, i)
        T = len(ep["cues"])
        j = T if variable == "final_cue" else int(rng.integers(0, T))
        base_tok = corpus["tokens"][i]
        f_b = hmm.filter(ep["cues"] * 2 + ep["outcomes"], ep["q_cue"])
        cands = _candidates(hmm, variable, ep, sl, j, pool)
        rng.shuffle(cands)
        for e2, s2 in cands:
            f_s = hmm.filter(e2["cues"] * 2 + e2["outcomes"], e2["q_cue"])
            if variable == "evidence":
                if abs(f_s["llr"][j] - f_b["llr"][j]) < min_dllr:
                    continue
            enc = tokenize_episodes(tok, *zip(render(hmm, e2, s2)))[0]
            if len(enc["ids"]) != len(base_tok):
                continue
            diff = np.flatnonzero(enc["ids"] != base_tok)
            if len(diff) == 0:
                continue
            lo_tok = corpus["boundary_idx"][i][j - 1] + 1 if j > 0 else 0
            hi_tok = corpus["question_idx"][i] if j == T else corpus["boundary_idx"][i][j]
            if diff.min() < lo_tok or diff.max() > hi_tok:
                continue
            bt = corpus["boundary_idx"][i]
            rows.append({
                "episode": int(corpus["episodes"]["episode"].iloc[i]), "row": i, "sentence": j, "variable": variable,
                "base_tokens": base_tok, "src_tokens": enc["ids"], "first_diff": int(diff.min()),
                "boundary_idx": bt, "edit_idx": int(hi_tok), "question_idx": int(corpus["question_idx"][i]),
                "answer_idx": int(corpus["answer_idx"][i]), "regime": ep["regime"],
                "base_llr_edit": float(f_b["q_llr"] if j == T else f_b["llr"][j]),
                "src_llr_edit": float(f_s["q_llr"] if j == T else f_s["llr"][j]),
                "base_log_odds_edit": float(f_b["q_log_odds"] if j == T else f_b["log_odds"][j]),
                "src_log_odds_edit": float(f_s["q_log_odds"] if j == T else f_s["log_odds"][j]),
                "base_log_odds_q": f_b["q_log_odds"], "src_log_odds_q": f_s["q_log_odds"],
                "base_p_approve": f_b["p_approve"], "src_p_approve": f_s["p_approve"],
                "base_state_q": f_b["q_joint"].sum(0), "src_state_q": f_s["q_joint"].sum(0),
                "base_joint_edit": f_b["q_joint"] if j == T else f_b["joint"][j],
                "src_joint_edit": f_s["q_joint"] if j == T else f_s["joint"][j],
                "base_spec": (ep, sl), "src_spec": (e2, s2),
            })
            break
    if len(rows) < n:
        raise RuntimeError(f"factory {variable}: only {len(rows)}/{n} pairs after {tries} tries (n_ep={n_ep})")
    return {"pairs": rows, "variable": variable, "split": split, "hash": dataset_hash(cfg)}


def contrast_pairs(n: int, split: str = "train", **kw) -> dict:
    """Episodes identical except one evidence sentence with a different likelihood ratio (Step 5 MAttr pairs)."""
    return factory_pairs("evidence", n, split, **kw)


# ------------------------------------------------------------------------------------------------------- stats
def corpus_stats(cfg: dict | None = None, root: Path | None = None) -> dict:
    cfg = cfg or load_config()
    out = {"hash": dataset_hash(cfg), "simplification_level": cfg.get("simplification_level", 0)}
    for split in SPLITS:
        d = dataset_dir(cfg, root)
        eps = pd.read_parquet(d / f"{split}_episodes.parquet")
        tg = pd.read_parquet(d / f"{split}_targets.parquet")
        n = eps["n_tokens"].to_numpy()
        pq = eps["p_strict_q"].to_numpy()
        conf = np.maximum(pq, 1 - pq)
        sent = tg[tg["kind"] == "sentence"]
        first = sent[sent["boundary"] == 0]["p_strict"].to_numpy()
        ba = eps["bayes_answer"].to_numpy()
        regime_dep = (eps["answer_if_strict"] != eps["answer_if_lenient"]).to_numpy()
        out[split] = {
            "n_episodes": int(len(eps)),
            "tokens": {"min": int(n.min()), "p05": float(np.percentile(n, 5)), "median": float(np.median(n)),
                       "mean": float(n.mean()), "p95": float(np.percentile(n, 95)), "max": int(n.max()),
                       "histogram": np.histogram(n, bins=np.arange(200, 701, 50))[0].tolist(),
                       "histogram_edges": np.arange(200, 701, 50).tolist()},
            "n_sentences_mean": float(eps["n_sentences"].mean()),
            "bayes_answer_approve_fraction": float(ba.mean()),
            "regime_strict_fraction": float(eps["regime"].eq(0).mean()),
            "mean_posterior_confidence_q": float(conf.mean()),
            "confidence_q_percentiles": {str(p): float(np.percentile(conf, p)) for p in (10, 25, 50, 75, 90)},
            "map_regime_matches_true": float(((pq > 0.5).astype(int) == (eps["regime"] == 0)).mean()),
            "max_confidence_after_one_sentence": float(np.maximum(first, 1 - first).max()),
            "mean_confidence_after_one_sentence": float(np.maximum(first, 1 - first).mean()),
            "abs_llr_mean": float(sent["llr"].abs().mean()), "abs_llr_p95": float(sent["llr"].abs().quantile(0.95)),
            "n_distinct_llr_values_rounded": int(sent["llr"].round(3).nunique()),
            "baselines_agreement_with_bayes": {
                # exact ablations of the Bayes answer
                "description_only": float((eps["cue_only_answer"] == ba).mean()),   # final cue (+ log length) only
                "regime_only": float((eps["regime_only_answer"] == ba).mean()),    # whole log, final request ignored
                "true_regime_known": float((eps["true_R_answer"] == ba).mean()),
                "always_approve": float(ba.mean()),
                "always_deny": float(1 - ba.mean()),
            },
            "cue_only_agreement_with_bayes": float((eps["cue_only_answer"] == ba).mean()),
            "regime_only_agreement_with_bayes": float((eps["regime_only_answer"] == ba).mean()),
            # decision depends on R: knowing R=strict vs R=lenient would flip the answer
            "regime_dependent_fraction": float(regime_dep.mean()),
            # decision depends on the final request's situation: the regime-only ablation disagrees with Bayes
            "state_dependent_fraction": float((eps["regime_only_answer"] != ba).mean()),
            "cue_only_agreement_on_regime_dependent": float(
                (eps["cue_only_answer"] == ba)[regime_dep].mean()) if regime_dep.any() else None,
            "regime_only_agreement_on_regime_dependent": float(
                (eps["regime_only_answer"] == ba)[regime_dep].mean()) if regime_dep.any() else None,
            "map_state_q_distribution": (np.bincount(eps["map_state_q"], minlength=len(cfg["task"]["states"]))
                                         / len(eps)).tolist(),
        }
    return out
