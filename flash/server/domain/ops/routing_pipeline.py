"""One routing training round, phase by phase: dataset, replay, judge, scorer SFT, eval scoring.

The round's I/O (backend dataset, serving, River, training runs) sits behind ``RoundIO`` so the
phases stay testable. Every phase records its results under the round's folder as it goes, so a
round claimed again after a plane restart resumes with only the work that has no recorded result
and never replays, judges or trains twice. See flash.server.domain.ops.routing_rounds for the
store, the runner and the callbacks.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from flash._internal.fileio import secure_json_write
from flash.routing import dataset as round_dataset
from flash.routing import labels
from flash.routing.metrics import CandidateOutcome, EvalRow, compute_metrics
from flash.routing.prompt import scorer_messages, scorer_user_prompt, supports_text_routing

logger = logging.getLogger(__name__)

# Replays of freesolo candidates are internal $0 traffic, but they still use the fleet: a round
# stops (fails) before its freesolo replays are estimated to cost more than this at serving prices.
REPLAY_BUDGET_USD = 25.0
# Planned freesolo replay cost may use at most this share of the budget; the train split is
# trimmed to fit before anything is sent, so the hard stop is a backstop rather than the plan.
REPLAY_PLAN_SHARE = 0.8
MAX_FAILURE_RATE = 0.2
CONCURRENCY_ENV = "FLASH_ROUTING_CONCURRENCY"
DEFAULT_CONCURRENCY = 16


class RoundAborted(RuntimeError):
    """The round cannot succeed (a cap or failure-rate rule); its message is the callback error."""


class RoundStopped(RuntimeError):
    """The runner is stopping or lost the round; another claim resumes it."""


class RoundIO(Protocol):
    judge_model: str

    def fetch_dataset(self, url: str) -> Iterable[str]: ...

    def prices(self, org_id: str, ref: dict) -> tuple[float, float]: ...

    def chat(self, org_id: str, ref: dict, body: dict) -> dict: ...

    def judge(self, messages: list[dict]) -> str: ...

    def new_scorer_run_id(self) -> str: ...

    def submit_scorer(
        self,
        round_id: str,
        org_id: str,
        project_id: str,
        records: list,
        run_id: str,
        *,
        stopped: Callable[[], bool],
    ) -> None: ...

    def wait_scorer(
        self, run_id: str, org_id: str, project_id: str, stopped: Callable[[], bool]
    ) -> str: ...

    def score(self, org_id: str, project_id: str, checkpoint_id: str, messages: list) -> dict: ...


@dataclass(frozen=True)
class RoundSpec:
    round_id: str
    org_id: str
    project_id: str
    router: dict
    dataset_url: str

    @property
    def current(self) -> dict:
        return self.router["current"]

    @property
    def candidates(self) -> list[dict]:
        return list(self.router["candidates"])


def _concurrency() -> int:
    raw = (os.environ.get(CONCURRENCY_ENV) or "").strip()
    try:
        value = int(raw) if raw else DEFAULT_CONCURRENCY
    except ValueError:
        value = DEFAULT_CONCURRENCY
    return value if value > 0 else DEFAULT_CONCURRENCY


def _key(row_id: str, model: str) -> str:
    return f"{row_id}\t{model}"


class _Journal:
    """Append-only JSONL results of one phase, keyed by (request id, candidate model)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.records: dict[str, dict] = {}
        try:
            lines = path.read_text().splitlines()
        except FileNotFoundError:
            lines = []
        for line in lines:
            try:
                record = json.loads(line)
            except ValueError:
                continue  # a torn final line from a crash mid-write: that item runs again
            if isinstance(record, dict) and "key" in record:
                self.records.setdefault(record["key"], record)
        self.failed = sum(1 for record in self.records.values() if "error" in record)
        if lines and not path.read_bytes().endswith(b"\n"):
            with path.open("a") as handle:
                handle.write("\n")

    def add(self, record: dict) -> None:
        with self.lock:
            if record["key"] in self.records:
                return
            with self.path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self.records[record["key"]] = record
            self.failed += int("error" in record)

    def failures(self) -> int:
        return self.failed


class RoundExecution:
    """Runs one round's phases; ``update`` persists row fields and raises RoundStopped if lost."""

    def __init__(
        self,
        spec: RoundSpec,
        io: RoundIO,
        folder: Path,
        *,
        update: Callable[..., None],
        stopped: Callable[[], bool],
        scorer_run_id: str | None = None,
        scorer_model: str | None = None,
    ) -> None:
        self.spec, self.io, self.folder = spec, io, folder
        self.update, self.stopped = update, stopped
        self.scorer_run_id, self.scorer_model = scorer_run_id, scorer_model
        self.models = [ref["model"] for ref in spec.candidates]
        self.refs = {ref["model"]: ref for ref in spec.candidates}
        self.prices = {
            ref["model"]: io.prices(spec.org_id, ref) for ref in [spec.current, *spec.candidates]
        }
        # The router's prices are for comparing operating points. User overrides (even $0)
        # cannot change the fleet expense used to enforce the internal replay budget.
        self.fleet_rates = {
            ref["model"]: io.prices(spec.org_id, {"model": ref["model"], "provider": "freesolo"})
            for ref in spec.candidates
            if ref["provider"] == "freesolo"
        }
        if any(min(prices) <= 0 for prices in self.fleet_rates.values()):
            raise RoundAborted("unknown Freesolo replay price")
        # Routing order: cheapest first by price (input + output per million tokens).
        self.order = sorted(self.models, key=lambda model: sum(self.prices[model]))
        self.counts: dict[str, int] = {}

    def _check(self) -> None:
        if self.stopped():
            raise RoundStopped("runner stopping")

    # dataset ---------------------------------------------------------------------------------

    def prepare(self) -> tuple[list, list]:
        path = self.folder / "split.json"
        if path.is_file():
            saved = json.loads(path.read_text())
            # Never resume a pre-filter split with unsupported examples or reuse its labels.
            if any(
                not supports_text_routing(row["request"])
                for group in ("train", "eval")
                for row in saved[group]
            ):
                raise RoundAborted("saved split contains non-text requests; start a new round")
        else:
            total, rows = round_dataset.parse_dataset(
                self.io.fetch_dataset(self.spec.dataset_url), self.spec.current["model"]
            )
            # Missing accounting on a logged stream is not a free baseline and cannot
            # serve as a zero-cost reservation for a potentially expensive replay.
            rows = [row for row in rows if row.prompt_tokens and row.completion_tokens]
            try:
                train, held_out = round_dataset.split(rows, seed=self.spec.round_id)
            except round_dataset.DatasetError as exc:
                raise RoundAborted(str(exc)) from None
            train = self._fit_replay_budget(train, held_out)
            saved = {
                "n_requests": total,
                "train": [row.to_dict() for row in train],
                "eval": [row.to_dict() for row in held_out],
            }
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(saved))
            os.replace(tmp, path)
        train = [round_dataset.LoggedRequest.from_dict(row) for row in saved["train"]]
        held_out = [round_dataset.LoggedRequest.from_dict(row) for row in saved["eval"]]
        self.counts = {
            "n_requests": saved["n_requests"],
            "n_train": len(train),
            "n_eval": len(held_out),
        }
        return train, held_out

    def _row_replay_usd(self, row) -> float:
        return sum(
            round_dataset.usd(row.prompt_tokens, row.completion_tokens, prices)
            for prices in self.fleet_rates.values()
        )

    def _fit_replay_budget(self, train: list, held_out: list) -> list:
        """The train rows that fit the replay plan after every eval row is replayed."""
        budget = REPLAY_BUDGET_USD * REPLAY_PLAN_SHARE
        planned = sum(self._row_replay_usd(row) for row in held_out)
        kept: list = []
        for row in train:
            cost = self._row_replay_usd(row)
            if planned + cost > budget + 1e-9:
                if len(kept) < round_dataset.MIN_TRAIN:
                    raise RoundAborted(
                        "minimum training and eval split exceeds replay cost cap plan"
                    )
                break
            planned += cost
            kept.append(row)
        if len(kept) < len(train):
            logger.info(
                "routing_round_trimmed round=%s train=%d->%d planned_usd=%.2f",
                self.spec.round_id,
                len(train),
                len(kept),
                planned,
            )
        return kept

    # fan-out ---------------------------------------------------------------------------------

    def _fan_out(self, phase: str, items: list, journal: _Journal, work: Callable) -> None:
        """Run ``work(item) -> record`` for items without a record; abort past the failure rate."""
        total = len(items)
        allowed = MAX_FAILURE_RATE * total
        pending = [item for item in items if item[0] not in journal.records]
        abort = threading.Event()
        problem: list[BaseException] = []

        def run(item) -> None:
            if abort.is_set():
                return
            try:
                self._check()
                record = work(item)
            except (RoundAborted, RoundStopped) as exc:
                problem.append(exc)
                abort.set()
                return
            except Exception as exc:
                logger.warning(
                    "routing_%s_failed round=%s error=%s", phase, self.spec.round_id, exc
                )
                record = {"key": item[0], "error": f"{type(exc).__name__}: {exc}"[:500]}
            self._check()  # never append a late response after losing ownership
            journal.add(record)
            if journal.failures() > allowed:
                abort.set()

        if journal.failures() <= allowed and pending:
            workers = min(_concurrency(), len(pending))
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix=f"routing-{phase}"
            ) as pool:
                list(pool.map(run, pending))
        if problem:
            raise problem[0]
        failures = journal.failures()
        if failures > allowed:
            raise RoundAborted(
                f"{phase} failure rate above {MAX_FAILURE_RATE:.0%}: {failures} of {total} failed"
            )

    # replay ----------------------------------------------------------------------------------

    def replay(self, rows: list) -> _Journal:
        journal = _Journal(self.folder / "replay.jsonl")
        # The round's execution lock serializes owners. A handoff discards late answers,
        # not their cost. This total includes outstanding reservations and all journaled
        # responses. Never count less than the journal, including pre-budget rounds.
        budget_path = self.folder / "replay_budget.json"
        spent = sum(
            record.get("fleet_usd", record.get("usd", 0.0))
            for record in journal.records.values()
            if record.get("model") in self.fleet_rates
        )
        if budget_path.exists():
            spent = max(spent, json.loads(budget_path.read_text())["fleet_usd"])
        lock = threading.Lock()
        items = [(_key(row.id, model), row, model) for row in rows for model in self.models]

        def check_budget(total: float) -> None:
            if total > REPLAY_BUDGET_USD + 1e-9:
                raise RoundAborted(
                    f"replay cost cap exceeded (${REPLAY_BUDGET_USD:g} on freesolo models)"
                )

        def book(delta: float) -> None:
            nonlocal spent
            if not delta:
                return
            spent += delta
            try:
                secure_json_write(budget_path, {"fleet_usd": spent})
            except OSError as exc:
                # Accounting failures must not be tolerated as individual replay failures.
                raise RoundAborted("could not persist replay budget") from exc

        def work(item) -> dict:
            key, row, model = item
            ref = self.refs[model]
            rates = self.fleet_rates.get(model)
            estimate = (
                round_dataset.usd(row.prompt_tokens, row.completion_tokens, rates) if rates else 0.0
            )
            with lock:
                self._check()  # ownership can change while waiting for a budget write
                check_budget(spent + estimate)
                book(estimate)  # keep this reservation if interrupted before usage arrives
            response = self.io.chat(self.spec.org_id, ref, {**row.request, "model": model})
            prompt, completion = round_dataset.usage_tokens(response)
            fleet_cost = 0.0
            if rates:
                if not prompt or not completion:
                    raise RoundAborted("Freesolo replay did not report token usage")
                fleet_cost = round_dataset.usd(prompt, completion, rates)
                # Reconcile before _fan_out checks ownership and accepts or discards the answer.
                with lock:
                    book(fleet_cost - estimate)
            answer = round_dataset.answer_text(response)
            record = {"key": key, "model": model, "fleet_usd": fleet_cost}
            if not answer.strip() or not prompt or not completion:
                return {**record, "error": "replay returned no answer or usage"}
            cost = round_dataset.usd(prompt, completion, self.prices[model])
            return {**record, "answer": answer, "usd": cost}

        check_budget(spent)
        self._fan_out("replay", items, journal, work)
        check_budget(spent)  # the final wave can exceed its reservation
        return journal

    # judge -----------------------------------------------------------------------------------

    def judge(self, rows: list, replays: _Journal) -> _Journal:
        journal = _Journal(self.folder / "judge.jsonl")
        items = []
        for row in rows:
            for model in self.models:
                record = replays.records.get(_key(row.id, model))
                if record is not None and "error" not in record:
                    items.append((record["key"], row, record["answer"]))

        def work(item) -> dict:
            key, row, candidate = item
            content = self.io.judge(
                labels.judge_messages(
                    row.request,
                    row.answer,
                    candidate,
                    criteria=self.spec.router.get("evaluation_criteria"),
                )
            )
            return {"key": key, "acceptable": labels.parse_verdict(content)}

        self._fan_out("judge", items, journal, work)
        return journal

    def _label(self, verdicts: _Journal, row_id: str, model: str) -> bool | None:
        record = verdicts.records.get(_key(row_id, model))
        if record is None or "error" in record:
            return None
        return bool(record["acceptable"])

    # scorer ----------------------------------------------------------------------------------

    def train_scorer(self, train: list, verdicts: _Journal) -> str:
        if self.scorer_model:
            return self.scorer_model
        records = [
            {
                "input": scorer_user_prompt(model, self.spec.current["model"], row.request),
                "output": "Y" if label else "N",
            }
            for row in train
            for model in self.models
            if (label := self._label(verdicts, row.id, model)) is not None
        ]
        if not records:
            raise RoundAborted("no judged training examples")
        self._check()
        if not self.scorer_run_id:
            # The run id is recorded before the run is submitted, so a round resumed after a
            # crash mid-submission finds its run instead of training (and billing) a second one.
            self.scorer_run_id = self.io.new_scorer_run_id()
            self.update(scorer_run_id=self.scorer_run_id)
        self.io.submit_scorer(
            self.spec.round_id,
            self.spec.org_id,
            self.spec.project_id,
            records,
            self.scorer_run_id,
            stopped=self.stopped,
        )
        self.scorer_model = self.io.wait_scorer(
            self.scorer_run_id, self.spec.org_id, self.spec.project_id, self.stopped
        )
        self.update(scorer_model=self.scorer_model)
        return self.scorer_model

    def score(self, held_out: list, replays: _Journal, scorer_model: str) -> _Journal:
        journal = _Journal(self.folder / "scores.jsonl")
        current = self.spec.current["model"]
        items = [
            (_key(row.id, model), row, model)
            for row in held_out
            for model in self.models
            if "error" not in replays.records.get(_key(row.id, model), {"error": "missing"})
        ]

        def work(item) -> dict:
            key, row, model = item
            response = self.io.score(
                self.spec.org_id,
                self.spec.project_id,
                scorer_model,
                scorer_messages(model, current, row.request),
            )
            return {"key": key, "p": labels.yes_probability(response)}

        self._fan_out("score", items, journal, work)
        return journal

    # metrics ---------------------------------------------------------------------------------

    def metrics(self, rows: list, held_out: list, replays, verdicts, scores) -> dict:
        current = self.spec.current
        current_prices = self.prices[current["model"]]
        eval_rows = []
        for row in held_out:
            outcomes = {}
            for model in self.order:
                key = _key(row.id, model)
                score = scores.records.get(key)
                if score is None or "error" in score:
                    # Serving falls back to current at the first scorer error. A more expensive
                    # candidate cannot win after that failure, even if it has a valid score.
                    break
                outcomes[model] = CandidateOutcome(
                    acceptable=bool(self._label(verdicts, row.id, model)),
                    usd=replays.records[key]["usd"],
                    p=float(score["p"]),
                )
            current_usd = round_dataset.usd(
                row.prompt_tokens, row.completion_tokens, current_prices
            )
            eval_rows.append(EvalRow(current_usd=current_usd, candidates=outcomes))
        acceptance = {}
        for model in self.models:
            labelled = [self._label(verdicts, row.id, model) for row in rows]
            judged = [label for label in labelled if label is not None]
            acceptance[model] = (sum(judged), len(judged))
        return compute_metrics(
            eval_rows,
            current=current["model"],
            candidates=self.order,
            acceptance=acceptance,
            judge=self.io.judge_model,
        )

    def run(self) -> dict:
        """Every phase in order; returns the ``metrics`` JSON."""
        train, held_out = self.prepare()
        rows = [*train, *held_out]
        self.update(phase="replay", **self.counts)
        replays = self.replay(rows)
        self.update(phase="judge")
        verdicts = self.judge(rows, replays)
        # A total failure of the newest 20% can pass the global thresholds. Never treat
        # missing judge labels as negative examples or failed replays as perfect fallbacks.
        complete = [
            row
            for row in held_out
            if all(self._label(verdicts, row.id, model) is not None for model in self.models)
        ]
        if len(held_out) - len(complete) > MAX_FAILURE_RATE * len(held_out):
            raise RoundAborted("eval failure rate above 20%: incomplete replays or verdicts")
        held_out = complete
        self.counts["n_eval"] = len(held_out)
        self.update(phase="train", n_eval=len(held_out))
        scorer_model = self.train_scorer(train, verdicts)
        self.update(phase="score")
        scores = self.score(held_out, replays, scorer_model)
        for model in self.models:
            failures = sum("error" in scores.records[_key(row.id, model)] for row in held_out)
            if failures > MAX_FAILURE_RATE * len(held_out):
                raise RoundAborted(f"score failure rate above 20% for {model}")
        self.update(phase="metrics")
        return self.metrics(rows, held_out, replays, verdicts, scores)
