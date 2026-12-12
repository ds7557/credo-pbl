from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .analysis import PanelScores, evaluate, fold_summary, pool
from .chronology import (
    RoundEntry,
    TemporalPair,
    empirical_delay,
    rolling_coverage,
    round_history,
    temporal_change,
)
from .contrasts import paired_tables, site_concordance
from .fit import Prediction, Schedule, Trainer, Workers, set_seed, settings, workers
from .followup import Phenotype, phenotype_table
from .hazards import VARIANTS, Trajectory
from .ledger import SITES, Cycle, Outcome, lines, read_cycles, screening, study_indices
from .partition import Replay, check_archive, eligible, folds, historical_replay
from .provenance import plan
from .quality import Reading, agreement, film_audit, history_quality, reconcile
from .records import ImageSpec, Reader, RecordBook
from .rounds import Delayed
from .statistics import binary, probability
from .tower import local_tower
from .windows import Decision, Encounter, decisions, prospective


def encode(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("unsupported summary value")


def write(path: Path, result: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = json.dumps(result, indent=2, allow_nan=False, default=encode)
    path.write_text(document + "\n", encoding="utf8")


def fresh(
    rows: Sequence[Cycle],
    run: Schedule,
    team: Workers,
    films: Path,
    weights: Path | None,
) -> Trainer:
    set_seed(run.seed)
    book = RecordBook.fit(rows)
    spec = None
    tower = None
    if run.design.image:
        if weights is None:
            raise ValueError("local visual configuration required")
        spec = ImageSpec.local(weights)
        if run.variant != "cnn":
            tower = local_tower(weights)
            if getattr(tower.config, "image_size") != spec.side:
                raise ValueError("inconsistent film geometry")
    net = Trajectory(len(book.names()), run.design, tower)
    reader = Reader(book, films, spec, team.device)
    return Trainer(net, reader, run, team)


def prepare(rows: list[Cycle], run: Schedule, path: Path | None) -> Replay | None:
    if not run.capacity:
        return None
    if path is None:
        raise ValueError("protected development archive required")
    source = read_cycles(path)
    check_archive(source, rows)
    return Replay.protect(eligible(source, run.design.binary), run.capacity, run.seed)


def run_fold(
    index: int,
    run: Schedule,
    team: Workers,
    fit: list[Cycle],
    archive: Replay | None,
    args: argparse.Namespace,
) -> tuple[Trainer, dict[str, int]]:
    if args.fold_replay:
        current, archive = historical_replay(
            fit, run.capacity, run.seed, run.design.binary
        )
    else:
        current = eligible(fit, run.design.binary)
    if not current:
        raise ValueError("no eligible current cycles")
    trainer = fresh(current, run, team, args.films, args.weights)
    path = args.output / run.variant / f"round_{index}.pt"
    if path.exists():
        if not args.resume:
            raise FileExistsError("choose a new study directory or resume")
        trainer.resume(path)
    trainer.train(current, archive, path)
    return trainer, (
        {site: len(items) for site, items in archive.strata.items()} if archive else {}
    )


def experiment(args: argparse.Namespace, run: Schedule) -> PanelScores | None:
    rows = read_cycles(args.input)
    archive = None if args.fold_replay else prepare(rows, run, args.archive)
    data = [c for c in rows if c.window == "retrospective" and not c.exclusion()]
    dev = [c for c in data if c.site in SITES]
    site_d = [c for c in data if c.site == "D"]
    parts: list[PanelScores] = []
    raw: list[Prediction] = []
    audits = []
    buffers = []

    def evaluation_rows(group: list[Cycle]) -> list[Cycle]:
        if args.unit == "cycle":
            return group
        selected = study_indices(group)
        if len(selected) != len({r.implant for r in group}):
            raise ValueError("designated assessment cycle is excluded")
        return selected

    with workers() as team:
        if args.external:
            if not site_d:
                raise ValueError("missing external set")
            trainer, counts = run_fold(0, run, team, dev, archive, args)
            buffers.append(counts)
            if not team.rank:
                raw = trainer.validation(evaluation_rows(site_d))
                parts.append(PanelScores.from_predictions(raw, {}))
            label = "external"
        else:
            for index, fold in enumerate(folds(dev, run.seed), 1):
                trainer, counts = run_fold(index, run, team, fold.fit, archive, args)
                buffers.append(counts)
                if not team.rank:
                    held = trainer.validation(evaluation_rows(fold.held))
                    calibration = trainer.validation(evaluation_rows(fold.calibration))
                    scores, report = fold_summary(held, calibration, run.variant)
                    raw.extend(held)
                    parts.append(scores)
                    audits.append(report)
                del trainer
            label = "development"
        if team.rank == 0:
            result = evaluate(parts, raw, run.seed)
            combined = pool(parts)
            result.update(
                settings=asdict(run),
                evaluation_unit=args.unit,
                replay_implants_by_site=buffers,
                replay_source=(
                    "fold_history"
                    if args.fold_replay
                    else ("archive" if archive else "disabled")
                ),
                folds=audits,
                concordance=site_concordance(combined),
            )
            write(args.output / run.variant / (label + ".json"), result)

            return combined
    return None


def suite(args: argparse.Namespace) -> None:
    run = settings(args.config, args.set)
    if not args.refits:
        experiment(args, run)
        return
    if args.external:
        raise ValueError("no external variant selection")
    if (
        run.variant != "full"
        or "full" in args.refits
        or len(set(args.refits)) != len(args.refits)
    ):
        raise ValueError("start from full and list each additional variant once")
    reference = experiment(args, run)
    paired = {}
    for name in args.refits:
        other = experiment(args, replace(run, variant=name))
        if reference is not None and other is not None:
            if (
                reference.patients != other.patients
                or reference.sites != other.sites
                or not np.array_equal(reference.truth, other.truth)
            ):
                raise ValueError("inconsistent validation order")
            paired[name] = other.score
    if reference is not None:
        write(
            args.output / "contrasts.json", paired_tables(reference, paired, run.seed)
        )


def compare(rows: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    keys = set(rows[0]["scores"])
    if any(set(row["scores"]) != keys for row in rows):
        raise ValueError("unpaired refits")
    if "full" not in keys or any(r["site"] not in SITES for r in rows):
        raise ValueError("paired development records required")
    items = {key: probability([r["scores"][key] for r in rows]) for key in keys}
    truth = binary([r["event"] for r in rows])
    scores = PanelScores(
        truth,
        items.pop("full"),
        [r["patient"] for r in rows],
        [r["site"] for r in rows],
    )
    output = paired_tables(scores, items, seed)
    if "recall" in items and "groups" in rows[0]:
        names = (
            "periodontitis",
            "smoking",
            "narrow",
            "splinted",
            "infrequent",
            "tapered",
        )
        masks = {key: binary([r["groups"][key] for r in rows]) for key in names}
        output["subgroups"] = scores.strata(items["recall"], masks, seed)
    return output


def audit(args: argparse.Namespace) -> None:
    run = settings(args.config, args.set)
    seed = run.seed
    result: dict[str, Any]
    if args.mode == "cohort":
        result = reconcile(read_cycles(args.input))
    elif args.mode == "screen":
        rows = read_cycles(args.input)
        result = {
            key: screening([r for r in rows if r.window == key])
            for key in sorted({r.window for r in rows})
        }
    elif args.mode == "folds":
        result = dict(partitions=plan(read_cycles(args.input), seed, run.design.binary))
    elif args.mode == "quality":
        rows = read_cycles(args.input)
        result = dict(cohorts=history_quality(rows), films=film_audit(rows, args.films))
    elif args.mode == "readings":
        result = agreement([Reading(**r) for r in lines(args.input)])
    elif args.mode == "rounds":
        result = dict(
            rounds=round_history(
                [RoundEntry(**r) for r in lines(args.input)], seed, run.variant
            )
        )
    elif args.mode == "drift":
        result = temporal_change([TemporalPair(**r) for r in lines(args.input)], seed)
    elif args.mode == "delay":
        records = [Delayed(**r) for r in lines(args.input)]
        result = dict(
            fits=empirical_delay(records, args.lag, args.through),
            coverage=rolling_coverage(records, args.through, lag=args.lag),
        )
    elif args.mode == "decisions":
        result = decisions([Decision(**row) for row in lines(args.input)], seed)
    elif args.mode == "windows":
        result = prospective([Encounter(**row) for row in lines(args.input)], seed)
    elif args.mode == "phenotype":
        cases = []
        for row in lines(args.input):
            outcome = Outcome.parse(row.pop("outcome"))
            cases.append(Phenotype(outcome=outcome, **row))
        result = phenotype_table(cases)
    else:
        result = compare(list(lines(args.input)), seed)
    write(args.output, result)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="credo.study")
    cli.add_argument(
        "mode",
        choices=(
            "fit",
            "screen",
            "cohort",
            "decisions",
            "windows",
            "phenotype",
            "compare",
            "folds",
            "quality",
            "readings",
            "rounds",
            "drift",
            "delay",
        ),
    )
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--config", type=Path, default=Path("schedule.yaml"))
    cli.add_argument("--films", type=Path, default=Path("films"))
    cli.add_argument("--weights", type=Path)
    replay = cli.add_mutually_exclusive_group()
    replay.add_argument("--archive", type=Path)
    replay.add_argument("--fold-replay", action="store_true")
    cli.add_argument("--lag", type=int, default=4)
    cli.add_argument("--through", type=int, default=8)
    cli.add_argument("--refits", nargs="+", choices=VARIANTS)
    cli.add_argument("--unit", choices=("implant", "cycle"), default="implant")
    cli.add_argument("--external", action="store_true")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument(
        "--set",
        action="append",
        default=[],
        help="OmegaConf override. Variants include " + ", ".join(VARIANTS),
    )
    return cli


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parser().parse_args()
    if args.mode == "fit":
        suite(args)
    else:
        audit(args)


if __name__ == "__main__":
    main()
