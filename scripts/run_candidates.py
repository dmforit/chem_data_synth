"""Generate fixed, balanced shards without spending tokens on any paid API."""

import argparse
import csv
import gzip
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from rdkit import Chem, DataStructs, rdBase

from candidate_chemistry import (
    FAR_PAIR_LIMIT, FP, GROUPS, NEAR_LIMIT, PANEL_LIMIT, FingerprintIndex, far_candidates,
    identity, near_candidates, properties, read_references, seeded, valid_candidate,
)
from candidate_validation import Catalog, DeadlineReached, Namer, remaining


ROOT = Path(__file__).resolve().parents[1]
SEED = 260112
STRATA = ("near", "far")
SHARD_PAIRS = 1_000
FIELDS = (
    "group", "stratum", "subfamily", "smiles", "inchi_key", "inchi_connectivity",
    "iupac_name", "iupac_status", "formula", "mol_weight", "clogp_rdkit", "tpsa_a2",
    "heavy_atoms", "hbd", "hba", "rotatable_bonds", "formal_charge",
    "parent_connectivity", "edit", "tanimoto_to_parent",
    "closest_panel_connectivity", "max_tanimoto_to_panel", "max_tanimoto_to_previous_far",
    "pubchem_match", "chembl37_match",
)


def atomic_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def shard_rows(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def write_panel(output, panels):
    path = output / "reference_panel.csv"
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group", "inchi_connectivity", "smiles"))
        for group, panel in panels.items():
            writer.writerows((group, key, smiles) for key, smiles, *_ in panel)
    if path.exists() and path.read_bytes() != pending.read_bytes():
        pending.unlink()
        raise ValueError("Reference panel changed since the previous run")
    pending.replace(path)


class GroupRun:
    def __init__(self, group, refs, panel, target, output):
        self.group = group
        self.target = target
        self.path = output / group
        self.path.mkdir(exist_ok=True)
        self.index = FingerprintIndex(target)
        self.panel = FingerprintIndex(len(panel))
        self.panel_keys = [row[0] for row in panel]
        self.panel_fps = [row[4] for row in panel]
        for fp in self.panel_fps:
            self.panel.add(fp)
        self.streams = {
            "near": near_candidates(group, refs, seeded(SEED, group, "near")),
            "far": far_candidates(group, seeded(SEED, group, "far")),
        }
        self.buffers = {stratum: [] for stratum in STRATA}
        self.examined = {stratum: set() for stratum in STRATA}
        self.exhausted = set()
        self.counters = {stratum: Counter() for stratum in STRATA}
        self.shards = len(list(self.path.glob("part-*.csv.gz")))
        self.saved = 0

    def restore(self, used):
        for path in sorted(self.path.glob("part-*.csv.gz")):
            counts = Counter()
            for row in shard_rows(path):
                counts[row["stratum"]] += 1
                keys = {row["inchi_key"][:14], row["inchi_connectivity"]}
                if keys & used:
                    raise ValueError(f"Duplicate structure already stored in {path}")
                used.update(keys)
                if row["stratum"] == "far":
                    self.index.add(FP.GetFingerprint(Chem.MolFromSmiles(row["smiles"])))
            if counts["near"] != counts["far"]:
                raise ValueError(f"Unbalanced data already stored in {path}")
            self.saved += counts["far"]
        if self.saved > self.target:
            raise ValueError(f"{self.group} already exceeds its requested count")

    def packet(self, stratum, packet_size, used, catalog, deadline):
        collected = []
        iterator = self.streams[stratum]
        while len(collected) < packet_size:
            remaining(deadline)
            candidate = next(iterator, None)
            if candidate is None:
                self.exhausted.add(stratum)
                break
            mol, family, parent, parent_fp, edit = candidate
            stats = self.counters[stratum]
            stats["examined"] += 1
            if not valid_candidate(self.group, mol):
                stats["invalid_or_outside_group"] += 1
                continue
            fp = FP.GetFingerprint(mol)
            parent_score = DataStructs.TanimotoSimilarity(fp, parent_fp) if parent_fp else None
            if stratum == "near" and (parent_score is None or parent_score < NEAR_LIMIT):
                stats["similarity_rejected"] += 1
                continue
            if stratum == "far" and self.panel.maximum(fp, PANEL_LIMIT)[1] >= 0:
                stats["reference_similarity_rejected"] += 1
                continue
            try:
                inchi_key, connectivity = identity(mol)
            except ValueError:
                stats["invalid_or_outside_group"] += 1
                continue
            keys = {inchi_key[:14], connectivity}
            if keys & used or keys & self.examined[stratum]:
                stats["duplicate"] += 1
                continue
            self.examined[stratum].update(keys)
            if any(key.encode("ascii") in catalog.chembl for key in keys):
                stats["chembl_hit"] += 1
                continue
            collected.append((mol, fp, keys, inchi_key, connectivity, family, parent, parent_score, edit))
        return collected

    def fill(self, stratum, count, used, catalog, deadline):
        records = self.buffers[stratum]
        while len(records) < count and stratum not in self.exhausted:
            packet = self.packet(stratum, min(600, count - len(records)), used, catalog, deadline)
            known = catalog.matches(set().union(*(item[2] for item in packet)))
            for mol, fp, keys, inchi, connectivity, family, parent, parent_score, edit in packet:
                remaining(deadline)
                stats = self.counters[stratum]
                if keys & known:
                    stats["pubchem_hit"] += 1
                    continue
                prior = None
                if stratum == "far":
                    prior, hit = self.index.maximum(fp, FAR_PAIR_LIMIT)
                    if hit >= 0:
                        stats["far_pair_rejected"] += 1
                        continue
                    self.index.add(fp)
                scores = DataStructs.BulkTanimotoSimilarity(fp, self.panel_fps)
                closest = max(range(len(scores)), key=scores.__getitem__)
                records.append({
                    "group": self.group, "stratum": stratum, "subfamily": family,
                    "smiles": Chem.MolToSmiles(mol, isomericSmiles=True), "inchi_key": inchi,
                    "inchi_connectivity": connectivity, "parent_connectivity": parent, "edit": edit,
                    "tanimoto_to_parent": f"{parent_score:.8f}" if parent_score is not None else "",
                    "closest_panel_connectivity": self.panel_keys[closest],
                    "max_tanimoto_to_panel": f"{scores[closest]:.8f}",
                    "max_tanimoto_to_previous_far": f"{prior:.8f}" if prior is not None else "",
                    "pubchem_match": 0, "chembl37_match": 0, **properties(mol),
                })
                used.update(keys)

    def flush(self, namer, deadline):
        pairs = min(len(self.buffers["near"]), len(self.buffers["far"]))
        if not pairs:
            return
        output = [row for pair in zip(*(self.buffers[key][:pairs] for key in STRATA)) for row in pair]
        try:
            namer.enrich(output, deadline)
        except (DeadlineReached, subprocess.TimeoutExpired, OSError, ImportError, RuntimeError, ValueError) as error:
            print(f"{self.group}: naming unavailable for this shard ({type(error).__name__})", flush=True)
            for row in output:
                row.setdefault("iupac_name", "")
                row["iupac_status"] = "not_run"
        path = self.path / f"part-{self.shards + 1:04d}.csv.gz"
        pending = path.with_suffix(".tmp")
        if path.exists():
            raise FileExistsError(path)
        with gzip.open(pending, "wt", encoding="utf-8", newline="", compresslevel=4) as stream:
            writer = csv.DictWriter(stream, FIELDS)
            writer.writeheader()
            writer.writerows(output)
        pending.replace(path)
        for stratum in STRATA:
            del self.buffers[stratum][:pairs]
        self.shards += 1
        self.saved += pairs
        verified = sum(row["iupac_status"] == "opsin_verified" for row in output)
        print(f"{self.group}: {2*self.saved:,}/{2*self.target:,}, names {verified:,}/{2*pairs:,}, {path.name}",
              flush=True)


def run(args):
    deadline = monotonic() + (args.stop_epoch - datetime.now(timezone.utc).timestamp())
    refs, used, panels = read_references(ROOT)
    args.out.mkdir(parents=True, exist_ok=True)
    write_panel(args.out, panels)
    states = [GroupRun(group, refs[group], panels[group], args.target, args.out) for group in GROUPS]
    for state in states:
        state.restore(used)
    catalog = Catalog(args.chembl, deadline)
    namer = Namer(args.java)
    status = "target_reached"
    try:
        if catalog.matches({"LFQSCWFLJHTTHZ", "JGSARLDLIJGVTE"}) != {"LFQSCWFLJHTTHZ", "JGSARLDLIJGVTE"}:
            raise ValueError("PubChem positive controls failed")
        print(f"RDKit {rdBase.rdkitVersion}, ChEMBL {len(catalog.chembl):,} prefixes", flush=True)
        while any(state.saved < args.target and not state.exhausted for state in states):
            for state in states:
                if state.saved >= args.target or state.exhausted:
                    continue
                count = min(args.pairs_per_shard, args.target - state.saved)
                for stratum in STRATA:
                    state.fill(stratum, count, used, catalog, deadline)
                state.flush(namer, deadline)
        if any(state.saved < args.target for state in states):
            status = "design_space_exhausted"
    except DeadlineReached:
        status = "generation_deadline_reached"
    except Exception:
        status = "generation_error"
        raise
    finally:
        catalog.close()
        for state in states:
            state.flush(namer, deadline)
        atomic_json(args.status, {
            "status": status, "openai_api_spend_usd": 0,
            "groups": {
                state.group: {
                    "near": state.saved, "far": state.saved,
                    "counters_this_execution": state.counters,
                } for state in states
            },
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "candidates_300k")
    parser.add_argument("--status", required=True, type=Path)
    parser.add_argument("--chembl", required=True, type=Path)
    parser.add_argument("--java", type=Path)
    parser.add_argument("--target", type=int, default=50_000, help="structures per group and stratum")
    parser.add_argument("--pairs-per-shard", type=int, default=SHARD_PAIRS)
    parser.add_argument("--stop-epoch", required=True, type=float)
    args = parser.parse_args()
    if not 1 <= args.target <= 50_000 or not 1 <= args.pairs_per_shard <= 5_000:
        parser.error("target must be 1..50000 and pairs per shard 1..5000")
    run(args)


if __name__ == "__main__":
    main()
