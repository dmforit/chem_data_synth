"""Batch lookups and optional local systematic naming for generated candidates."""

import gzip
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from threading import Lock, local
from time import monotonic, sleep

import requests


PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/"
CHEMBL = ("https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/"
          "chembl_37_chemreps.txt.gz")
KEY = re.compile(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")
PREFIX = re.compile(r"[A-Z]{14}")


class DeadlineReached(Exception):
    """The generation deadline has been reached."""


def remaining(deadline):
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise DeadlineReached
    return seconds


class Catalog:
    def __init__(self, path, deadline):
        self.deadline = deadline
        self.lock = Lock()
        self.thread = local()
        self.next_request = 0.0
        self.pool = ThreadPoolExecutor(max_workers=3)
        with gzip.open(path, "rb") as stream:
            if stream.readline().strip().split(b"\t")[-1] != b"standard_inchi_key":
                raise ValueError("ChEMBL 37 index header does not match")
            self.chembl = set()
            for number, line in enumerate(stream):
                if number % 100_000 == 0:
                    remaining(deadline)
                key = line.rstrip().rsplit(b"\t", 1)[-1]
                if len(key) == 27 and key[14:15] == b"-":
                    self.chembl.add(key[:14])
        if len(self.chembl) < 2_000_000 or b"LFQSCWFLJHTTHZ" not in self.chembl:
            raise ValueError("ChEMBL 37 index is incomplete")

    def _lookup(self, keys):
        if not hasattr(self.thread, "session"):
            self.thread.session = requests.Session()
        suffix = ",".join(sorted(keys)) + "/property/InChIKey/JSON"
        for attempt in range(7):
            with self.lock:
                delay = max(0.0, self.next_request - monotonic())
                if delay >= remaining(self.deadline):
                    raise DeadlineReached
                sleep(delay)
                self.next_request = monotonic() + 0.34
            timeout = min(25.0, remaining(self.deadline))
            try:
                result = self.thread.session.get(PUBCHEM + suffix, timeout=(min(5.0, timeout), timeout))
            except (requests.ConnectionError, requests.Timeout):
                result = None
            if result is not None:
                if result.status_code not in {429, 500, 502, 503, 504}:
                    payload = result.json()
                    if result.status_code == 404:
                        fault = payload.get("Fault", {})
                        if fault.get("Code") == "PUGREST.NotFound" and fault.get("Message") == "No CID found":
                            return set()
                    result.raise_for_status()
                    matches = {row["InChIKey"][:14] for row in payload["PropertyTable"]["Properties"]}
                    if not matches or not matches <= keys:
                        raise ValueError("PubChem returned keys outside the requested batch")
                    return matches
            delay = min(25, 2 ** (attempt + 1))
            if delay >= remaining(self.deadline):
                raise DeadlineReached
            sleep(delay)
        raise RuntimeError("PubChem lookup remained unavailable after retries")

    def matches(self, keys):
        ordered = sorted(set(keys))
        if any(not PREFIX.fullmatch(key) for key in ordered):
            raise ValueError("Invalid PubChem connectivity prefix")
        chunks = [set(ordered[index:index + 120]) for index in range(0, len(ordered), 120)]
        return set().union(*self.pool.map(self._lookup, chunks))

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


class Namer:
    def __init__(self, java=None):
        self.java = str(java) if java else shutil.which("java")
        package = find_spec("py2opsin")
        directory = Path(package.origin).parent if package else None
        jars = sorted(directory.glob("opsin-cli-*-jar-with-dependencies.jar")) if directory else []
        self.jar = jars[-1] if jars else None

    def enrich(self, records, deadline):
        for row in records:
            row.update(iupac_name="", iupac_status="not_run")
        if not records or not self.java or not self.jar or remaining(deadline) < 15 + 0.075 * len(records):
            return
        from nispo import smiles_to_iupac_batch

        proposed = smiles_to_iupac_batch(
            [row["smiles"] for row in records], mode="fast", timeout_seconds=0.075,
        )
        selected = [(row, name) for row, name in zip(records, proposed)
                    if name and "\n" not in name and "\r" not in name]
        for row in records:
            row["iupac_status"] = "unsupported"
        if not selected or remaining(deadline) < 10:
            for row, _ in selected:
                row["iupac_status"] = "not_run"
            return
        result = subprocess.run(
            [self.java, "-Dfile.encoding=UTF-8", "-jar", str(self.jar), "-ostdinchikey", "-t", "4"],
            input="".join(name + "\n" for _, name in selected),
            capture_output=True, encoding="utf-8", errors="replace", timeout=min(45, remaining(deadline)),
        )
        returned = result.stdout.splitlines()
        if result.returncode or len(returned) != len(selected):
            for row, _ in selected:
                row["iupac_status"] = "validation_failed"
            return
        for (row, name), key in zip(selected, returned):
            key = key.strip()
            if KEY.fullmatch(key) and key == row["inchi_key"]:
                row.update(iupac_name=name, iupac_status="opsin_verified")
            else:
                row["iupac_status"] = "roundtrip_mismatch"
