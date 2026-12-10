"""Reproducible, structure-only candidate generation for three chemical groups."""

from csv import DictReader
from random import Random

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize


GROUPS = ("penicillins", "spice_actives", "industrial_foamers")
NEAR_LIMIT = 0.70
PANEL_LIMIT = 60
FAR_PAIR_LIMIT = 80
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
NORMALIZE = rdMolStandardize.TautomerEnumerator()
UNCHARGE = rdMolStandardize.Uncharger()
PENAM = "CC1([C@@H](N2[C@H](S1)[C@@H](C2=O)NC(=O){})C(=O)O)C"
GROUP_PATTERNS = {
    "penicillins": [Chem.MolFromSmarts(PENAM.format("[#6]"))],
    "spice_actives": [
        Chem.MolFromSmarts(text) for text in
        ("COc1cc([#6][#6])ccc1O", "[CH1](=O)[CH]=[CH]c1ccccc1", "c1cc2OCOc2cc1C=CC=CC(=O)N")
    ],
    "industrial_foamers": [
        Chem.MolFromSmarts(text) for text in
        ("[CX3](=O)[O-]", "S(=O)(=O)[O-]", "OCCOCCO", "O[CH2][CH]([OH])[CH2][OH]")
    ],
}
TAIL = Chem.MolFromSmarts("-".join(["[CX4;!R]"] * 6))
ALLOWED = {6, 7, 8, 9, 15, 16, 17, 35}
BRANCHES = (
    "C", "CC", "CCC", "C(C)C", "C(C)(C)C", "CO", "CCO", "CCCO", "OC", "OCC", "OCCC",
    "N", "NC", "N(C)C", "CN", "CNC", "C#N", "CC#N", "C#C", "C(=O)N", "C(=O)OC",
    "C(=O)O", "SC", "CSC", "S(=O)(=O)C", "F", "Cl", "Br", "C1CC1", "C1CCC1",
    "C1CCOCC1", "C1COC1", "OC1CC1", "CC(=O)N", "COC", "CCOC", "N(C)C(=O)C",
)
SIDE = tuple(smiles.replace("1", "8") for smiles in BRANCHES)
ALKYL = ("C", "CC", "CCC", "C(C)C", "CC(C)C", "C(C)CC", "C(C)(C)C", "CCCC")
AROMATIC = (
    "c3c({a})cc({b})c({c})c3", "c3cc({a})c({b})cc3{c}", "c3c({a})c({b})cc({c})c3",
    "c3cc({a})c({b})cc3", "c3c({a})cccc3{b}", "c3c({a})ccc4cc({b})c({c})cc34",
)
HETERO = (
    "c3nc({a})cc({b})c3", "c3cc({a})nc({b})c3", "c3nc({a})nc({b})c3", "c3cnc({a})nc3{b}",
    "c3oc({a})cc3{b}", "c3sc({a})cc3{b}", "c3nc({a})c({b})[nH]3", "c3noc({a})c3{b}",
    "c3c({a})c4cc({b})c({c})cc4[nH]3", "c3c({a})c4cc({b})cc({c})c4o3",
)
ALICYCLIC = (
    "C3CC({a})CC({b})C3{c}", "C3CC({a})C3{b}", "C3COC({a})C({b})C3{c}",
    "C3CC({a})OC3{b}", "C3CN(C)CC({a})C3{b}", "C3CSCC({a})C3{b}",
    "C3C({a})CC4CC({b})CC({c})C34",
)
SPACERS = (
    "C", "CC", "CCC", "CO", "CCO", "C(C)", "C(O)", "C(CO)", "C(COC)",
    "C(OC)C", "CC(=O)N", "CC(=O)O", "CC(NC(=O)C)C", "C(C#N)CO",
)
FOAM_LINKERS = (
    "", "C", "CC", "OCC", "OC(C)C", "OCCOCC", "NC(=O)CC", "C(=O)NCC",
    "C(=O)OCC", "OCC(CO)OCC", "OC(CO)CC", "CC(O)CC", "SC(C)CC", "OCCN(C)CC",
    "OC(C)C(=O)NCC", "NC(=O)C(O)CC", "OC(CO)COCC(C)C", "C(=O)N(C)CC(O)CC",
    "OCC(C)COCC(O)C", "OCC(CO)C(O)C", "OC(C)COCC(C)CC", "NC(=O)C(CO)CC",
)
FOAM_HEADS = (
    ("carboxylate", "C(=O)[O-]"), ("carboxylate", "OC(C)C(=O)[O-]"),
    ("carboxylate", "N(CCO)CC(=O)[O-]"), ("carboxylate", "NC(=O)CC(=O)[O-]"),
    ("carboxylate", "[N+](C)(CCO)CC(=O)[O-]"), ("carboxylate", "OC(CO)C(=O)[O-]"),
    ("carboxylate", "C(C(=O)[O-])CC(=O)[O-]"), ("carboxylate", "C(=O)NCCC(=O)[O-]"),
    ("sulfate_sulfonate", "OS(=O)(=O)[O-]"), ("sulfate_sulfonate", "CS(=O)(=O)[O-]"),
    ("sulfate_sulfonate", "OCCS(=O)(=O)[O-]"), ("sulfate_sulfonate", "OC(C)COS(=O)(=O)[O-]"),
    ("sulfate_sulfonate", "NC(=O)CS(=O)(=O)[O-]"), ("sulfate_sulfonate", "[N+](C)(CCO)CCS(=O)(=O)[O-]"),
    ("nonionic_polyether", "OCCOCCO"), ("nonionic_polyether", "OCCOCCOCCO"),
    ("nonionic_polyether", "OCC(C)OCCOCCO"), ("nonionic_polyether", "OCC(O)COCCOCCO"),
    ("nonionic_polyether", "OCCOC(CO)COCCOCCO"), ("nonionic_polyether", "OCC(O)CO"),
    ("nonionic_polyether", "OC(CO)COCCOCCO"), ("nonionic_polyether", "OCC(CO)OCCOCCO"),
)

RDLogger.DisableLog("rdApp.error")
RDLogger.DisableLog("rdApp.warning")


def fits_group(group, mol):
    if not any(mol.HasSubstructMatch(pattern, useChirality=True) for pattern in GROUP_PATTERNS[group]):
        return False
    return group != "industrial_foamers" or mol.HasSubstructMatch(TAIL)


def identity(mol):
    original = Chem.MolToInchiKey(mol)
    if not original:
        raise ValueError("RDKit could not compute a standard InChIKey")
    normalized = NORMALIZE.Canonicalize(UNCHARGE.uncharge(rdMolStandardize.Cleanup(mol)))
    key = Chem.MolToInchiKey(normalized).split("-")[0]
    if len(key) != 14:
        raise ValueError("RDKit could not compute a normalized connectivity key")
    return original, key


def valid_candidate(group, mol):
    if mol is None or not fits_group(group, mol):
        return False
    if mol.GetNumHeavyAtoms() > 57 or len(Chem.GetMolFrags(mol)) != 1:
        return False
    return all(
        atom.GetAtomicNum() in ALLOWED and not atom.GetNumRadicalElectrons() and not atom.GetIsotope()
        for atom in mol.GetAtoms()
    )


def read_references(root):
    references, excluded, panels = {}, set(), {}
    for group in GROUPS:
        rows = []
        seen = set()
        for suffix in ("", "_1500"):
            with (root / f"{group}{suffix}.txt").open(encoding="utf-8", newline="") as stream:
                for row in DictReader(stream, delimiter="\t"):
                    mol = Chem.MolFromSmiles(row["smiles"])
                    raw = Chem.MolToInchiKey(mol).split("-")[0]
                    key = row["inchi_connectivity"]
                    excluded.update((key, raw))
                    if key not in seen:
                        rows.append((key, row["smiles"], row.get("subfamily", "initial"), mol, FP.GetFingerprint(mol)))
                        seen.add(key)
        if len(rows) < 1500:
            raise ValueError(f"{group}: source datasets incomplete")
        references[group] = rows
        # Cover the original 30 plus a reproducible farthest-point sample of the larger library.
        chosen = list(range(30))
        fps = [row[4] for row in rows]
        max_scores = np.zeros(len(rows))
        for index in chosen:
            np.maximum(max_scores, DataStructs.BulkTanimotoSimilarity(fps[index], fps), out=max_scores)
        for _ in range(66):
            index = int(np.argmin(max_scores))
            chosen.append(index)
            np.maximum(max_scores, DataStructs.BulkTanimotoSimilarity(fps[index], fps), out=max_scores)
        panels[group] = [rows[index] for index in chosen]
    return references, excluded, panels


def attach(mol, atom_index, branch):
    combined = Chem.RWMol(Chem.CombineMols(mol, branch))
    combined.AddBond(atom_index, mol.GetNumAtoms(), Chem.BondType.SINGLE)
    result = combined.GetMol()
    failed = Chem.SanitizeMol(result, catchErrors=True)
    return result if not failed else None


def near_candidates(group, references, rng):
    fragments = [(text, Chem.MolFromSmiles(text)) for text in BRANCHES
                 if group != "industrial_foamers" or text not in {"F", "Cl", "Br"}]
    # Keep one attachment per edit, distribute edits across all parents, and preserve
    # existing stereocentres. Rotate parents before reusing them in every round.
    parents = []
    for key, _, family, mol, fp in references:
        positions = [atom.GetIdx() for atom in mol.GetAtoms()
                     if atom.GetAtomicNum() == 6 and atom.GetNumImplicitHs() > 0
                     and atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED]
        edits = [(position, fragment_id) for position in positions for fragment_id in range(len(fragments))]
        rng.shuffle(edits)
        if edits:
            parents.append((key, family, mol, fp, edits))
    rng.shuffle(parents)
    for edit_number in range(max(len(item[4]) for item in parents)):
        for key, family, mol, fp, edits in parents:
            if edit_number < len(edits):
                position, fragment_id = edits[edit_number]
                text, fragment = fragments[fragment_id]
                yield attach(mol, position, fragment), family, key, fp, f"add {text} at C#{position}"


def ring(template, rng):
    return template.format(a=rng.choice(SIDE), b=rng.choice(SIDE), c=rng.choice(SIDE))


def far_penam(rng):
    family, templates = rng.choice((
        ("aryl_acyl", AROMATIC), ("heteroaryl_acyl", HETERO), ("alicyclic_acyl", ALICYCLIC),
    ))
    side = rng.choice(SPACERS) + ring(rng.choice(templates), rng)
    return PENAM.format(side), family


def far_spice(rng):
    family = rng.randrange(3)
    if family == 0:
        tail = rng.choice((
            "CC=C({a}){b}", "CCC(=O)CC(O)C({a}){b}", "CC(O)CC(=O)C({a}){b}",
            "CCC({a})C(O)C({b}){c}", "C(C)CC(=O)C({a}){b}", "CCC(O)C({a})OC({b}){c}",
            "CCCC(=O)N({a}){b}", "CCC({a})OCC({b}){c}", "CCOC({a})C({b}){c}",
        ))
        extra = rng.choice(("", "F", "OC", "C", "CC", "Cl", "C#N", "C(=O)N"))
        return "COc1cc(" + ring(tail, rng) + ")ccc1O" if not extra else (
            "COc1c(" + extra + ")c(" + ring(tail, rng) + ")ccc1O"
        ), "vanillyl"
    if family == 1:
        return "O=C/C=C/" + ring(rng.choice(AROMATIC), rng), "cinnamaldehyde"
    amide = rng.choice((
        "N({a}){b}", "N3CCC({a})C({b})C3", "N3CC({a})C({b})C3", "N3CC({a})OCC3{b}",
        "N3CC({a})N(C)CC3{b}", "N3CC({a})CSCC3", "N3CC({a})C({b})C({c})C3",
    ))
    side = ring(amide, rng)
    outer = rng.choice(SIDE)
    return "O=C(/C=C/C=C/c1c(" + outer + ")c2OCOc2c(" + rng.choice(SIDE) + ")c1)" + side, "benzodioxole_dienamide"


def far_foamer(rng):
    length = rng.randrange(7, 17)
    positions = rng.sample(range(1, length - 1), rng.randrange(1, min(5, length - 1)))
    carbon = ["C"] * length
    for pos in positions:
        carbon[pos] += "(" + rng.choice(ALKYL) + ")"
    family, head = rng.choice(FOAM_HEADS)
    return "".join(carbon) + rng.choice(FOAM_LINKERS) + head, family


FAR_GENERATORS = dict(zip(GROUPS, (far_penam, far_spice, far_foamer)))


def far_candidates(group, rng, limit=3_000_000):
    for _ in range(limit):
        smiles, family = FAR_GENERATORS[group](rng)
        yield Chem.MolFromSmiles(smiles), family, "", None, ""


def fingerprint_words(fp):
    return np.frombuffer(DataStructs.BitVectToBinaryText(fp), dtype=np.uint64)


@intrinsic
def popcount(typing_context, value):
    signature = types.uint64(types.uint64)

    def codegen(context, builder, sig, args):
        function = builder.module.declare_intrinsic("llvm.ctpop", [ir.IntType(64)])
        return builder.call(function, args)

    return signature, codegen


@njit
def exact_maximum(query, count, rows, counts, size, limit):
    best = 0.0
    for index in range(size):
        other_count = counts[index]
        total = count + other_count
        if min(count, other_count) <= best * max(count, other_count):
            continue
        common = 0
        for num in range(query.shape[0]):
            common += popcount(query[num] & rows[index, num])
        union = total - common
        if common * 100 > union * limit:
            return -1.0, index
        score = common / union
        if score > best:
            best = score
    return best, -1


class FingerprintIndex:
    def __init__(self, capacity):
        self.rows = np.zeros((capacity, 32), dtype=np.uint64)
        self.counts = np.zeros(capacity, dtype=np.int16)
        self.size = 0

    def add(self, fp):
        self.rows[self.size] = fingerprint_words(fp)
        self.counts[self.size] = fp.GetNumOnBits()
        self.size += 1

    def maximum(self, fp, limit):
        return exact_maximum(fingerprint_words(fp), fp.GetNumOnBits(),
                             self.rows, self.counts, self.size, limit)


def properties(mol):
    return {
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "mol_weight": round(Descriptors.MolWt(mol), 4),
        "clogp_rdkit": round(Crippen.MolLogP(mol), 4),
        "tpsa_a2": round(rdMolDescriptors.CalcTPSA(mol), 3),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "hbd": rdMolDescriptors.CalcNumHBD(mol),
        "hba": rdMolDescriptors.CalcNumHBA(mol),
        "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "formal_charge": Chem.GetFormalCharge(mol),
    }


def seeded(seed, group, stratum):
    return Random(f"{seed}/{group}/{stratum}")
