import unittest
from pathlib import Path

from rdkit import Chem, DataStructs

from candidate_chemistry import (
    FP, GROUPS, FingerprintIndex, far_candidates, fits_group, identity, near_candidates,
    read_references, seeded, valid_candidate,
)


ROOT = Path(__file__).resolve().parents[1]


class ChemistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.references, cls.excluded, cls.panels = read_references(ROOT)

    def test_exact_fingerprint_index(self):
        molecules = [Chem.MolFromSmiles(smiles) for smiles in ("CCO", "CCCO", "CC=O", "c1ccccc1", "CCC")]
        fps = [FP.GetFingerprint(mol) for mol in molecules]
        index = FingerprintIndex(len(fps))
        for fp in fps:
            index.add(fp)
        for fp in fps:
            exact = max(DataStructs.BulkTanimotoSimilarity(fp, fps))
            found, hit = index.maximum(fp, 100)
            self.assertEqual(hit, -1)
            self.assertAlmostEqual(found, exact)
            self.assertGreaterEqual(index.maximum(fp, 80)[1], 0)
        for fp in [FP.GetFingerprint(Chem.MolFromSmiles(smi)) for smi in ("CCCCCOCC", "Cc1cnccn1", "COC")]:
            expected = max(DataStructs.BulkTanimotoSimilarity(fp, fps))
            for limit in (30, 60, 80):
                maximum, hit = index.maximum(fp, limit)
                self.assertEqual(hit >= 0, expected > limit / 100)
                if hit < 0:
                    self.assertAlmostEqual(maximum, expected)

    def test_preserved_categories_and_reference_identity(self):
        for group in GROUPS:
            self.assertEqual(len(self.panels[group]), 96)
            expected, _, _, molecule, _ = self.references[group][0]
            self.assertTrue(fits_group(group, molecule))
            self.assertEqual(identity(molecule)[1], expected)
            self.assertIn(expected, self.excluded)

    def test_both_strata_yield_in_scope_candidates(self):
        for group in GROUPS:
            far = far_candidates(group, seeded(1, group, "far"), 20)
            self.assertTrue(all(valid_candidate(group, mol) for mol, *_ in far))
            near = near_candidates(group, self.references[group], seeded(1, group, "near"))
            for _ in range(20):
                molecule, _, parent, parent_fp, edit = next(near)
                if valid_candidate(group, molecule):
                    self.assertIn(parent, self.excluded)
                    self.assertTrue(edit.startswith("add "))
                    self.assertGreater(DataStructs.TanimotoSimilarity(FP.GetFingerprint(molecule), parent_fp), 0)
                    break
            else:
                self.fail(f"{group}: no valid analogue in the test window")


if __name__ == "__main__":
    unittest.main()
