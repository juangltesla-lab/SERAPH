import tempfile
import unittest
from pathlib import Path
from app.blocks import split_blocks
from app.storage import Profile

class Lab(unittest.TestCase):
    def test_incremental_boundaries(self):
        blocks, rest = split_blocks("Intuición primero.\n" + r"\[\frac{1}", final=False)
        self.assertEqual(blocks, ["Intuición primero."])
        self.assertEqual(rest, r"\[\frac{1}")
        blocks, rest = split_blocks(rest + "{2}\n" + r"\]" + "\n", final=False)
        self.assertEqual(len(blocks),1)
        self.assertFalse(rest)
        blocks, rest = split_blocks(r"\(x+",final=True)
        self.assertFalse(blocks)
        self.assertTrue(rest)

    def test_cards_and_learning_survive_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "profile.db"
            a = Profile(path)
            card = {"id":"abc","title":"Pregunta","steps":[]}
            a.remember(card)
            self.assertTrue(a.save_card("abc"))
            b = Profile(path)
            self.assertEqual(b.find_card("abc"),card)
            self.assertTrue(b.rename_card("abc","Mi título"))
            self.assertEqual(b.list_cards()[0]["title"],"Mi título")
            entry = {"confirmed":"Derivé x² correctamente en dos ejercicios.", "difficulty":"","pending":"límites"}
            self.assertEqual(b.save_learning(entry,0)["revision"],1)
            self.assertIsNone(a.save_learning(entry,0))
            self.assertEqual(a.read()["note"],"")

