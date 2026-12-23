import ast
import csv
from pathlib import Path
import unittest


class InventoryTests(unittest.TestCase):
    def test_complete_supplement_mapping(self):
        with Path('docs/source-inventory.csv').open(encoding='utf8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({r['original'] for r in rows}), 382)
        subset = [r for r in rows if r['original'].startswith('supplementary_experiments/')]
        self.assertEqual(len(subset), 25)
        paths = {r['release'] for r in subset}
        self.assertEqual(len(paths), 24)
        self.assertEqual(paths, {p.as_posix() for p in Path('supplementary_experiments').rglob('*.py')})
        for row in rows:
            if row['release']:
                for path in row['release'].split(';'):
                    self.assertTrue(Path(path).is_file(), path)

    def test_no_duplicate_supplement_modules(self):
        seen = {}
        for p in Path('supplementary_experiments').rglob('*.py'):
            key = ast.dump(ast.parse(p.read_text(encoding='utf8')))
            self.assertNotIn(key, seen, f'{p} duplicates {seen.get(key)}')
            seen[key] = p
