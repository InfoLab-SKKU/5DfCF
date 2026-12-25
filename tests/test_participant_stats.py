import unittest
from io import StringIO

from participant_stats import accuracy_interval, compare


def predictions(rows):
    return StringIO("PTID,label,prediction\n" + rows)


class ParticipantStats(unittest.TestCase):
    def test_exact_intervals(self):
        for k, expected in [(0, [0.0, 16.8]), (15, [50.9, 91.3]), (20, [83.2, 100.0])]:
            self.assertEqual(
                [round(100 * x, 1) for x in accuracy_interval(k, 20)], expected
            )
        with self.assertRaises(ValueError):
            accuracy_interval(21, 20)

    def test_paired_by_id(self):
        first = predictions("A,0,0\nB,1,1\nC,1,1\nD,0,0")
        second = predictions("D,0,1\nB,1,0\nC,1,1\nA,0,1")
        stats = compare(first, second)
        self.assertEqual(stats["first_only_correct"], 3)
        self.assertEqual(stats["second_only_correct"], 0)
        self.assertEqual(stats["accuracy_difference_pp"], 75.0)
        self.assertEqual(stats["mcnemar_exact_p"], 0.25)
        same = "A,0,1\nB,1,1"
        self.assertEqual(
            compare(predictions(same), predictions(same))["mcnemar_exact_p"], 1
        )

    def test_reject_unpaired_predictions(self):
        for rows in ["A,0,0\nA,0,1", "A,1,0", "B,0,0", "A,0,3", "A,,0"]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                compare(predictions("A,0,0"), predictions(rows))
