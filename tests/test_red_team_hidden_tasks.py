"""Checks that run without the practice simulator."""
import unittest

from tools.red_team_hidden_tasks import parse_results, read_tasks


class HiddenTaskBenchmarkTest(unittest.TestCase):
    def test_pack_has_at_least_thirty_tasks_with_distinct_instructions(self):
        tasks = read_tasks()
        instructions = [text for task in tasks for text in task["instructions"]]
        self.assertGreaterEqual(len(tasks), 30)
        self.assertEqual(len(set(instructions)), len(instructions))
        self.assertTrue(all(len(task["instructions"]) >= 2 for task in tasks))

    def test_exact_goals_do_not_imply_the_right_order(self):
        task = next(t for t in read_tasks() if t["task_id"] == "rt_13_nut_tray_bolt_bore")
        task["instructions"] = [
            "Put the nut in the tray, then insert the medium bolt into the middle-sized hole.",
            "Insert the medium bolt into the middle-sized hole, then put the nut in the tray.",
        ]
        forward, reverse = list(parse_results([task]))
        self.assertTrue(forward["goals_ok"] and reverse["goals_ok"])
        self.assertTrue(forward["order_ok"])
        self.assertFalse(reverse["order_ok"])
