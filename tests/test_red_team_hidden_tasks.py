"""Checks that run without the practice simulator."""
import unittest
from importlib.util import find_spec

from tools.red_team_hidden_tasks import parse_results, read_tasks, sim_results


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

    @unittest.skipUnless(find_spec("rc_engine"), "requires the organiser practice kit")
    def test_eval_rollout_initializes_the_world_before_its_first_scene_read(self):
        task = next(t for t in read_tasks() if t["task_id"] == "rt_01_shortest_bolt")
        row, = sim_results([task], range(1), ["eval"], reset_only=False)
        self.assertNotIn("error", row, row)
        self.assertEqual(row["actual_profile"], "eval")
        self.assertGreater(row["steps"], 0)
