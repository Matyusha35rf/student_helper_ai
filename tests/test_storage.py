"""Unit tests for SQLite persistence and quota handling."""

from datetime import date
import unittest

from app.prompts import DEFAULT_MODE
from app.storage import Storage


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.storage = Storage(":memory:")

    def tearDown(self) -> None:
        self.storage.close()

    def test_default_state_and_mode_switch(self) -> None:
        day = date(2026, 11, 26)
        mode, remaining = self.storage.get_user_state(101, daily_limit=30, today=day)
        self.assertEqual(mode, DEFAULT_MODE)
        self.assertEqual(remaining, 30)

        self.storage.set_mode(101, "study", today=day)
        mode, remaining = self.storage.get_user_state(101, daily_limit=30, today=day)
        self.assertEqual(mode, "study")
        self.assertEqual(remaining, 30)

    def test_history_pruning_and_daily_quota_reset(self) -> None:
        day1 = date(2026, 11, 26)
        day2 = date(2026, 11, 27)

        for i in range(4):
            self.storage.record_exchange(
                user_id=202,
                user_text=f"q{i}",
                assistant_text=f"a{i}",
                max_history=4,
                today=day1,
            )

        _, remaining_day1 = self.storage.get_user_state(202, daily_limit=10, today=day1)
        self.assertEqual(remaining_day1, 6)

        history = self.storage.get_history(202, limit=10)
        self.assertEqual([(m.role, m.content) for m in history], [
            ("user", "q2"),
            ("assistant", "a2"),
            ("user", "q3"),
            ("assistant", "a3"),
        ])

        _, remaining_day2 = self.storage.get_user_state(202, daily_limit=10, today=day2)
        self.assertEqual(remaining_day2, 10)

        self.storage.clear_history(202)
        self.assertEqual(self.storage.get_history(202, limit=10), [])


if __name__ == "__main__":
    unittest.main()
