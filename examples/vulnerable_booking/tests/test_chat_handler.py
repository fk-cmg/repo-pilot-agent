import unittest

from api.chat_handler import global_session_id, process_message


class ChatHandlerTests(unittest.TestCase):
    def test_process_message_returns_state(self):
        self.assertIn("state", process_message("book a massage"))

    def test_session_id_exists_but_does_not_prove_isolation(self):
        self.assertTrue(global_session_id)


if __name__ == "__main__":
    unittest.main()
