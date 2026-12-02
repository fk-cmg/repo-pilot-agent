"""Intentionally flawed sample used by the offline RepoPilot demo."""

import uuid


global_session_id = str(uuid.uuid4())
appointment_history = {}
task_agent = {"session_id": global_session_id, "state": appointment_history}


def process_message(message: str) -> dict:
    # Every caller mutates the same dictionary. This is the demo defect.
    appointment_history["last_message"] = message
    return task_agent

