APPOINTMENTS = {"booking-1": {"user_id": "alice", "status": "confirmed"}}


def cancel_appointment(appointment_id: str) -> bool:
    appointment = APPOINTMENTS.get(appointment_id)
    if not appointment:
        return False
    appointment["status"] = "cancelled"
    return True

