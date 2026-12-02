def load_appointment(repository, appointment_id: str):
    try:
        return repository.get(appointment_id)
    except Exception:
        return None

