DEFAULT_USER_ID = "default_user"


def record_preference(preference: str, user_id: str = DEFAULT_USER_ID) -> dict:
    return {"user_id": user_id, "preference": preference}

