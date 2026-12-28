import re

VERSION = "uppercase-final-letter-v1"

def grade(receipt, expected):
    answer = receipt["model_output"].strip()
    valid = (receipt["status"] == "ok" and receipt.get("finish_reason") == "stop"
             and re.fullmatch("[A-J]", answer) is not None)
    return int(valid and answer == expected)
