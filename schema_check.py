SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def safe_int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError, OverflowError):
        return None


def safe_float(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError, OverflowError):
        return None


def validate_record(record, schema):
    problems = []
    missing = {"", "NA", "null", "None"}

    for field, rule in schema.items():
        raw_value = record.get(field)
        value = raw_value.strip() if isinstance(raw_value, str) else raw_value
        if rule.get("required") and (value is None or str(value).strip() in missing):
            problems.append((field, "required"))
            continue

        value_type = rule["type"]
        if value_type == "int":
            converted = safe_int(value)
            if converted is None:
                problems.append((field, "type"))
                continue
        elif value_type == "float":
            converted = safe_float(value)
            if converted is None:
                problems.append((field, "type"))
                continue
        else:
            converted = str(value) if value is not None else None
            if not isinstance(value, str):
                problems.append((field, "type"))
                continue

        if "min" in rule and converted < rule["min"]:
            problems.append((field, "min"))
        if "max" in rule and converted > rule["max"]:
            problems.append((field, "max"))
        if "allowed" in rule and converted not in rule["allowed"]:
            problems.append((field, "allowed"))

    return problems
