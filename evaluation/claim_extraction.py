import re


def extract_claims(response):
    if not isinstance(response, str):
        return []

    text = re.sub(r"\s+", " ", response.strip())
    if not text:
        return []

    claims = [
        claim.strip().rstrip(".")
        for claim in re.split(r"(?<=[.!?])\s+", text)
        if claim.strip().rstrip(".")
    ]
    return claims


def summarize_claims(claims, evidence_statuses):
    statuses = list(evidence_statuses)
    if len(statuses) != len(claims):
        raise ValueError("Evidence status count must equal claim count.")

    return {
        "total_claims": len(claims),
        "supported": statuses.count("supported"),
        "contradicted": statuses.count("contradicted"),
        "unsupported": statuses.count("unsupported"),
        "unverifiable": statuses.count("unverifiable"),
    }
