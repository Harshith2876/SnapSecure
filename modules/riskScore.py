"""Adaptive risk scoring before and after selected redactions."""


RISK_WEIGHTS = {
    "Aadhaar Number": 4, "PAN Number": 3, "Credit Card": 5,
    "Phone Number": 2, "Email": 1, "UPI ID": 3, "IP Address": 1,
    "GST Number": 2, "Passport Number": 4, "Date of Birth": 2,
    "IFSC Code": 2, "Transaction ID": 2, "Bank Account Number": 4,
    "Masked Account Number": 2, "OTP": 5, "Password": 5, "API Key": 5,
    "CV Signature": 3,
    "NLP Person Name": 1, "ADDRESS": 2, "NLP Address": 2, "NLP Organization": 1,
    "NLP Location": 1, "NLP Date": 1, "ML Sensitive Context": 1,
    "Transaction Amount": 2, "Available Balance": 3,
}


def _level(score):
    if score <= 0:
        return "No Risk", "green"
    if score <= 3:
        return "Low Risk", "green"
    if score <= 7:
        return "Medium Risk", "orange"
    return "High Risk", "red"


def _finding_score(finding):
    if "weight" in finding:
        try:
            return max(0, int(finding["weight"]))
        except (TypeError, ValueError):
            pass
    return RISK_WEIGHTS.get(finding.get("type"), 1)


def _context_boost(context, active_findings, allow_residual=False):
    context = context or {}
    ml = context.get("ml", {}) or {}
    confidence = float(ml.get("confidence", 0) or 0)
    types = {finding.get("type") for finding in active_findings}
    categories = set(context.get("categories", []) or [])
    boost = 0

    # Rebuild deterministic context from the findings that remain. This avoids
    # retaining an OTP/banking boost after the relevant pixels were redacted.
    if "Authentication" in categories and types & {"OTP", "Password"}:
        boost += 2
    banking_types = {
        "Credit Card", "UPI ID", "Transaction ID", "Transaction Amount",
        "Available Balance", "Bank Account Number", "Masked Account Number", "IFSC Code", "OTP",
    }
    if "Banking" in categories and types & banking_types:
        boost += 1
        if "Transaction ID" in types:
            boost += 1
        if "OTP" in types:
            boost += 1

    ml_boost = int(context.get("hybrid_score_boost", 0) or 0)
    if confidence >= 0.80:
        boost += ml_boost
    boost = min(3, max(0, boost))

    # ML supports deterministic/NLP evidence; it does not replace it. Only a
    # high-confidence document signal can leave a small residual context risk.
    if not active_findings:
        return 1 if allow_residual and ml.get("label") == "sensitive" and confidence >= 0.82 else 0
    if any(finding.get("type") == "ML Sensitive Context" for finding in active_findings):
        boost = max(0, boost - 1)
    return boost


def calculate_risk(findings, context=None, masked_indices=None):
    """Return original and live risk using only unmasked findings for current risk."""
    findings = list(findings or [])
    masked = {
        int(index) for index in (masked_indices or [])
        if str(index).lstrip("-").isdigit() and 0 <= int(index) < len(findings)
    }
    remaining = [finding for index, finding in enumerate(findings) if index not in masked]

    original_context = _context_boost(context, findings)
    current_context = _context_boost(context, remaining, allow_residual=True)
    original_score = sum(_finding_score(finding) for finding in findings) + original_context
    current_score = sum(_finding_score(finding) for finding in remaining) + current_context
    risk_level, color = _level(current_score)

    return {
        "original_score": original_score,
        "current_score": current_score,
        "score": current_score,  # compatibility with the original template/API
        "risk_level": risk_level,
        "color": color,
        "masked_count": len(masked),
        "remaining_count": len(remaining),
        "score_reduction": max(0, original_score - current_score),
        "context_boost": current_context,
        "original_context_boost": original_context,
    }
