import os
import pickle
import re
from functools import lru_cache
from pathlib import Path

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "sensitivity_classifier.pkl"


TRAINING_EXAMPLES = [
    # OTP / VERIFICATION - SENSITIVE
    # ============================================================

    ("Your OTP is 482913", "sensitive"),
    ("Verification code: 739201", "sensitive"),
    ("Your one time password is 391842", "sensitive"),
    ("Enter 628104 to verify your account", "sensitive"),
    ("Use 183920 to complete verification", "sensitive"),
    ("Security code: 928371", "sensitive"),
    ("The verification PIN is 571204", "sensitive"),
    ("Your login verification code is 804219", "sensitive"),
    ("Enter the six digit OTP sent to your phone", "sensitive"),
    ("Do not share your OTP with anyone", "sensitive"),
    ("Your authentication code is 451672", "sensitive"),
    ("Use code 617394 to confirm your identity", "sensitive"),
    ("Your confirmation code is 295813", "sensitive"),
    ("One-time verification code: 731905", "sensitive"),
    ("Please enter OTP 864291", "sensitive"),
    ("The code sent to your mobile is 502718", "sensitive"),
    ("Your security verification number is 413827", "sensitive"),
    ("Enter the code from your SMS to continue", "sensitive"),
    ("Your verification number is 680314", "sensitive"),
    ("Temporary login code: 927461", "sensitive"),

    # ============================================================
    # OTP / VERIFICATION - NORMAL / HARD NEGATIVES
    # ============================================================

    ("The classroom number is 482913", "normal"),
    ("The event reference number is 739201", "normal"),
    ("Order number 391842 has been processed", "normal"),
    ("The building code is 628104", "normal"),
    ("Your application reference is 183920", "normal"),
    ("Meeting room 928371 is available", "normal"),
    ("The parcel reference is 571204", "normal"),
    ("Project number 804219 is active", "normal"),
    ("The document contains six numbered sections", "normal"),
    ("The report uses security as a general topic", "normal"),
    ("The invoice number is 451672", "normal"),
    ("Ticket number 617394 has been assigned", "normal"),
    ("The confirmation page shows 295813", "normal"),
    ("The serial number is 731905", "normal"),
    ("The product code is 864291", "normal"),
    ("The shipment reference is 502718", "normal"),
    ("The tracking number is 413827", "normal"),
    ("The reservation number is 680314", "normal"),
    ("The batch identifier is 927461", "normal"),
    ("Chapter 5 contains verification concepts", "normal"),

    # ============================================================
    # BANKING / UPI - SENSITIVE
    # ============================================================

    ("Your bank account balance is ₹54,230", "sensitive"),
    ("Available balance: ₹18,450", "sensitive"),
    ("UPI payment of ₹2,500 was successful", "sensitive"),
    ("Transfer ₹7,850 completed successfully", "sensitive"),
    ("Your account ending in 4821 received ₹12,000", "sensitive"),
    ("Bank account number: 000123456789", "sensitive"),
    ("Account number 123456789012", "sensitive"),
    ("Your UPI ID is user@upi", "sensitive"),
    ("Payment sent to merchant@upi", "sensitive"),
    ("Transaction ID: TXN849201", "sensitive"),
    ("Your bank transfer reference is TRF728193", "sensitive"),
    ("Debit of ₹4,200 from your account", "sensitive"),
    ("Credit of ₹15,000 received in your account", "sensitive"),
    ("The account holder name is Rahul Sharma", "sensitive"),
    ("Bank statement shows a balance of ₹82,500", "sensitive"),
    ("NEFT transfer of ₹20,000 completed", "sensitive"),
    ("IMPS transaction reference IMPS572819", "sensitive"),
    ("UPI transaction successful for ₹950", "sensitive"),
    ("Your payment account has been charged ₹1,499", "sensitive"),
    ("Banking login requires your customer ID", "sensitive"),
    ("Customer ID: CUST728194", "sensitive"),
    ("Account balance available is ₹6,743", "sensitive"),
    ("Your transaction amount was ₹9,999", "sensitive"),
    ("Refund credited to your bank account", "sensitive"),

    # ============================================================
    # BANKING / UPI - NORMAL / HARD NEGATIVES
    # ============================================================

    ("The banking chapter explains how interest works", "normal"),
    ("UPI is a digital payment system", "normal"),
    ("This application supports online payments", "normal"),
    ("The finance meeting starts at 10 AM", "normal"),
    ("The transaction process has three steps", "normal"),
    ("Banks are usually closed on public holidays", "normal"),
    ("The tutorial explains how digital wallets work", "normal"),
    ("The project discusses financial technology", "normal"),
    ("Payment methods include cards and bank transfers", "normal"),
    ("The account settings page contains five sections", "normal"),
    ("The banking website homepage is available", "normal"),
    ("This course introduces basic financial concepts", "normal"),
    ("The payment button is located at the bottom", "normal"),
    ("The application supports multiple currencies", "normal"),
    ("Financial planning is discussed in chapter four", "normal"),

    # ============================================================
    # CARD INFORMATION - SENSITIVE
    # ============================================================

    ("Card number: 4111111111111111", "sensitive"),
    ("Credit card number 5555555555554444", "sensitive"),
    ("Debit card ending in 7821", "sensitive"),
    ("Your card number is 4000056655665556", "sensitive"),
    ("Cardholder name: Rahul Sharma", "sensitive"),
    ("CVV: 381", "sensitive"),
    ("Enter your card verification value", "sensitive"),
    ("The card expires in 09/29", "sensitive"),
    ("Credit card ending with 4821", "sensitive"),
    ("Debit card ending with 9037", "sensitive"),
    ("Please enter your card number", "sensitive"),
    ("Your payment card has been saved", "sensitive"),
    ("The card security code is required", "sensitive"),
    ("Card verification code: 614", "sensitive"),
    ("Your virtual card number is available", "sensitive"),

    # ============================================================
    # CARD - NORMAL
    # ============================================================

    ("The presentation uses a card layout", "normal"),
    ("Please choose a card from the menu", "normal"),
    ("There are four cards in the dashboard", "normal"),
    ("The employee ID card is blue", "normal"),
    ("The library card is ready for collection", "normal"),
    ("The game card has a special ability", "normal"),
    ("The interface displays a card component", "normal"),
    ("The membership card expires next year", "normal"),
    ("The product card contains a picture", "normal"),
    ("Select the appropriate card from the list", "normal"),

    # ============================================================
    # IDENTITY DOCUMENTS - SENSITIVE
    # ============================================================

    ("Aadhaar number: 234567890123", "sensitive"),
    ("Please enter your Aadhaar number", "sensitive"),
    ("PAN number: ABCDE1234F", "sensitive"),
    ("Enter your PAN card details", "sensitive"),
    ("Identity verification requires your Aadhaar", "sensitive"),
    ("Government ID number: ID839201", "sensitive"),
    ("Passport number: P8392017", "sensitive"),
    ("Please provide your passport number", "sensitive"),
    ("Driving license number: DL0821937", "sensitive"),
    ("National identification number required", "sensitive"),
    ("Your identity document has been uploaded", "sensitive"),
    ("Enter the identification number shown on your document", "sensitive"),
    ("Identity verification completed using your government ID", "sensitive"),
    ("Your passport details are required for verification", "sensitive"),
    ("The application requests your identity number", "sensitive"),

    # ============================================================
    # IDENTITY DOCUMENTS - NORMAL
    # ============================================================

    ("The application explains how identity verification works", "normal"),
    ("The presentation discusses government services", "normal"),
    ("The form contains an identity section", "normal"),
    ("The tutorial uses sample identification documents", "normal"),
    ("The website provides information about passports", "normal"),
    ("The article discusses digital identity systems", "normal"),
    ("Government offices are closed on Sunday", "normal"),
    ("The document describes different types of IDs", "normal"),
    ("The system supports identity verification", "normal"),
    ("The chapter introduces identification concepts", "normal"),

    # ============================================================
    # PHONE NUMBERS - SENSITIVE
    # ============================================================

    ("Mobile number: 9876543210", "sensitive"),
    ("Phone number +91 9876543210", "sensitive"),
    ("Call me on 9123456780", "sensitive"),
    ("Registered mobile number: 9988776655", "sensitive"),
    ("Your account is linked to 9000012345", "sensitive"),
    ("Contact number: +91-9000012345", "sensitive"),
    ("The registered phone number is 8888812345", "sensitive"),
    ("Please verify your mobile number", "sensitive"),
    ("Your phone number has been updated", "sensitive"),
    ("Recovery phone number: 9111122233", "sensitive"),

    # ============================================================
    # PHONE - NORMAL / HARD NEGATIVES
    # ============================================================

    ("Call the office reception during working hours", "normal"),
    ("The phone icon appears in the navigation bar", "normal"),
    ("Mobile devices are supported by this website", "normal"),
    ("The application has a phone verification section", "normal"),
    ("The contact page contains a phone heading", "normal"),
    ("Use the phone camera to scan the QR code", "normal"),
    ("The presentation discusses smartphone technology", "normal"),
    ("The support page explains mobile settings", "normal"),
    ("The phone battery should be fully charged", "normal"),
    ("A mobile application is available for download", "normal"),

    # ============================================================
    # EMAIL - SENSITIVE
    # ============================================================

    ("Email address: rahul.sharma@example.com", "sensitive"),
    ("Contact me at user123@example.com", "sensitive"),
    ("Registered email: customer@example.org", "sensitive"),
    ("Your account email is testuser@example.com", "sensitive"),
    ("Recovery email: recovery@example.net", "sensitive"),
    ("Please confirm your email address", "sensitive"),
    ("The email linked to your account is account@example.com", "sensitive"),
    ("Your login email is member@example.org", "sensitive"),
    ("Use this email to recover your account", "sensitive"),
    ("Email verification required for your account", "sensitive"),

    # ============================================================
    # EMAIL - NORMAL
    # ============================================================

    ("The team discussed email communication", "normal"),
    ("Send the newsletter by email", "normal"),
    ("The application has an email section", "normal"),
    ("Email is one of the available notification methods", "normal"),
    ("The guide explains how email works", "normal"),
    ("Check your inbox for general announcements", "normal"),
    ("The company uses email for internal communication", "normal"),
    ("Email notifications can be disabled", "normal"),
    ("The article explains electronic mail systems", "normal"),
    ("Email support is available on the website", "normal"),

    # ============================================================
    # PASSWORD / LOGIN - SENSITIVE
    # ============================================================

    ("Password: MySecurePass123", "sensitive"),
    ("Your password is TempPass789", "sensitive"),
    ("Enter your account password", "sensitive"),
    ("Temporary password: Welcome@123", "sensitive"),
    ("Login password has been changed", "sensitive"),
    ("Your authentication password is required", "sensitive"),
    ("Current password: AdminPass456", "sensitive"),
    ("Please enter your secret password", "sensitive"),
    ("Password reset token: RESET728193", "sensitive"),
    ("Recovery code: 748291", "sensitive"),
    ("Secret key: sk_test_728193", "sensitive"),
    ("API key: api_test_938201", "sensitive"),
    ("Access token: tok_728193", "sensitive"),
    ("Session token: sess_928371", "sensitive"),
    ("Bearer token: abc123securetoken", "sensitive"),

    # ============================================================
    # PASSWORD / LOGIN - NORMAL
    # ============================================================

    ("Create a strong password for better security", "normal"),
    ("The presentation discusses password security", "normal"),
    ("The login page has a password field", "normal"),
    ("Never reuse passwords across websites", "normal"),
    ("Use a password manager to store credentials", "normal"),
    ("The tutorial explains secure authentication", "normal"),
    ("The account page includes a login button", "normal"),
    ("Security awareness training is provided", "normal"),
    ("The article explains authentication methods", "normal"),
    ("Two factor authentication improves security", "normal"),

    # ============================================================
    # PERSONAL NAMES - SENSITIVE
    # ============================================================

    ("Customer name: Rahul Sharma", "sensitive"),
    ("Account holder: Priya Nair", "sensitive"),
    ("Name registered on the account: Arjun Kumar", "sensitive"),
    ("The user is named Neha Patel", "sensitive"),
    ("Employee name: Rohan Mehta", "sensitive"),
    ("Patient name: Ananya Rao", "sensitive"),
    ("Applicant name: Karan Singh", "sensitive"),
    ("Contact person: Sneha Iyer", "sensitive"),
    ("Registered user: Vikram Shah", "sensitive"),
    ("Name on the document: Meera Joshi", "sensitive"),

    # ============================================================
    # NAMES - NORMAL
    # ============================================================

    ("Rahul presented the project to the class", "normal"),
    ("Priya discussed the design yesterday", "normal"),
    ("Arjun is working on the presentation", "normal"),
    ("Neha is preparing the report", "normal"),
    ("Rohan joined the meeting at ten", "normal"),
    ("Ananya gave a presentation", "normal"),
    ("Karan completed the assignment", "normal"),
    ("Sneha is organizing the event", "normal"),
    ("Vikram explained the algorithm", "normal"),
    ("Meera designed the user interface", "normal"),

    # ============================================================
    # ADDRESS - SENSITIVE
    # ============================================================

    ("Home address: 24 Green Park Road, Chennai", "sensitive"),
    ("Residential address: 18 Lake View Street", "sensitive"),
    ("Shipping address: 42 MG Road, Bengaluru", "sensitive"),
    ("Your registered address is 12 Park Avenue", "sensitive"),
    ("Delivery address: 7 Rose Street, Hyderabad", "sensitive"),
    ("Current address: 91 Main Road", "sensitive"),
    ("Billing address: 15 Central Avenue", "sensitive"),
    ("Please enter your residential address", "sensitive"),
    ("The account is registered to 22 Hill Road", "sensitive"),
    ("Address on file: 8 Market Street", "sensitive"),

    # ============================================================
    # ADDRESS - NORMAL
    # ============================================================

    ("The office is located on Main Road", "normal"),
    ("The article discusses urban planning", "normal"),
    ("The map shows several roads", "normal"),
    ("The presentation includes a city map", "normal"),
    ("The address bar appears at the top of the browser", "normal"),
    ("The office building is near the central station", "normal"),
    ("The tutorial demonstrates map navigation", "normal"),
    ("The road is closed for construction", "normal"),
    ("The city has several major streets", "normal"),
    ("The website displays a public office location", "normal"),

    # ============================================================
    # MEDICAL / PRIVATE INFORMATION - SENSITIVE
    # ============================================================

    ("Patient diagnosis: Type 2 diabetes", "sensitive"),
    ("Medical record number: MR728193", "sensitive"),
    ("Prescription for the patient has been uploaded", "sensitive"),
    ("Patient ID: PT839201", "sensitive"),
    ("Blood group: O positive", "sensitive"),
    ("Medical history is stored in the account", "sensitive"),
    ("The patient has a scheduled appointment", "sensitive"),
    ("Health insurance member ID: HI728193", "sensitive"),
    ("Clinical report contains patient information", "sensitive"),
    ("Doctor's notes are available in the record", "sensitive"),

    # ============================================================
    # MEDICAL / PRIVATE INFORMATION - NORMAL
    # ============================================================

    ("The article discusses general health awareness", "normal"),
    ("The hospital provides emergency services", "normal"),
    ("The tutorial explains healthcare technology", "normal"),
    ("Doctors work with patients every day", "normal"),
    ("The presentation covers medical research", "normal"),
    ("The clinic opens at 8 AM", "normal"),
    ("Healthcare systems use electronic records", "normal"),
    ("The website provides public health information", "normal"),
    ("The report discusses medical science", "normal"),
    ("Hospitals require trained staff", "normal"),

    # ============================================================
    # EMPLOYEE / ACCOUNT IDS - SENSITIVE
    # ============================================================

    ("Employee ID: EMP728193", "sensitive"),
    ("User ID: USER839201", "sensitive"),
    ("Customer ID: CUST918273", "sensitive"),
    ("Account ID: ACC728193", "sensitive"),
    ("Member ID: MEM482910", "sensitive"),
    ("Student ID: STU728193", "sensitive"),
    ("Internal reference ID: INT938201", "sensitive"),
    ("Your registered user ID is USER7281", "sensitive"),
    ("Employee number: 728193", "sensitive"),
    ("Membership number: 482910", "sensitive"),

    # ============================================================
    # IDS - NORMAL
    # ============================================================

    ("The employee directory contains several records", "normal"),
    ("The project team has ten employees", "normal"),
    ("The student portal contains a directory", "normal"),
    ("The application uses unique identifiers internally", "normal"),
    ("The documentation explains user IDs", "normal"),
    ("The system generates reference numbers", "normal"),
    ("The database stores internal identifiers", "normal"),
    ("Each product has a unique code", "normal"),
    ("The report uses an internal reference number", "normal"),
    ("The software assigns IDs automatically", "normal"),

    # ============================================================
    # GENERIC NORMAL TEXT / HARD NEGATIVES
    # ============================================================

    ("Welcome to the application", "normal"),
    ("Thank you for using our service", "normal"),
    ("Your settings have been updated", "normal"),
    ("The dashboard is loading", "normal"),
    ("Click continue to proceed", "normal"),
    ("The file was uploaded successfully", "normal"),
    ("Your report is ready", "normal"),
    ("The operation completed successfully", "normal"),
    ("Please select an option", "normal"),
    ("No additional information is required", "normal"),
    ("The application is currently offline", "normal"),
    ("Try again later", "normal"),
    ("The service is temporarily unavailable", "normal"),
    ("Welcome back to the dashboard", "normal"),
    ("Your preferences have been saved", "normal"),
    ("The document was created successfully", "normal"),
    ("Download completed successfully", "normal"),
    ("The new version is available", "normal"),
    ("The settings page is open", "normal"),
    ("Please review the information below", "normal"),

    # ============================================================
    # MIXED CONTEXT - SENSITIVE
    # ============================================================

    ("Rahul Sharma, OTP 482913", "sensitive"),
    ("UPI payment from user@example.com", "sensitive"),
    ("Account 728193 received a payment", "sensitive"),
    ("Priya Nair, phone 9876543210", "sensitive"),
    ("PAN ABCDE1234F linked to the account", "sensitive"),
    ("Aadhaar verification completed successfully", "sensitive"),
    ("Password reset code 728193 was generated", "sensitive"),
    ("Card ending in 4821 was charged ₹2,000", "sensitive"),
    ("Customer ID CUST728193 and account balance ₹52,000", "sensitive"),
    ("Your registered email is user@example.com", "sensitive"),
    ("Patient Ananya Rao has a medical appointment", "sensitive"),
    ("Delivery address and contact information are shown", "sensitive"),
    ("Your bank transfer to merchant@upi is complete", "sensitive"),
    ("Login from your registered mobile number is required", "sensitive"),
    ("Passport number P8392017 is required for verification", "sensitive"),

    # ============================================================
    # MIXED CONTEXT - NORMAL
    # ============================================================

    ("Rahul presented the project during class", "normal"),
    ("The website explains how UPI works", "normal"),
    ("The tutorial demonstrates account settings", "normal"),
    ("Priya gave a presentation about mobile applications", "normal"),
    ("The article explains how password managers work", "normal"),
    ("The project discusses digital identity", "normal"),
    ("The report describes different payment systems", "normal"),
    ("The presentation covers healthcare software", "normal"),
    ("The application demonstrates email notifications", "normal"),
    ("The website contains information about cards", "normal"),
    ("The tutorial explains user authentication", "normal"),
    ("The dashboard contains several account sections", "normal"),
    ("The training module discusses data privacy", "normal"),
    ("The article describes modern banking technology", "normal"),
    ("The project studies secure digital systems", "normal"),
]

SENSITIVE_KEYWORDS = {
    "aadhaar",
    "pan",
    "otp",
    "password",
    "passcode",
    "pin",
    "upi",
    "transaction",
    "account",
    "bank",
    "credit card",
    "debit card",
    "passport",
    "ifsc",
    "dob",
    "date of birth",
    "email",
    "phone",
    "mobile",
    "name",
    "address",
    "account holder",
    "cvv",
    "salary",
    "patient",
    "confidential",
    "verification code",
    "reference number",
    "id number",
}


def train_classifier_model(examples=None):
    """Train the local TF-IDF + LogisticRegression sensitivity classifier offline."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
    except ImportError:
        return None

    dataset = examples if examples is not None else TRAINING_EXAMPLES
    texts = [item[0] for item in dataset]
    labels = [item[1] for item in dataset]
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    model.fit(texts, labels)
    return model


def save_classifier(model, model_path=DEFAULT_MODEL_PATH):
    """Persist a trained scikit-learn sensitivity classifier to disk."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_classifier(model_path=DEFAULT_MODEL_PATH):
    """Load a persisted classifier artifact from disk, returning None if unavailable."""
    path = Path(model_path)
    if not path.is_file():
        return None
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except Exception:
        return None


@lru_cache(maxsize=1)
def _train_classifier():
    """Load pre-trained local classifier artifact if present, else train in-memory offline."""
    loaded = load_classifier(DEFAULT_MODEL_PATH)
    if loaded is not None:
        return loaded
    return train_classifier_model()


def _keyword_score(text):
    lowered = text.lower()
    hits = [keyword for keyword in SENSITIVE_KEYWORDS if keyword in lowered]

    pattern_hits = 0
    patterns = (
        r"\b[6-9]\d{9}\b",
        r"\b\d{4}\s?\d{4}\s?\d{4}\b",
        r"\b[A-Z]{5}\d{4}[A-Z]\b",
        r"\b[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}\b",
        r"\b\d{4,8}\b",
        r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
        r"\b[A-PR-WYa-pr-wy][1-9]\d{7}\b",
        r"\b\d{2}[/-]\d{2}[/-]\d{4}\b",
        r"\b[A-Za-z]{2,}\d{6,}[A-Za-z0-9]*\b",
    )
    for pattern in patterns:
        if re.search(pattern, text):
            pattern_hits += 1

    raw_score = min(0.95, 0.18 + (len(hits) * 0.16) + (pattern_hits * 0.15))
    if not hits and not pattern_hits:
        raw_score = 0.12

    return raw_score, hits


def classify_sensitivity(text):
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return {
            "label": "normal",
            "confidence": 0.0,
            "score_boost": 0,
            "signals": [],
            "engine": "empty",
        }

    model = _train_classifier()
    keyword_confidence, signals = _keyword_score(cleaned)

    if model:
        probabilities = model.predict_proba([cleaned])[0]
        classes = list(model.classes_)
        sensitive_probability = probabilities[classes.index("sensitive")]
        confidence = max(float(sensitive_probability), keyword_confidence)
        engine = "scikit-learn logistic regression + keyword calibration"
    else:
        confidence = keyword_confidence
        engine = "keyword-calibrated fallback classifier"

    label = "sensitive" if confidence >= 0.55 else "normal"
    score_boost = 0
    if confidence >= 0.88:
        score_boost = 2
    elif confidence >= 0.80:
        score_boost = 1

    return {
        "label": label,
        "confidence": round(confidence, 3),
        "score_boost": score_boost,
        "signals": signals[:8],
        "engine": engine,
    }


def _line_bbox(items):
    boxes = [item["bbox"] for item in items]
    x1 = min(min(point[0] for point in box) for box in boxes)
    y1 = min(min(point[1] for point in box) for box in boxes)
    x2 = max(max(point[0] for point in box) for box in boxes)
    y2 = max(max(point[1] for point in box) for box in boxes)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def classify_sensitive_lines(extracted, existing_findings=None):
    grouped = {}
    for item in extracted or []:
        line_key = item.get("line_key")
        if not line_key:
            continue
        grouped.setdefault(line_key, []).append(item)

    findings = []
    seen_values = set()
    for line_key in sorted(grouped.keys()):
        items = sorted(grouped[line_key], key=lambda item: item.get("word_index", 0))
        line_text = " ".join(item["text"] for item in items).strip()
        if not line_text or line_text in seen_values:
            continue

        normalized_line = re.sub(r"\W", "", line_text).lower()
        concrete_on_line = any(
            finding.get("type") != "ML Sensitive Context"
            and re.sub(r"\W", "", finding.get("value", "")).lower() in normalized_line
            for finding in (existing_findings or [])
            if re.sub(r"\W", "", finding.get("value", ""))
        )
        if concrete_on_line:
            continue

        result = classify_sensitivity(line_text)
        if result["label"] == "sensitive" and result["confidence"] >= 0.82:
            findings.append(
                {
                    "type": "ML Sensitive Context",
                    "value": line_text,
                    "source": "ml",
                    "confidence": result["confidence"],
                    "bbox": _line_bbox(items),
                    "signals": result.get("signals", []),
                }
            )
            seen_values.add(line_text)

    return findings[:5]
