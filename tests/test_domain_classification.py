"""
Unit tests for Member 2 document domain classification
(`src/document_ai/domain/`).
"""

import pytest

from src.document_ai.domain import (
    CategoryRule,
    DomainClassificationResult,
    DomainClassifier,
)


@pytest.fixture
def classifier() -> DomainClassifier:
    return DomainClassifier()


def test_classify_form_document(classifier: DomainClassifier):
    text = (
        "APPLICATION FORM\n"
        "Applicant Name: ___________________\n"
        "Date of Birth: 12/04/1998\n"
        "Gender: [ ] Male  [x] Female\n"
        "Address: 42 Park Street\n"
        "Declaration: I hereby declare that the above details are true.\n"
        "Signature of Applicant: ___________\n"
        "For Office Use Only"
    )
    res = classifier.classify(text)

    assert isinstance(res, DomainClassificationResult)
    assert res.domain == "forms"
    assert res.confidence >= 0.70
    assert res.characteristics.has_checkboxes is True
    assert res.characteristics.has_blank_placeholders is True


def test_classify_receipt_document(classifier: DomainClassifier):
    text = (
        "FRESH MART SUPERSTORE\n"
        "Receipt No: RCPT-8821\n"
        "Date: 10/11/2026\n"
        "Apples 2kg      $ 6.00\n"
        "Milk 1L         $ 2.50\n"
        "Subtotal:       $ 8.50\n"
        "Cashier: Priya\n"
        "Amount Paid:    $ 10.00\n"
        "Change Due:     $ 1.50\n"
        "Thank you for shopping with us!"
    )
    res = classifier.classify(text)

    assert res.domain == "receipts"
    assert res.confidence >= 0.70
    assert res.characteristics.currency_mention_count >= 1


def test_classify_invoice_document(classifier: DomainClassifier):
    text = (
        "TAX INVOICE\n"
        "Invoice Number: INV-2026-044\n"
        "GSTIN: 27AABCU9603R1ZM\n"
        "Bill To: Acme Solutions Pvt Ltd\n"
        "Due Date: 30/11/2026\n"
        "Consulting Services   Qty 1   Rate 5000.00\n"
        "CGST 9%               450.00\n"
        "Balance Due: ₹ 5450.00"
    )
    res = classifier.classify(text)

    assert res.domain == "invoices"
    assert res.confidence >= 0.70


def test_classify_letter_document(classifier: DomainClassifier):
    text = (
        "Date: 15/12/2026\n"
        "Subject: Request for Transcript Verification\n\n"
        "Dear Sir,\n\n"
        "I am writing to kindly request verification of my academic records "
        "for the upcoming semester. Please find the enclosed copies.\n\n"
        "Yours sincerely,\n"
        "Aliah Jamil"
    )
    res = classifier.classify(text)

    assert res.domain == "letters"
    assert res.confidence >= 0.70
    assert res.characteristics.has_salutation is True
    assert res.characteristics.has_signoff is True


def test_classify_identity_document(classifier: DomainClassifier):
    text = (
        "GOVERNMENT OF INDIA\n"
        "Unique Identification Authority\n"
        "Aadhaar Identity Card\n"
        "Name: Rajesh Kumar\n"
        "DOB: 14/08/1992\n"
        "Gender: Male\n"
        "1234 5678 9012"
    )
    res = classifier.classify(text)

    assert res.domain == "identity"
    assert res.confidence >= 0.70
    assert res.characteristics.has_id_number_pattern is True


def test_classify_general_document(classifier: DomainClassifier):
    text = (
        "Deep learning is a subfield of machine learning based on artificial "
        "neural networks. Multiple layers are used to progressively extract "
        "higher-level features from raw input data."
    )
    res = classifier.classify(text)

    assert res.domain == "general"
    assert res.confidence >= 0.50


def test_classify_unknown_empty_or_numeric(classifier: DomainClassifier):
    for bad_input in ("", "   ", "12345 67890", "--- !!!"):
        res = classifier.classify(bad_input)
        assert res.domain == "unknown"
        assert res.confidence <= 0.30


def test_classify_incomplete_noisy_ocr_text(classifier: DomainClassifier):
    noisy_invoice = (
        "TAX INV0ICE\n"
        "Invoice No: INV-99\n"
        "Bill To: Beta C0rp\n"
        "Due Date: 01/01/2027\n"
        "Amt: ₹ 1200.00"
    )
    res = classifier.classify(noisy_invoice)
    assert res.domain == "invoices"
    assert res.confidence >= 0.60


def test_classify_multilingual_hindi_form(classifier: DomainClassifier):
    hindi_form = (
        "आवेदन पत्र\n"
        "आवेदक का नाम: _____________\n"
        "पता: नई दिल्ली\n"
        "दिनांक: 12/10/2026\n"
        "हस्ताक्षर: _____________"
    )
    res = classifier.classify(hindi_form)
    assert res.domain == "forms"
    assert res.confidence >= 0.70


def test_classify_multilingual_bengali_letter(classifier: DomainClassifier):
    bengali_letter = (
        "বিষয়: ছুটির জন্য আবেদন\n"
        "প্রিয় মহোদয়,\n"
        "আমি আগামী দুই দিন অফিসে উপস্থিত থাকতে পারব না।\n"
        "বিনীত,\n"
        "অনির্বাণ সেন"
    )
    res = classifier.classify(bengali_letter)
    assert res.domain == "letters"
    assert res.confidence >= 0.65


def test_extensible_category_registration():
    custom = DomainClassifier()
    custom.register_category(
        CategoryRule(
            name="medical",
            strong_keywords=("prescription", "diagnosis", "dosage", "patient"),
        )
    )
    res = custom.classify(
        "Patient Name: Anita\nDiagnosis: Seasonal Flu\nPrescription: Dosage 500mg"
    )
    assert res.domain == "medical"
