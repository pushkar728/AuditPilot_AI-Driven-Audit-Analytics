POLICIES = [
    {
        "id": "POL-01",
        "title": "Payment approval limits",
        "text": (
            "Any single payment above 50,000 rupees must be approved by a finance manager "
            "before posting. Payments below the limit may be posted by the accounts clerk.\n\n"
            "Approval limits exist to give larger payments a second pair of eyes. "
            "Staff must never bypass them."
        ),
    },
    {
        "id": "POL-02",
        "title": "Split transactions",
        "text": (
            "Splitting one purchase into several smaller invoices to stay below an approval "
            "limit is prohibited. Several payments to the same vendor, from the same account, "
            "posted by the same person on the same day, each just under the limit, must be "
            "treated as one payment and sent for approval.\n\n"
            "Repeated near-limit payments are a standard red flag for deliberate splitting."
        ),
    },
    {
        "id": "POL-03",
        "title": "Vendor master data and duplicate vendors",
        "text": (
            "Each supplier may have only one active record in the vendor master. New vendors "
            "require a tax registration check and a name comparison against existing records.\n\n"
            "Records whose names differ only by capitalisation, punctuation or legal suffixes "
            "such as Ltd, Pvt Ltd or Co are treated as potential duplicates. Duplicate vendor "
            "records allow the same invoice to be paid twice or fictitious suppliers to be paid."
        ),
    },
    {
        "id": "POL-04",
        "title": "Weekend and after-hours postings",
        "text": (
            "Journal entries and payments should be posted on working days. Entries posted on "
            "a Saturday, Sunday or public holiday require written justification from the "
            "person who posted them and a review by their supervisor.\n\n"
            "Postings outside normal hours reduce oversight and are a common fraud indicator."
        ),
    },
    {
        "id": "POL-05",
        "title": "Round-sum payments",
        "text": (
            "Genuine invoices rarely total an exact multiple of 1,000 rupees. Payments that "
            "are exact round sums must be matched to a contract or purchase order before "
            "approval.\n\n"
            "A high share of round-sum payments to one vendor suggests estimated or fabricated "
            "invoices and should be investigated."
        ),
    },
    {
        "id": "POL-06",
        "title": "Analytical review and unusual digit patterns",
        "text": (
            "Auditors perform analytical procedures on whole populations of transactions, "
            "including first-digit frequency analysis (Benford's Law). The leading digit 1 "
            "should appear in about 30 percent of naturally occurring amounts, and the digit "
            "9 in under 5 percent.\n\n"
            "A vendor whose amounts depart sharply from this pattern may have fabricated "
            "invoices. Such a vendor should be selected for detailed testing of its "
            "invoices and supporting documents."
        ),
    },
    {
        "id": "POL-07",
        "title": "Audit working paper documentation",
        "text": (
            "Every flagged transaction that is investigated must be documented in a working "
            "paper stating: the transaction details, the test that flagged it, the policy "
            "or standard it may breach, the evidence examined, the conclusion and the "
            "recommended follow-up action.\n\n"
            "Working papers must be clear enough for another auditor to understand the "
            "conclusion without further explanation."
        ),
    },
]