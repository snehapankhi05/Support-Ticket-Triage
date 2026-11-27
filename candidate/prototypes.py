"""Hand-written class descriptions for zero-shot prototype classification.

These are not labeled tickets and they are not training data. Each list is a
set of descriptions of one class. The triage script embeds the descriptions
and averages them into a single prototype vector per class.
"""

CATEGORIES = ["Billing", "Technical", "Account", "Shipping", "Other"]

PRIORITIES = ["Low", "Medium", "High", "Urgent"]

CATEGORY_PROTOTYPES = {
    "Billing": [
        "Customer needs an invoice, receipt, refund, or copy of a bill for an order.",
        "Question about a card charge, subscription payment, bank transfer, VAT, or billing details.",
        "The customer was charged incorrectly or wants to change how they pay.",
    ],
    "Technical": [
        "The app, camera, hub, or device is failing, slow, crashing, or showing errors.",
        "Firmware, connectivity, live view, or device logs show timeouts, disconnects, or bugs.",
        "A product feature is not working and the customer needs technical troubleshooting.",
    ],
    "Account": [
        "Customer cannot log in, needs a password reset, or must change the account email.",
        "Request to close an account, delete personal data, or manage users on the account.",
        "Problem with sign-in, reset links, or account access settings.",
    ],
    "Shipping": [
        "Question about delivery, tracking, shipping cost, or whether an item can be shipped.",
        "The parcel arrived wrong, damaged, or with the wrong plug, or it has not arrived.",
        "Warehouse, courier, express shipping, or destination country for an order.",
    ],
    "Other": [
        "Business, reseller, partnership, careers, or internship enquiry that is not a support issue.",
        "Compliment, thank-you note, or product suggestion with no broken feature and no order problem.",
        "General message that does not ask to fix billing, shipping, an account, or a device.",
    ],
}

PRIORITY_PROTOTYPES = {
    "Low": [
        "No time pressure. A thank-you, a suggestion, a compliment, or a question that can wait.",
        "Minor inconvenience with a workaround. The customer says there is no rush.",
    ],
    "Medium": [
        "A normal support request that should be handled in the queue, such as an invoice copy or a how-to question.",
        "Something is wrong but the customer is not blocked from a critical or safety-related task.",
    ],
    "High": [
        "The customer is blocked from a core function, a payment is wrong, or a delivery failed and they need a prompt fix.",
        "Repeated failures, a broken login, or a device that usually does not work.",
    ],
    "Urgent": [
        "Active fraud, a stolen card, or money leaving the account right now. The account must be blocked.",
        "A safety or access emergency, or many devices are down so people cannot use a critical room or system.",
        "Immediate harm is underway and waiting for the normal queue is costly.",
    ],
}
