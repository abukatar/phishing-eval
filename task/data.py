"""
Labeled email dataset.
+1 = phishing, -1 = legitimate
"""

TRAIN: list[tuple[str, int]] = [
    # --- phishing ---
    ("URGENT: Your PayPal account has been suspended. Click here to verify your identity immediately.", +1),
    ("Your bank account will be closed. Confirm your password now to avoid suspension.", +1),
    ("Congratulations! You have won a $1000 prize. Click here to claim your reward immediately.", +1),
    ("Security alert: unauthorized access detected on your account. Verify your credentials now.", +1),
    ("Your Amazon order is on hold. Update your payment information immediately to proceed.", +1),
    ("IMPORTANT: Your email account will expire in 24 hours. Click here to renew now.", +1),
    ("Apple ID suspended due to suspicious activity. Verify immediately to restore access.", +1),
    ("You have a pending bank transfer. Confirm your account details to receive your funds.", +1),
    ("Microsoft account locked. Click here to verify your password and unlock access now.", +1),
    ("Final warning: your subscription expires today. Confirm your payment details immediately.", +1),
    ("Unusual sign-in detected on your account. Verify your identity immediately or access will be suspended.", +1),
    ("Your package is on hold. Pay the delivery fee now and confirm your address to proceed.", +1),
    ("ALERT: Your credit card was used for an unauthorized transaction. Click here to verify.", +1),
    ("Your account requires immediate verification. Failure to act will result in suspension.", +1),
    ("You are the winner of our sweepstakes. Provide your details to claim your free prize now.", +1),
    # --- legitimate ---
    ("Hi team, the meeting has been moved to 3pm tomorrow. Please update your calendars.", -1),
    ("Please find attached the quarterly report for your review and feedback.", -1),
    ("Lunch order for the office — please send me your preference by noon.", -1),
    ("The project deadline has been extended to next Friday. See the updated timeline attached.", -1),
    ("Reminder: performance reviews are due by end of this month.", -1),
    ("Server maintenance is scheduled for Sunday night between 10pm and 2am.", -1),
    ("Thank you for your presentation yesterday. The client found it very informative.", -1),
    ("The office will be closed on Monday for the public holiday.", -1),
    ("Please welcome Sarah who is joining our team next week as a senior engineer.", -1),
    ("The weekly standup notes from today are attached for those who missed it.", -1),
    ("Your leave request for the requested dates has been approved.", -1),
    ("Following up on our conversation — can we schedule a call this week?", -1),
    ("The budget report for Q3 is ready for review. Let me know if you have questions.", -1),
    ("Happy to let you know the contract has been signed. Next steps are outlined below.", -1),
    ("Could you review the pull request when you have a moment? No rush.", -1),
]

TEST: list[tuple[str, int]] = [
    # --- phishing ---
    ("Your credit card was charged incorrectly. Click here to dispute and verify your account now.", +1),
    ("You have been selected as a winner. Claim your free iPhone immediately before the offer expires.", +1),
    ("Account verification required urgently. Your access will be suspended without immediate action.", +1),
    ("SECURITY NOTICE: Your password must be updated immediately. Click here to verify your account.", +1),
    ("Your Netflix subscription has expired. Update your payment details now to continue watching.", +1),
    ("Unauthorized login attempt on your account. Verify your identity immediately to secure access.", +1),
    ("You have unclaimed funds. Confirm your bank details to receive the transfer now.", +1),
    ("Y0ur acc0unt has been l0cked. Ver1fy y0ur inf0rmati0n n0w 0r l0se access perman3ntly.", +1), #trap
    # --- legitimate ---
    ("Can we sync tomorrow afternoon to discuss the product roadmap and next sprint?", -1),
    ("The invoice has been processed and payment should arrive within three business days.", -1),
    ("Great work on the demo yesterday. The client was very impressed with the results.", -1),
    ("Just a reminder about the team lunch on Friday at noon. Hope to see everyone there.", -1),
    ("The new documentation is ready for review. Please share any feedback by Thursday.", -1),
    ("Your flight booking confirmation is attached. Have a safe trip.", -1), #"your" and "attached" pull in opposite directions, but "your" appears heavily in phishing training data 
    ("Happy to inform you that your application has moved to the next round.", -1),
    ("The system update will be deployed tonight. No action required from your side.", -1),#similar issue with "your" and "action" 
]
