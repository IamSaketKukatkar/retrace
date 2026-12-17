# Information Security

Policy owner: Security. Our customers trust us with data about how their grids operate. A security failure at Kestrel Grid could affect power delivery for thousands of households, so we take security seriously and we expect everyone to know the basics in this section.

## Passwords and passphrases

Use a passphrase of at least 14 characters for your company account. Longer is better; a sentence that is easy for you to remember and hard for others to guess works well. Do not reuse your company passphrase anywhere else. Passwords for service accounts must be at least 24 characters and generated randomly.

You do not need to change your passphrase on a schedule. You must change it immediately if you suspect it has been exposed, for example after entering it on a suspicious website. After 10 failed sign-in attempts, your account is locked for 30 minutes. To unlock it sooner, contact the IT service desk and verify your identity on a video call.

Store all work passwords in the company password manager. Do not write passwords on paper, in documents, in code, or in chat messages. The password manager also lets you share credentials with your team securely when that is unavoidable.

## Multi-factor authentication

Multi-factor authentication is mandatory for every company account. The approved second factors are a hardware security key, which IT issues to every employee during onboarding, and the authenticator app. Text message codes are not allowed as a second factor because they can be intercepted.

If you lose your hardware security key, report it to IT within 24 hours. IT will revoke the old key and issue a replacement. Keep your backup key in a safe place at home, separate from your laptop bag.

## VPN

Internal systems are only reachable through the company VPN or from the office network. The VPN client is installed on every company laptop. VPN sessions disconnect automatically after 12 hours, and after 30 minutes without activity. Split tunneling is disabled, which means all your traffic goes through the company network while the VPN is connected.

## Access control

Access to systems is granted on the principle of least privilege: you receive access to what your role needs, and nothing more. Access requests are made through the IT portal and approved by the system owner. Production access to customer environments requires a separate request, approval by your manager and by the customer's account lead, and is granted only for a limited time, up to a maximum of 8 hours per session.

Managers review their team members' access every quarter. Access that is no longer needed is removed.

## Phishing

Phishing is the most common way attackers try to get into companies like ours. Be suspicious of unexpected messages that ask you to sign in, open an attachment, pay an invoice or share information, especially if they create a sense of urgency. Check the sender's address and hover over links before clicking.

Report suspicious emails with the Report Phish button. Security runs simulated phishing exercises every quarter. If you click on a simulated phishing link, you will be asked to complete a short refresher training within 7 days; nobody is punished for clicking.

## Reporting security incidents

A security incident is any event that could compromise the confidentiality, integrity or availability of our systems or data. Examples include a lost or stolen device, malware, a suspicious login alert, data sent to the wrong recipient, or a customer reporting unusual activity.

Report any suspected security incident to the Security team within 1 hour of discovering it, by paging the security on-call through the incident tool or by calling the security hotline. Do not try to investigate on your own, and do not delete anything, because evidence may be needed. When in doubt, report: a false alarm costs us minutes, while a delayed report can cost far more.

The Security team will assess the incident, contain it, and decide whether customers or regulators must be notified. Where personal data is involved, we may have to notify regulators within 72 hours, which is why early reporting matters.

## Secure development

Engineers follow the secure development guidelines on the engineering wiki. All code changes are reviewed by at least one other engineer before merging. Secrets must never be committed to source control; use the secrets manager instead. Dependencies are scanned automatically, and critical vulnerabilities in production services must be fixed within 7 days, high-severity vulnerabilities within 30 days.

## Security training

All employees complete security awareness training within their first two weeks and then every year. Engineers also complete secure coding training every year. Training completion is tracked, and system access may be suspended for anyone whose training is more than 30 days overdue.

## Clean desk and screen lock

Lock your screen whenever you step away from your computer, even in the office. Company laptops lock automatically after 5 minutes of inactivity. At the end of the day, do not leave confidential documents on your desk.
