# Security policy

Security fixes target the latest commit on `main`.

Use GitHub private vulnerability reporting for security issues. Do not publish credentials,
private datasets, model artifacts derived from sensitive data, or exploit details in an issue.
Reproductions must use synthetic data.

PulseML processes uploaded CSV content in memory and does not intentionally persist it. Hosting,
reverse-proxy, and network layers have their own policies. Do not submit regulated, identifying,
or confidential records to a deployment unless that complete environment has been approved for
the data.
