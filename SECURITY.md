# Security Policy

## Supported Versions

Security updates are provided for the versions listed below.

| Version          | Security Updates |
| -------          | :--------------: |
| Latest release   | ✅ Supported       |
| Previous release | ⚠️ Limited support |
| Older releases   | ❌ Not supported |


## Reporting a Vulnerability

If you find any security issue in Oredlab, please report it so we can check and fix it.

Please do not share the issue publicly before it is fixed.

## How to Report

Use GitHub's Private vulnerability reporting feature to report the issue.

Explain what the issue is, how it works, and how we can reproduce it.

Do not share passwords, access tokens, private keys, personal information, or any other sensitive data in your report.

## What to Report

Report any security issue that could affect Oredlab, its users, or their data.

Some examples are:

- Bypassing login or getting access without permission.
- Taking control of another user's account.
- Accessing private user data.
- SQL injection, XSS, or other code injection issues.
- Uploading unsafe files or accessing files without permission.
- Issues with payments, wallets, or transactions.
- Server settings that expose private data.
- Security issues in APIs or database access rules.

If you find something that looks like a security issue but are not sure, you can still report it privately so we can check it.

## Serving the chat model

Chat uses a frozen model for inference on both private and public servers.
The server loads the selected checkpoint once. Messages and replies cannot
update weights, create training examples, or write local or remote checkpoints.

From `ored/model`, start the server with `python scripts/serve.py`. It listens
on `127.0.0.1:8080` and loads `checkpoints/ored250m/best.pt` by default.
For a network deployment, set `ORED_API_KEY` and pass the intended `--host`.
Send the key as a bearer token. `GET /health` reports `"mode": "inference"`.
Chat responses contain `reply` and `model_version`.

Remove the old learning, live-directory, and remote-checkpoint options from
launch commands when upgrading. To serve updated weights, train offline with
the existing training scripts and restart the server with the selected
`--checkpoint`. If an older server learned from public messages, select a
trusted offline checkpoint when upgrading.
