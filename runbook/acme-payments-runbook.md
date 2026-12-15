# Acme Payments API: operations runbook

*A fictional runbook for the langchain-meko demo. Acme Payments and `acmectl` don't exist.*

Last reviewed: March 2026.

## 1. Service overview

The Acme Payments API takes card payments and sends signed webhooks to merchants when
a payment succeeds, fails or is refunded. It runs as the `payments-api` deployment in
the `payments` namespace, with three replicas behind the `payments.acme.example`
ingress.

## 2. Health checks

- `GET /healthz` returns `200 ok` when the API can reach its database and the card
  network gateway.
- The `PaymentsLatencyHigh` alert fires when p99 latency is above 800 ms for 5 minutes.
- The `WebhookFailuresHigh` alert fires when more than 2% of webhook deliveries fail
  for 10 minutes.

## 3. Rotate the webhook signing key

Merchants verify every webhook with our public signing key. Rotate it every 90 days,
or at once if the private key may have leaked.

1. Generate and activate a new key: `acmectl keys rotate`.
2. Restart the API so every replica loads the new key:
   `kubectl -n payments rollout restart deployment/payments-api`.
3. Post the new public key on the merchant status page.

## 4. Scale for a traffic spike

1. Check current load: `kubectl -n payments top pods`.
2. Scale out: `kubectl -n payments scale deployment/payments-api --replicas=6`.
3. Scale back to 3 replicas once p99 latency is under 300 ms for 30 minutes.

## 5. Replay failed webhooks

Webhooks that failed after all retries are kept for 7 days. Replay them with
`acmectl webhooks replay --since 24h --status failed`.

Replays are idempotent: each webhook carries the same event ID, so merchants ignore
one they've already processed.

## 6. Escalation

Page the payments on-call engineer through the `payments-oncall` schedule. For a
suspected key leak, also page security.
